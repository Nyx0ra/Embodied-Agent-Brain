"""Offline same-image recrops on the 619 household set and the external portrait clip."""
import argparse
import asyncio
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image

from scene_memory.bowl_appearance import BowlAppearance
from scene_memory.local_recheck import Target, _compatible, mapped, review, tile, window
from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA, _decode as decode_boxes, _select, _iou
import numpy as np
from scripts.evaluate_619_bowl_pixels import BOXES, REPORT
from scripts.evaluate_619_recognition_history import REVIEW, frozen, verified, save
from scripts.replay_619_bowl_vision import PATCH, REFERENCE_ARCHIVE, REFERENCE_MEMBER
from scripts.replay_619_v5 import offline, check
from scripts.review_619_liu_clip import _decode, _sheet


EXTRA = (180, 384, 480, 588, 624, 720, 930, 1080, 1200, 1275, 1310, 1329, 1359, 1395, 1455, 1545)


def sample(root, ffmpeg, dest):
    source = root/"2026-12-13_619_liu"
    report = frozen(source/"review/report.json", REVIEW)
    video = source/"received"/report["source_file"]
    verified(video, report["video_sha256"])
    dest.mkdir(parents=True, exist_ok=False)
    images, records = {}, []
    pts = report["pts_by_index"]
    check(set(EXTRA).isdisjoint(t["index"] for t in report["samples"]), "overlap")
    for i, (stamp, rgb) in enumerate(_decode(ffmpeg, video, dict(width=720, height=1280, time_base=report["time_base"]), pts)):
        if not i:
            check(sha256(rgb.tobytes()).hexdigest() == report["samples"][0]["rgb_sha256"], "orientation")
        if i in EXTRA:
            images[i] = Image.fromarray(rgb)
            path = dest/f"{i}.png"
            images[i].save(path)
            records.append(dict(index=i, pts=stamp, file=path.name, png_sha256=sha256(path.read_bytes()).hexdigest()))
    _sheet(dest/"overview.jpg", images, EXTRA, [p*Fraction(report["time_base"]) for p in pts], 4, (270, 480))
    save(dest/"samples.json", records)


# Approximate extent from visual review of the sheets, scoring only.
# New frames were marked before running the detector. Sparse groups never share traces.
ORIGINAL = {
    0: (329, 386, 439, 462), 360: (340, 401, 450, 478), 408: (340, 400, 451, 476),
    456: (340, 396, 448, 471), 504: (344, 382, 450, 469), 552: (350, 385, 447, 467),
    576: (349, 378, 454, 463), 600: (349, 358, 452, 452), 648: (307, 254, 426, 361),
    840: (55, 658, 185, 772), 1050: (281, 683, 400, 795), 1140: (350, 759, 466, 858),
    1260: (384, 822, 525, 949), 1290: (384, 822, 525, 949), 1302: (384, 822, 525, 949),
    1320: (388, 820, 528, 949), 1338: (388, 815, 528, 946), 1344: (388, 818, 528, 946),
    1350: (388, 818, 528, 946), 1368: (388, 818, 528, 946), 1380: (388, 818, 528, 946),
    1410: (389, 822, 531, 949), 1440: (397, 825, 537, 950), 1470: (398, 826, 539, 953),
    1500: (400, 831, 541, 955), 1530: (402, 836, 543, 961), 1568: (404, 845, 545, 971)}
ADDITIONAL = {
    180: (338, 391, 447, 465), 384: (340, 404, 450, 477), 480: (340, 394, 449, 471),
    588: (350, 369, 456, 457), 624: (310, 315, 413, 415), 720: (108, 355, 247, 466),
    930: (215, 678, 335, 796), 1080: (266, 706, 400, 832), 1200: (361, 797, 504, 913),
    1275: (386, 832, 528, 950), 1310: (385, 822, 525, 949), 1329: (389, 814, 529, 946),
    1359: (388, 818, 528, 946), 1395: (388, 818, 528, 946), 1455: (398, 825, 539, 953),
    1545: (402, 837, 543, 964)}
SAMPLES = "74eadd266191063613823cd1845f386d07f57030b36c1914aa090bcb8d52d413"


class Cache:
    def __init__(self, dest, model):
        self.dest = dest
        self.detector = TabletopDetector(model) if model else None
        self.checked = {}

    def __call__(self, data):
        key = sha256(data).hexdigest()
        if key in self.checked:
            return self.checked[key]
        folder = self.dest/key
        path = folder/"result.json"
        if not path.exists():
            check(self.detector is not None, "missing inference")
            result = self.detector.inspect(data, raw_dir=folder)["bowl"]
            save(path, result)
        result = json.loads(path.read_bytes())
        check(result["image_sha256"] == key and result["model_sha256"] == MODEL_SHA, "cache drift")
        with Image.open(BytesIO(data)) as im:
            size = im.size
        views = []
        for i, name in enumerate(("original", "reflected")):
            with np.load(folder/(name+".npz"), allow_pickle=False) as raw:
                logits, boxes = raw["logits"], raw["pred_boxes"]
            check(sha256(logits.tobytes()+boxes.tobytes()).hexdigest() == result["output_sha256"][i],
                  "tensor drift")
            views.append(decode_boxes(logits, boxes, size, bool(i)))
        expected = _select(views, "bowl", size)
        check(all(result[k] == v for k, v in expected.items()), "cached decision mismatch")
        self.checked[key] = result
        return result


def score(row, reference):
    row = row.copy()
    boxes = row.get("boxes", [])
    if boxes and reference:
        row["overlap"] = min(_iou(box, reference) for box in boxes)
    if row["status"] != "candidate":
        outcome = "unknown"
    elif reference is None:
        outcome = "false_candidate"
    elif row["overlap"] >= .5:
        outcome = "hit"
    elif row["overlap"] == 0:
        outcome = "elsewhere"
    else:
        outcome = "partial"
    return dict(**row, outcome=outcome)


def detect(data, rect, infer):
    if not rect:
        return dict(status="unknown", rect=None)
    result = infer(tile(data, rect))
    boxes = mapped(result, rect)
    return dict(rect=rect, status="candidate" if boxes else "unknown", boxes=boxes,
                crop_image_sha256=result["image_sha256"], crop_status=result["status"])


def evaluate(stream, samples, profile, infer):
    target = Target("reference-bowl", stream, profile)
    history, rows = [], []
    previous = None
    for index, seconds, data, visual, label in samples:
        full = visual or infer(data)
        w, h = full["width"], full["height"]
        candidates = full["candidates"]+full["weak_proposals"]
        peak = candidates[0]["bbox_xyxy"] if candidates else None
        rect = (0, 0, w, h)
        boxes = mapped(full, rect)
        methods = dict(full=dict(status="candidate" if boxes else "unknown", boxes=boxes))
        for name, proposal in (("peak2", peak), ("previous2", previous)):
            methods[name] = detect(data, window((w, h), proposal, fixed=True) if proposal else None, infer)
        for name, fixed, recent in [("task2", True, history), ("fixed_single", True, []),
                                    ("single", False, []),
                                    ("adaptive", False, history)]:
            trace, methods[name] = review(target, seconds, data, full, infer, recent, fixed=fixed)
        # Same task gate and full-image retention, but no task-guided recentering.
        proposal = methods["peak2"].copy()
        if methods["adaptive"]["reason"] == "retain_full":
            proposal = methods["full"].copy()
        elif (not trace.region or methods["adaptive"]["reason"] == "location_break" or
              any(not _compatible(b, trace.region) for b in proposal.get("boxes", []))):
            proposal["status"] = "unknown"
        methods["gated_peak"] = proposal
        history.append(trace)
        previous = peak
        rows.append(dict(index=index, image=trace.digest, region=trace.region, reference=label,
                         original=full["status"], methods={k: score(v, label) for k, v in methods.items()}))
    return rows


def retry_frames(root):
    base = root/"2026-12-12_619_v5"
    prev = base/"prop-review-final"
    scores = frozen(prev/"scores.json", "3f01840305d7b1f518e76917b25b80f721a59c3abee455c8e768426a15d16a5d")
    tracks = frozen(base/"prop-track/tracks.json", scores["tracks_sha256"])
    stamps = {r["pts"]: r["raw_rgb_sha256"] for r in tracks["frames"] if "sample_s" in r}
    samples = []
    for t in scores["samples"]:
        if t["group"] == "selected":
            data = (prev/t["filename"]).read_bytes()
            with Image.open(BytesIO(data)) as im:
                check(sha256(im.tobytes()).hexdigest() == stamps[t["pts"]], "different retry frame")
            samples.append((t["pts"], t["pts"]/600, data, None, t["bbox_xyxy"]))
    check(len(samples) == 15, "missing retry frames")
    return samples


async def native_probe(detector, infer, profile, rgb, *, consensus=False):
    from tempfile import TemporaryDirectory
    from primitive_vla.planning import Decision
    from scene_memory.host_bridge import build_task_service
    from scene_memory.household_grounding import TableScene
    from scene_memory.local_recheck import review_latest
    from scene_memory.table_search import TableSearch, TableStation, TOOL
    from scripts.replay_619_adaptive_feedback import fixture

    with TemporaryDirectory() as folder:
        service = build_task_service(None, Path(folder))
        try:
            node = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
            meta = dict(scene_id="fixture", coordinate_frame="map", up_axis="z", unit="metre")
            scene = TableScene.from_json(json.dumps([node]).encode(), b"[]", json.dumps(meta).encode(),
                                         floor_z_m=0, min_table_height_m=.3)
            station = TableStation(9, (1, 2, 0), .05, .1, "fixture", scene.digest, "grid", "map", "coverage/1")
            agent = service.agent
            tool = TableSearch(agent, scene, max_visits=2, map_version="grid", stations=[station],
                               control_session=lambda _: "fixture", appearance=detector, surface_priority=True,
                               observation_requests=True, adaptive_observation=True)
            session = agent.create_session("帮我找一个在桌子上的碗", "fixture-g1", "fixture")
            target = Target(session.task_id, "fixture-cam", profile)
            report = tool.record_visit(session, **fixture(tool, session, rgb))
            full = report["visual"]
            check(full["output_sha256"] == infer(rgb)["output_sha256"], "JPEG result drift")
            state = tool.progress(session)
            result = review_latest(tool, session, target, infer, consensus=consensus)
            check(result and result["resource_id"] == report["evidence_refs"]["resource_id"]
                  and tool.progress(session) == state and not result["allows_motion"]
                  and not result["allows_3d_object_binding"], "unexpected task mutation")
            call = Decision("call_tool", {"name": TOOL, "arguments": {}})
            reply = await agent._dispatch(session, call, 0, 5)
            check(reply["status"] == "completed" and not agent.ledgers
                  and reply["result"]["payload"]["visits_remaining"] == 1
                  and report["verdict"] == "uncertain", "original decision changed")
            tool.control_session = lambda _: "new-control"
            check(review_latest(tool, session, target, infer, consensus=consensus) is None, "stale control accepted")
            return dict(full=full["status"], report=report["verdict"], recheck=result,
                        remaining=1, stale_rejected=True)
        finally:
            await service.close()


def load_profile(root):
    archive = Path(json.loads((root/"2026-11-23_619抓碗离线回放/intake.json").read_bytes())["source"])
    verified(archive, REFERENCE_ARCHIVE)
    with ZipFile(archive) as z:
        return BowlAppearance.from_reference(z.read(REFERENCE_MEMBER), PATCH)


async def native_batch(root, dest, model, *, consensus=False):
    sys.addaudithook(offline)

    source = root/"2026-12-13_619_liu/review"
    report = frozen(source/"report.json", REVIEW)
    infer = Cache(dest/"native_raw", model)
    check(infer.detector is not None, "native replay requires the pinned CPU model")
    profile = load_profile(root)
    rows = {}
    for t in report["samples"]:
        if t["index"] in (408, 1290, 1410, 1440):
            data = verified(source/t["file"], t["png_sha256"])
            buf = BytesIO()
            with Image.open(BytesIO(data)) as image:
                image.save(buf, format="JPEG", quality=95, subsampling=0)
            rows[t["index"]] = await native_probe(infer.detector, infer, profile, buf.getvalue(), consensus=consensus)
    return rows


def run(root, dest, model):
    source = root/"2026-12-13_619_liu/review"
    report = frozen(source/"report.json", REVIEW)
    profile = load_profile(root)
    infer = Cache(dest/"raw", model)
    old = root/"2026-12-13_619_recognition_history/video/results.json"
    records = frozen(old, "a5132ba1ce9faa7e71d68a7e9771d204376df7e5776b10047b945ae48218f41e")
    base = Fraction(report["time_base"])
    groups = {"retry": evaluate("retry", retry_frames(root), profile, infer)}
    for name, folder, inputs, labels in [
            ("original", source, report["samples"], ORIGINAL),
            ("additional", dest/"samples", frozen(dest/"samples/samples.json", SAMPLES), ADDITIONAL)]:
        samples = []
        for i, t in enumerate(inputs):
            idx = t["index"]
            check(t["pts"] == report["pts_by_index"][idx], "timestamp drift")
            data = verified(folder/t["file"], t["png_sha256"])
            samples.append((idx, float(base*t["pts"]), data, records[i] if name == "original" else None, labels[idx]))
        groups[name] = evaluate(name, samples, profile, infer)
    home = root/"2026-12-12_619_v5/semantic_vision/household"
    for i, t in enumerate(frozen(home/"report.json", REPORT)["frames"], 1):
        if t["gif_frame"] is None and i not in BOXES:
            continue
        data = verified(home/t["image"], t["image_sha256"])
        # Each household image is independent. No timing or cross-image identity assumed.
        group = "household" if i in BOXES else "teal"
        groups.setdefault(group, []).extend(evaluate(str(i), [(i, 0., data, t["results"]["bowl"], BOXES.get(i))],
                                                    profile, infer))
    summary = {k: {m: Counter(row["methods"][m]["outcome"] for row in rows)
                   for m in rows[0]["methods"]} for k, rows in groups.items()}
    return dict(groups=groups, summary=summary, profile=profile.profile_id, model=MODEL_SHA)


def perturb(root, dest, model):
    """Post-hoc sensitivity only. Never feed the best crop back to the policy."""
    data = json.loads((dest/"recheck.json").read_bytes())
    infer = Cache(dest/"raw", model)
    rows = []
    folder = root/"2026-12-13_619_liu/review"
    samples = {t["index"]: folder/t["file"] for t in frozen(folder/"report.json", REVIEW)["samples"]}
    pixels = {t: samples[t].read_bytes() for t in (1290, 1344, 1440)}
    pixels[35400] = next(b for n, _, b, _, _ in retry_frames(root) if n == 35400)
    for group, frames in (("retry", (35400,)), ("original", (1290, 1344, 1440))):
        for row in data["groups"][group]:
            i = row["index"]
            if i not in frames:
                continue
            rgb = pixels[i]
            check(sha256(rgb).hexdigest() == row["image"], "wrong sensitivity input")
            x, y, r, d = row["methods"]["adaptive"]["rect"]
            for dx, dy, scale in [(0, 0, 1), (3, 0, 1), (-3, 0, 1), (0, 3, 1), (0, -3, 1),
                                  (0, 0, .9), (0, 0, 1.1)]:
                a = round((r-x)*(scale-1)/2)
                b = round((d-y)*(scale-1)/2)
                rect = (x+dx-a, y+dy-b, r+dx+a, d+dy+b)
                decision = score(detect(rgb, rect, infer), row["reference"])
                rows.append(dict(index=i, shift=[dx, dy], scale=scale, result=decision))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--native-consensus", action="store_true")
    mode.add_argument("--perturb", action="store_true")
    args = parser.parse_args()
    if args.native or args.native_consensus:
        save(args.out, asyncio.run(native_batch(args.root, args.out.parent, args.model,
                                                consensus=args.native_consensus)))
    else:
        sys.addaudithook(offline)
        if args.ffmpeg:
            sample(args.root, args.ffmpeg, args.out.parent/"samples")
        evaluate_batch = perturb if args.perturb else run
        save(args.out, evaluate_batch(args.root, args.out.parent, args.model))
