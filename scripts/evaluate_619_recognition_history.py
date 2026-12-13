"""Paired CPU replay. Interventions and boxes are scorer-only, never detector features."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scene_memory.recognition_history import degradation, diagnose, reading
from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA
from scripts.evaluate_619_bowl_pixels import BOXES, REPORT, judge, probe
from scripts.replay_619_adaptive_feedback import frozen, paired
from scripts.replay_619_v5 import offline, check


PIXELS = "b373d048c19cf9d1c082305d82386fab186c8dcbf04a89a70c9cd4aeb2e0e0c6"
VIDEO_FRAME = "379640fe2ba24490edf9b988a1286c298898e05d18237cba7beeef15bb3cf4a2"
VIDEO_BOX = (329, 386, 439, 462)  # visual estimate on the original portrait frame
OPPOSITE = dict(left="right", right="left", top="bottom", bottom="top")
ABLATIONS = ("memory", "competition", "shape", "distribution")


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def verified(path, digest):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, "source drift")
    return data


def generate(detector, dest, home, frames, video):
    """Additional paired outcomes and a new source, with no intermediate video tracking."""
    dest.mkdir(parents=True, exist_ok=False)
    samples = []
    masks = [(s, 1/3) for s in OPPOSITE] + [("top", .5), ("bottom", .5)]
    for frame, box in {**BOXES, 0: VIDEO_BOX}.items():
        if frame:
            record = frames[frame-1]
            rgb = verified(home/record["image"], record["image_sha256"])
        else:
            rgb = verified(video, VIDEO_FRAME)
        for width in ([24, 48, 72, 96] if frame else [24, 48, 72, None]):
            settings = [(s, f/2) for s, f in masks] if width else []
            if not frame:
                settings += [("clear", 0), ("control", 1/3), *masks]
            for side, fraction in settings:
                data, params = probe(rgb, box, width, side, fraction)
                raw = f"raw/{len(samples):03}"
                result = detector.inspect(data, raw_dir=dest/raw)["bowl"]
                samples.append(dict(frame=frame, source_image=sha256(rgb).hexdigest(), raw=raw,
                                    result=result, **params, **judge(result, params["roi"])))
    save(dest/"extra.json", dict(samples=samples, model=MODEL_SHA, video_box=VIDEO_BOX))


def detail_sample(rgb, box, width, factor):
    """Reduce spatial bandwidth without changing the apparent box or canvas."""
    data, params = probe(rgb, box, width, "clear", 0)
    with Image.open(BytesIO(data)) as image:
        size = tuple(round(n/factor) for n in image.size)
        small = image.resize(size, Image.Resampling.LANCZOS)
        buffer = BytesIO()
        small.resize(image.size, Image.Resampling.BILINEAR).save(buffer, format="PNG")
    return buffer.getvalue(), params


def make_detail(detector, dest, sources):
    dest.mkdir(parents=True, exist_ok=False)
    samples = []
    for frame, data in sources.items():
        for w in ([24, 48, 72, 96, None] if frame else [24, 48, 72, None]):
            for factor in (2, 4, 8):
                sample, params = detail_sample(data, BOXES[frame] if frame else VIDEO_BOX, w, factor)
                raw = f"raw/{len(samples):03}"
                result = detector.inspect(sample, raw_dir=dest/raw)["bowl"]
                samples.append(dict(frame=frame, raw=raw, factor=factor, result=result, **params,
                                    **judge(result, params["roi"])))
    save(dest/"detail.json", samples)


def extract(folder, stream, index, result):
    tensors = []
    for name in ("original", "reflected"):
        with np.load(folder/(name+".npz"), allow_pickle=False) as raw:
            tensors.append((raw["logits"], raw["pred_boxes"]))
    return reading(stream, index, result, tensors)


REVIEW = "46f29f6fd83d0f98ec13a7995d2f5472bdc1d3a94261d6b8ae6ec02611dad809"


def video_history(detector, dest, source):
    report = frozen(source/"report.json", REVIEW)
    if detector:
        dest.mkdir(parents=True, exist_ok=False)
        results = []
        for t in report["samples"]:
            data = verified(source/t["file"], t["png_sha256"])
            results.append(detector.inspect(data, raw_dir=dest/str(t["index"]))["bowl"])
        save(dest/"results.json", results)
    records = json.loads((dest/"results.json").read_bytes())
    rows, history = [], []
    for t, result in zip(report["samples"], records, strict=True):
        check(result["image_sha256"] == t["png_sha256"], "wrong video input")
        history.append(extract(dest/str(t["index"]), report["video_sha256"], t["index"], result))
        rows.append(dict(reading=asdict(history[-1]), advice=diagnose(history)))
    return rows


def digital_replay(dest, detector, source, history, mode="crop"):
    """Replay only the late shelf sequence. The next frame cannot choose its own crop."""
    if detector:
        dest.mkdir(parents=True, exist_ok=False)
        results = []
    else:
        results = json.loads((dest/"results.json").read_bytes())
    review = frozen(source/"report.json", REVIEW)
    zone = review["background"]["mask_xyxy"]
    samples = {t["index"]: t for t in review["samples"]}
    late = [t for t in history if t["reading"]["index"] >= 1410]
    rows = []
    for previous, current in zip(late, late[1:]):
        old, new = previous["reading"], current["reading"]
        width, height = old["size"]
        # Half width and height, fixed scale. No reference rectangle used for selection.
        x, y, r, b = np.mean([p["box"] for p in old["peaks"]], axis=0)
        left = max(0, min(width//2, round(width*((x+r)/2-.25))))
        top = max(0, min(height//2, round(height*((y+b)/2-.25))))
        rect = (left, top, left+width//2, top+height//2)
        t = samples[new["index"]]
        data = verified(source/t["file"], t["png_sha256"])
        with Image.open(BytesIO(data)) as image:
            buf = BytesIO()
            tile = image.crop(rect)
            if mode == "crop":
                origin = left, top
            else:
                offset = (left, top) if mode == "pad" else (width//4, height//4)
                canvas = Image.new("RGB", image.size, (127,)*3)
                canvas.paste(tile, offset)
                tile = canvas
                origin = left-offset[0], top-offset[1]
            tile.save(buf, format="PNG")
        path = dest/str(new["index"])
        if detector:
            results.append(detector.inspect(buf.getvalue(), raw_dir=path)["bowl"])
        result = results[len(rows)]
        check(result["image_sha256"] == sha256(buf.getvalue()).hexdigest(), "crop drift")
        crop = extract(path, review["video_sha256"], new["index"], result)
        centres = [(origin[0]+(a+c)*crop.size[0]/2, origin[1]+(b+d)*crop.size[1]/2)
                   for a, b, c, d in (p.box for p in crop.peaks)]
        in_zone = all(zone[0] <= u < zone[2] and zone[1] <= v < zone[3] for u, v in centres)
        rows.append(dict(previous=old["index"], preference=previous["advice"]["preference"],
                         rect=rect, full=new["status"], cropped=asdict(crop), centres=centres,
                         both_centres_in_shelf_region=in_zone))
    check(len(rows) == len(results) == 5, "wrong late sequence")
    if detector:
        save(dest/"results.json", results)
    return rows


def live_sequences(home, frames):
    streams = defaultdict(list)
    for item in frames:
        if item["gif_frame"] is None:
            continue
        streams[item["source_sha256"]].append(item)
    rows = []
    for key, series in streams.items():
        history = []
        for item in sorted(series, key=lambda x: x["gif_frame"]):
            for name, digest in item["raw_sha256"].items():
                verified(home/name, digest)
            result = item["results"]["bowl"]
            verified(home/item["image"], result["image_sha256"])
            history.append(extract((home/item["image"]).parent/"raw", key, item["gif_frame"], result))
            rows.append(dict(source=item["source"], reading=asdict(history[-1]), advice=diagnose(history)))
    return rows


def reference(clear, control, larger_clear, larger_control):
    # Agreement on both backgrounds, never infer a physical cause from a miss.
    if clear and control:
        return "mask_sensitive"
    if not clear and not control and larger_clear and larger_control:
        return "scale_sensitive_or_mixed"
    return "unresolved"


def summary(rows):
    trials = [r for r in rows if r["advice"]["preference"]]
    out = dict(starts=len(rows), eligible=len(trials),
               held=Counter(r["reading"]["status"] for r in rows if not r["advice"]["preference"]),
               held_unique_off_roi=sum(r["reading"]["status"] == "unique" and not r["first"] for r in rows),
               matched=Counter(r["advice"]["matched_steps"] for r in trials),
               matrix=Counter(r["reference"]+"/"+r["advice"]["hypothesis"] for r in trials))
    for alternate in ("opposite", "relief"):
        counts = Counter()
        switches = []
        for r in trials:
            pref = r["advice"]["preference"]
            options = {"enlarge": r["next"]["enlarge"], "change_side": r["next"][alternate]}
            base, other = (v["hit"] for v in options.values())
            if pref == "change_side":
                switches.append(r["source"])
            actions = dict(dynamic=pref, old=r["old"], enlarge="enlarge", alternate="change_side",
                           after_one="change_side" if len(r["prefix"]) > 1 else "enlarge", **r["ablations"])
            for name, action in actions.items():
                counts[name] += options[action]["hit"]
                counts[name+"_switches"] += action == "change_side"
            counts["oracle"] += base or other
            counts["gained"] += not base and options[pref]["hit"]
            counts["lost"] += base and not options[pref]["hit"]
            counts["unique_off_roi"] += options[pref]["status"] == "unique" and not options[pref]["hit"]
            counts["base_unique_off_roi"] += options["enlarge"]["status"] == "unique" and not base
        out[alternate] = dict(counts=counts, switches=switches)
    return out


def evaluate(records):
    lookup = {(c["frame"], c["width_bin"], c["side"], c["fraction"]): c for c in records}
    check(len(lookup) == len(records), "duplicate setting")
    rows = []
    for frame in [*BOXES, 0]:
        widths = [24, 48, 72, 96, "native"] if frame else [24, 48, 72, "native"]
        for side, fraction in [(s, 1/3) for s in OPPOSITE] + [("top", .5), ("bottom", .5)]:
            history, prefix, zooms = [], [], []
            for i, (w, larger) in enumerate(zip(widths, widths[1:])):
                c = lookup[frame, w, side, fraction]
                history.append(extract(c["dir"], c["source_image"], i, c["result"]))
                prefix.append(c["ref"])
                if i:
                    zooms.append(w/widths[i-1])
                advice = diagnose(history, zooms)
                ablations = {k: diagnose(history, zooms, omit=k)["preference"] for k in ABLATIONS}
                old = dict(detail="enlarge", coverage="change_side",
                           alternate_view="change_side").get(history[-1].need)
                check(bool(old) == bool(advice["preference"]), "eligibility drift")
                # Only now can the scorer see labels, oracle interventions or future outcomes.
                row = dict(source=c["ref"], frame=frame, width=w, side=side, fraction=fraction,
                           first=c["unique_at_roi"], prefix=list(prefix), zooms=list(zooms),
                           reading=asdict(history[-1]), advice=advice, old=old, ablations=ablations)
                rows.append(row)
                if not old:
                    continue
                controls = [lookup[frame, size, s, f] for size in (w, larger)
                            for s, f in [("clear", 0), ("control", 1/3)]]
                row["controls"] = [(t["ref"], t["unique_at_roi"]) for t in controls]
                row["reference"] = reference(*(v for _, v in row["controls"]))
                outcomes = dict(enlarge=lookup[frame, larger, side, fraction],
                                opposite=lookup[frame, w, OPPOSITE[side], fraction],
                                relief=lookup[frame, w, side, fraction/2])
                row["next"] = {name: dict(source=t["ref"], hit=t["unique_at_roi"],
                                          status=t["result"]["status"]) for name, t in outcomes.items()}
    return rows


def challenge(dest, detector, samples, sources):
    """Previously untested strengths, on the same base images. No new scene claim."""
    anchors = [c for c in samples if c["side"] == "clear" and c["unique_at_roi"]]
    checks = [(s, .5, None) for s in ("left", "right")] + [("clear", 0, f) for f in (3, 6)]
    if detector:
        dest.mkdir(parents=True, exist_ok=False)
        results = []
    else:
        results = json.loads((dest/"results.json").read_bytes())
        check(len(results) == len(anchors)*len(checks), "incomplete challenge")
    rows = []
    for c in anchors:
        k, w = c["frame"], c["width_bin"]
        stream = c["source_image"]
        before = extract(c["dir"], stream, 0, c["result"])
        for side, fraction, factor in checks:
            args = sources[k], BOXES[k] if k else VIDEO_BOX, None if w == "native" else w
            data, params = (detail_sample(*args, factor) if factor else probe(*args, side, fraction))
            folder = dest/str(len(rows))
            if detector:
                results.append(detector.inspect(data, raw_dir=folder)["bowl"])
            result = results[len(rows)]
            check(sha256(data).hexdigest() == result["image_sha256"], "challenge input drift")
            after = extract(folder, stream, 1, result)
            diagnosis = degradation(before, after)
            outcome = judge(result, params["roi"])["unique_at_roi"]
            rows.append(dict(source=folder.name, anchor=c["ref"], side=side, factor=factor,
                             intervention="detail" if factor else "mask", diagnosis=diagnosis,
                             outcome=loss_outcome(after, outcome, diagnosis)))
    if detector:
        save(dest/"results.json", results)
    return rows


def loss_outcome(after, hit, diagnosis):
    if hit:
        return "retained"
    if after.status in ("unique", "ambiguous"):
        return "off_roi" if after.status == "unique" else "ambiguous"
    return diagnosis["hypothesis"]


def fixed_view(samples, dest, sources):
    """Hold apparent extent constant. This experiment is disjoint from policy inputs."""
    anchors = {}
    cases = []
    for c in samples:
        if c["side"] == "clear":
            anchors[c["frame"], c["width_bin"]] = c
        elif c["side"] in OPPOSITE and c["fraction"] in (1/3, .5):
            cases.append(("mask", c))
    raw = (dest/"detail.json").read_bytes()
    levels = set()
    for i, c in enumerate(json.loads(raw)):
        k, w, f = c["frame"], c["width_bin"], c["factor"]
        levels.add((k, w, f))
        data, params = detail_sample(sources[k], BOXES[k] if k else VIDEO_BOX,
                                     None if w == "native" else w, f)
        result = c["result"]
        check(c["raw"] == f"raw/{i:03}" and sha256(data).hexdigest() == result["image_sha256"]
              and all(c[u] == v for u, v in judge(result, params["roi"]).items()), "detail drift")
        cases.append(("detail", dict(c, dir=dest/c["raw"], ref="detail/"+c["raw"])))
    check(len(anchors) == 19 and len(cases) == 171 and
          levels == {(k, w, f) for k, w in anchors for f in (2, 4, 8)}, "incomplete fixed-view data")
    counts = defaultdict(Counter)
    rows = []
    for kind, case in cases:
        anchor = anchors[case["frame"], case["width_bin"]]
        stream = anchor["source_image"]
        before = extract(anchor["dir"], stream, 0, anchor["result"])
        after = extract(case["dir"], stream, 1, case["result"])
        diagnosis = degradation(before, after)
        if not anchor["unique_at_roi"]:
            outcome = "no_reference"
        else:
            outcome = loss_outcome(after, case["unique_at_roi"], diagnosis)
        counts[kind][outcome] += 1
        rows.append(dict(source=case["ref"], anchor=anchor["ref"], intervention=kind,
                         outcome=outcome, diagnosis=diagnosis))
    return dict(sha256=sha256(raw).hexdigest(), counts=counts, rows=rows)


def two_steps(group):
    """One rollout per mask, always paying for the first enlargement."""
    starts = [t for t in group if t["width"] == 24 and t["old"]]
    second = {t["prefix"][0]: t for t in group if t["width"] == 48}
    counts = Counter(starts=len(starts))
    for t in starts:
        follow = second[t["source"]]
        check(follow["source"] == t["next"]["enlarge"]["source"], "prefix mismatch")
        if not follow["old"]:
            counts["early_hit" if follow["first"] else "held"] += 1
        else:
            counts["continued"] += 1
            for k, v in follow["next"].items():
                counts[k] += v["hit"]
            switch = follow["advice"]["preference"] == "change_side"
            counts["dynamic_switch"] += switch
            for alt in ("opposite", "relief"):
                counts["dynamic_"+alt] += follow["next"][alt if switch else "enlarge"]["hit"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new report in the experiment directory")
    parser.add_argument("--model", type=Path, help="generate extra samples in a new directory before replay")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    sys.addaudithook(offline)
    home = args.root/"2026-12-12_619_v5/semantic_vision/household"
    video = args.root/"2026-12-13_619_liu/review/frame-0000.png"
    folder = args.root/"2026-12-13_619_target_visibility/cpu"
    dest = args.out.parent
    frames = frozen(home/"report.json", REPORT)["frames"]
    original = frozen(folder/"pixels.json", PIXELS)["cases"]
    detector = TabletopDetector(args.model) if args.model else None
    if detector:
        generate(detector, dest, home, frames, video)
    raw = (dest/"extra.json").read_bytes()
    extra = json.loads(raw)
    check(extra["model"] == MODEL_SHA and tuple(extra["video_box"]) == VIDEO_BOX, "extra profile drift")
    sources = {k: verified(home/frames[k-1]["image"], frames[k-1]["image_sha256"]) for k in BOXES}
    sources[0] = verified(video, VIDEO_FRAME)
    if detector:
        make_detail(detector, dest/"detail", sources)
    samples = []
    for c in original[3:]:
        samples.append(dict(c, dir=folder/c["raw"], ref="pixels/"+c["raw"]))
    for i, c in enumerate(extra["samples"]):
        k, w = c["frame"], c["width_bin"]
        image, params = probe(sources[k], BOXES[k] if k else VIDEO_BOX, None if w == "native" else w,
                              c["side"], c["fraction"])
        result = c["result"]
        check(c["raw"] == f"raw/{i:03}" and sha256(image).hexdigest() == result["image_sha256"]
              and c["source_image"] == sha256(sources[k]).hexdigest()
              and all(c[u] == (list(v) if isinstance(v, tuple) else v) for u, v in params.items())
              and all(c[u] == v for u, v in judge(result, params["roi"]).items()),
              "extra outcome drift")
        extract(dest/c["raw"], c["source_image"], i, result)
        samples.append(dict(c, dir=dest/c["raw"], ref="extra/"+c["raw"]))
    rows = evaluate(samples)
    old = {t["source"]: t for t in paired(original)}
    for r in rows:
        if r["frame"]:
            t = old[r["source"].removeprefix("pixels/")]
            check(t["action"] == r["old"] and (not t["action"] or (
                t["followups"]["enlarge"]["hit"] == r["next"]["enlarge"]["hit"] and
                t["followups"]["change_side"]["hit"] == r["next"]["opposite"]["hit"])), "pair drift")
    groups = dict(original=[r for r in rows if r["frame"]], video=[r for r in rows if not r["frame"]])
    for k in BOXES:
        groups[str(k)] = [r for r in rows if r["frame"] == k]
    for name in ("original", "video"):
        groups[name+"_uninterrupted"] = [r for r in groups[name] if
            all(t["old"] for t in groups[name] if t["source"] in r["prefix"][:-1])]
    probes = challenge(dest/"challenge", detector, samples, sources)
    video_rows = video_history(detector, dest/"video", video.parent)
    save(args.out, dict(model=MODEL_SHA, pixels=PIXELS, report=REPORT, extra=sha256(raw).hexdigest(),
                        groups={k: summary(v) for k, v in groups.items()}, rows=rows,
                        two_steps={k: two_steps(groups[k]) for k in ("original", "video")},
                        fixed_view=fixed_view(samples, dest/"detail", sources),
                        challenge=probes, challenge_counts=Counter(t["intervention"]+"/"+t["outcome"] for t in probes),
                        real_video=video_rows, review=REVIEW,
                        digital=digital_replay(dest/"digital", detector, video.parent, video_rows),
                        context_controls={mode: digital_replay(dest/mode, detector, video.parent, video_rows, mode)
                                          for mode in ("center", "pad")},
                        real_gif=live_sequences(home, frames)))


if __name__ == "__main__":
    main()
