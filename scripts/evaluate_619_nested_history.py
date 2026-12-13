"""Offline D3 chair evidence and ambiguity history, with scoring-only probes."""
import argparse
from dataclasses import replace
from itertools import combinations, product
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scene_memory.local_recheck import tile
from scene_memory.identity_history import Exposure, Proposal, assess_pair, core_depth
from scene_memory.target_visibility import project
from scripts.review_619_occlusion import depth
from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA, _iou
from scripts.evaluate_619_active_reinspection import read_scene, rgb
from scripts.evaluate_619_recognition_history import save
from scripts.evaluate_619_recognition_review import decode
from scripts.replay_619_v5 import check, offline


FRAMES = (*range(43, 53), 437, 444, 451, 458, *range(468, 476))
CANVAS = (0, 0, 1280, 960)


def collect(args):
    detector = TabletopDetector(args.model)
    config = (args.model.parent/"config.json").read_bytes()
    check(sha256(config).hexdigest() == "2146837ddc24e4ab5e7c39d96ffe986d1d9048fdd4d02b37a0af5b59b17821c1",
          "class map mismatch")
    dest = args.root/"raw"
    dest.mkdir(exist_ok=False, parents=True)
    files = {}
    for f in FRAMES:
        data = rgb(args.rgbd, f, files)
        detector.inspect(data, raw_dir=dest/sha256(data).hexdigest())
    save(args.root/"inputs.json", dict(files=files, model=MODEL_SHA))


# Post hoc visual landmarks on chair surfaces. Used only AFTER scoring every pair.
# Each pair of clicks describes which visible chair the proposal covers.
PROBES = {
    44: (((390, 540), (420, 690)), ((100, 741), (211, 534))),
    45: (((384, 195), (435, 378)), ((622, 205), (674, 244))),
    46: (((634, 222), (345, 656)), ((315, 416), (383, 420))),
    47: (((391, 329), (595, 93)), ((242, 139), (296, 115))),
    48: (((482, 307), (731, 347)), ((434, 122), (533, 102))),
    49: (((720, 277), (956, 315)), ((665, 78), (744, 105))),
    50: (((1071, 350), (772, 645)), ((671, 418), (786, 405))),
    51: (((1075, 613), (1131, 703)), ((675, 714), (799, 720))),
    52: (((1200, 582), (1229, 725)), ((864, 724), (975, 715))),
    437: (((858, 200), (904, 241)), ((1127, 189), (1115, 238))),
    444: (((901, 198), (960, 240)), ((1182, 196), (1212, 235))),
    451: (((1203, 211), (1219, 260)), None),
    458: (((1212, 357), (1214, 423)), None),
    470: (((1055, 722), (1092, 808)), ((1101, 438), (1051, 571))),
    471: (((1062, 421), (1044, 530)), ((1103, 146), (1040, 279))),
    472: (((1078, 451), (1056, 557)), ((1114, 140), (1040, 288))),
    473: (((1086, 452), (1085, 562)), ((1123, 155), (1058, 288))),
    474: (((1070, 469), (1100, 580)), ((1128, 147), (1063, 287))),
}


def exposure(args, index, xyz, pose, k, f, files, *, variant=None):
    p = project((xyz-pose[:3, 3]) @ pose[:3, :3], k)
    z, mask = depth(args.rgbd, f, files)
    valid = (p.depth_states(z, mask, .055) == "matched") & (p.distance >= .4) & (p.distance <= 4.)
    ids = np.array(sorted(index.universe))
    image = rgb(args.rgbd, f, files)
    digest = sha256(image).hexdigest()
    if variant is None:
        rows = decode(args.root/"raw", dict(rect=CANVAS, digest=digest))
    else:
        dest, record = variant
        check(sha256(tile(image, record["rect"])).hexdigest() == record["digest"], "crop drift")
        rows = decode(dest/"raw", record)
    sides = []
    for direction in rows:
        candidates = []
        for score, label, box in direction:
            if label != 56 or score < .45:
                continue
            inside = ((p.uv >= box[:2]) & (p.uv < box[2:])).all(1)
            rival = any(cat != label and s >= score-.15 and _iou(box, b) >= .5
                        for s, cat, b in direction)
            support = inside & valid
            u, v = np.rint(p.uv[support]).astype(int).T
            anchor = float(np.median(z[v, u])) if len(u) >= 3 else None
            candidates.append(Proposal(tuple(box), score, frozenset(ids[support].tolist()),
                                       core_depth(z, mask, box), rival, anchor))
        sides.append(tuple(candidates))
    return Exposure(index, f, digest, tuple(pose[:3, 3]), tuple(pose[:3, 2]),
                    frozenset(ids[valid].tolist()), tuple(sides))


def panel(history, canvas=CANVAS):
    now = history[-1]
    boxes = {(side, i): p for side, rows in enumerate(now.directions) for i, p in enumerate(rows)}
    judged = {}
    for a, b in combinations(boxes, 2):
        decision = assess_pair(history, a, b)
        one = assess_pair(history, a, b, use_history=False)
        judged[a, b] = dict(a=a, b=b, **decision, single=one["kind"],
                            containment_only=decision["containment"] >= .85,
                            iou_only=decision["iou"] >= .65)

    # Choose without any visual landmark, at most one cross-direction pair per policy.
    selected = {}
    for mode in ("iou_only", "containment_only", "single", "kind"):
        eligible = []
        for (a, b), pair in judged.items():
            allow = pair[mode] if mode.endswith("_only") else pair[mode] == "compatible"
            if allow and a[0] != b[0]:
                eligible.append((min(boxes[a].score, boxes[b].score), pair["iou"], a, b))
        selected[mode] = max(eligible)[2:] if eligible else None

    # Score a foreground pair across directions and its competitor in either
    # direction. Do not require the larger box to exclude the background.
    def covers(box, clicks):
        x, y, r, d = box
        return clicks and all(x <= u < r and y <= v < d for u, v in clicks)

    def pick(keys):
        return max(keys, key=lambda key: boxes[key].score, default=None)

    labels, scored, mixed = {}, {}, []
    if now.frame in PROBES and all(covers(canvas, pair) for pair in PROBES[now.frame] if pair):
        front, rear = PROBES[now.frame]
        hits = [key for key, p in boxes.items() if covers(p.box, front)]
        others = [key for key, p in boxes.items() if covers(p.box, rear) and key not in hits]
        # A box spanning both click sets that mostly duplicates a rear-only
        # proposal cannot be assigned to the foreground by these clicks.
        mixed = [key for key in hits if covers(boxes[key].box, rear)
                 and any(_iou(boxes[key].box, boxes[other].box) >= .5 for other in others)]
        hits = [key for key in hits if key not in mixed]
        for mode, choice in selected.items():
            if choice is None:
                scored[mode] = "abstain"
            elif all(key in hits for key in choice):
                scored[mode] = "front"
            elif all(key in others for key in choice):
                scored[mode] = "rear"
            elif any(key in hits for key in choice) and any(key in others for key in choice):
                scored[mode] = "cross"
            else:
                scored[mode] = "ungraded"
        a, b = (pick(key for key in hits if key[0] == s) for s in (0, 1))
        c = pick(others)
        for name, first, second in (("same", a, b), ("other", pick(hits), c)):
            labels[name] = judged[tuple(sorted((first, second)))] if first and second else None

        # Harder cases: all nested alternatives, at most once per pair.
        for name, keys in (("same_nested", combinations(hits, 2)),
                           ("other_nested", product(hits, others))):
            labels[name] = [judged[tuple(sorted(key))] for key in keys
                            if judged[tuple(sorted(key))]["containment_only"]]
    return dict(frame=now.frame, digest=now.digest, matched=sorted(now.matched),
                sides=[[dict(box=p.box, score=p.score, ids=sorted(p.points), rival=p.rival,
                             core_m=p.core_m, anchor_m=p.anchor_m) for p in side] for side in now.directions],
                labels=labels, mixed=mixed, selected=selected, scores=scored,
                all_pairs=list(judged.values()))


# Exposure stress, never a new observation. All windows share the same prefix.
def crops(frame):
    if 470 <= frame <= 474:
        return [(640, 0, 1280, h) for h in (640, 800, 960)] + [(800, 0, 1280, 640)]
    if 44 <= frame <= 52:
        return [(0, 0, 1280, 720), (0, 0, 960, 960), (320, 0, 1280, 960)]
    return []


def collect_crops(args):
    detector = TabletopDetector(args.model)
    dest = args.root/"stress"/"raw"
    dest.mkdir(exist_ok=False, parents=True)
    for f in FRAMES:
        for rect in crops(f):
            data = tile(rgb(args.rgbd, f, {}), rect)
            detector.inspect(data, raw_dir=dest/sha256(data).hexdigest())


def evaluate(args):
    cached = json.loads((args.root/"inputs.json").read_bytes())
    check(cached["model"] == MODEL_SHA, "wrong model")
    index, xyz, sources, poses, k, fusion, held, files = next(
        row for row in read_scene(args.rgbd, args.package) if row[0].surface == 79)
    # No reviewed image may supply its own point, or another observation's anchor.
    clean = ~np.isin(sources, FRAMES)
    index = replace(index, universe=frozenset(np.array(sorted(index.universe))[clean].tolist()),
                    index="source4-outside-history")
    check(len(index.universe) == 30, "reference sample changed")
    prior = args.root.parent/"2026-12-13_619_recognition_review/sensitivity"
    raw = (prior/"review.json").read_bytes()
    check(sha256(raw).hexdigest() == "d4ffcc1dcec8025db61f1bdcba4bcc21b6de3672945602a4ffb6e21924c67cdf",
          "wrong perturbation panel")
    offsets = json.loads(raw)["perturbations"]
    history, reports, stress, clipped = [], [], {}, {}
    for f in FRAMES:
        if str(f) in offsets:
            stress[f] = []
            for i, record in enumerate(offsets[str(f)]):
                dest = prior if i else args.root.parent/"2026-12-13_619_active_reinspection/wide"
                current = exposure(args, index, xyz[clean], poses[f], k, f, files, variant=(dest, record))
                stress[f].append(panel([*history, current], record["rect"]))
        if args.crops and crops(f):
            clipped[f] = []
            for rect in crops(f):
                data = tile(rgb(args.rgbd, f, files), rect)
                record = dict(rect=rect, digest=sha256(data).hexdigest())
                variant = (args.root/"stress", record)
                current = exposure(args, index, xyz[clean], poses[f], k, f, files, variant=variant)
                clipped[f].append(dict(panel([*history, current], rect), crop=record))
        history.append(exposure(args, index, xyz[clean], poses[f], k, f, files))
        reports.append(panel(history))
    check(len(stress) == 3, "missing crop stress frames")
    check(all(files[name] == digest for name, digest in cached["files"].items()), "changed RGB")
    save(args.out, dict(model=MODEL_SHA, graph=index.graph, files=files, probes=PROBES,
                        anchors=sorted(index.universe), source_frames=sources[clean].tolist(),
                        fusion_frames=sorted(fusion.intersection(FRAMES)), observations=reports,
                        stress=stress, clipped=clipped))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--package", type=Path, default=Path(
        "artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--crops", action="store_true", help="Include truncation controls")
    sys.addaudithook(offline)
    args = parser.parse_args()
    if args.model:
        if args.crops:
            collect_crops(args)
        else:
            collect(args)
    if args.out:
        evaluate(args)


if __name__ == "__main__":
    cli()
