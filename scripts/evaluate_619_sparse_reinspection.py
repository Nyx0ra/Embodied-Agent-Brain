"""Recheck the nine 619 RGB frames using only the packed sparse measurements."""
import argparse
from base64 import b64decode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scene_memory.identity_recovery import Reading, Recovery, Reference
from scene_memory.sparse_reinspection import SparseFrame, Station, next_look, sample_request

ROOT = Path("artifacts/2026-12-13_619_chen_rgbd")
SOURCE = "63ed71a3706c8b9c10336e13ad2876c574489c6dd76f00e2690226fc8545b497"
# Task attributes and retrospective review strata. Never passed to the station ranker.
TASKS = {"pink": (374, "B2-2"), "light_blue": (374, "B2-4"), "green": (373, "A4-3")}


def unpack():
    data = (ROOT/"D3619_实拍点云全场对比.html").read_bytes()
    if sha256(data).hexdigest() != SOURCE:
        raise ValueError("unexpected input")
    payload = data.split(b'<script id="payload" type="application/json">')[1].split(b"</script>")[0]
    d = json.loads(payload)
    branch = d["branches"]["combined"]
    n = branch["new_count"]-branch["points"]
    packed = np.frombuffer(b64decode(d["bytes"]), np.uint8).reshape(branch["new_count"], 13)
    prior, added = packed[:-n], packed[-n:]
    xyz = prior[:, :6].copy().view("<i2") / 1000.
    ids = prior[:, 6:8].copy().view("<u2").ravel()
    uv = np.frombuffer(b64decode(d["uv"]), "<u2").reshape(n, 2)
    depth = np.frombuffer(b64decode(d["extra"]), "<u2").reshape(n, 3)[:, :1]
    samples = np.column_stack((uv, depth, added[:, 8:11]))
    owner = added[:, 11]
    obs = {row["obs"]: row for row in d["obs"]}
    if (len(obs) != len(d["obs"]) or not all(row["index"] == i and
            int((owner == i).sum()) == row.get("kept_points", 0)
            for i, row in enumerate(d["obs"], 1))):
        raise ValueError("changed observation order")
    streams, stations = {}, []
    for key, record in d["frames"].items():
        png = b64decode(record["rgb"].split(",")[1])
        digest = sha256(png).hexdigest()
        selected = np.isin(owner, [v["index"] for v in obs.values() if v["frame"] == key])
        if int(selected.sum()) != record["count"] or png != (ROOT/(key+".png")).read_bytes():
            raise ValueError("wrong frame")
        streams[key] = SparseFrame(digest, png, samples[selected]), owner[selected]
        stations.append(Station(key, digest, record["x"], record["y"], record["yaw"], record["yaw_delta"]))
    if sum(len(s.samples) for s, _ in streams.values()) != n:
        raise ValueError("unaccounted pixels")
    return streams, obs, stations, {k: xyz[ids == k, :2] for k in (373, 374)}


def box_of(row):
    return np.rint(np.array(row["bbox_2d"])*[.64, .48, .64, .48]).astype(int).tolist()


def membership(frame, box):
    x, y, r, b = box
    u, v = frame.samples[:, :2].T
    return (x <= u) & (u < r) & (y <= v) & (v < b)


def patch_stats(frame, owners, box, selector, colour):
    if box is None:
        return None
    inside = membership(frame, box)
    evidence = frame.assess(frame.digest, box, colour, selector)
    return dict(box=box, all_samples=int(inside.sum()), owners=Counter(map(int, owners[inside])),
                proposed=evidence["proposed"], target_pixels=evidence["compatible"],
                colour_fraction=evidence["rgb_fraction"])


def depth_controls(frame, owners, selector, box, colour, obs):
    """Interventions only; no inserted samples. Flattening z is synthetic."""
    keep = np.ones(len(owners), bool)
    flat = frame.samples.copy()
    flat[:, 2] = 700
    def run(samples, kept):
        probe = SparseFrame(frame.digest, frame.png, samples[kept])
        result = probe.assess(frame.digest, box, colour, selector[kept])
        return {k: result[k] for k in ("state", "order", "nearer_count", "nearer_gap_mm")}
    names = {o["index"]: k for k, o in obs.items()}
    removed = {names[i]: run(frame.samples, owners != i) for i in np.unique(owners[~selector])}
    absent = frame.samples.copy()
    absent[:, 2] = 0
    return dict(no_z=run(absent, keep), constant_z=run(flat, keep),
                proposal_only=run(frame.samples, selector), leave_out=removed)


def review(streams, obs, key, colour):
    row = obs[key]
    frame, owners = streams[row["frame"]]
    box = box_of(row)
    sel = owners == row["index"]
    mask = membership(frame, box)
    decision = frame.assess(frame.digest, box, colour, sel)
    baseline = dict(rgb_box=decision["colour_hit"], any_box_depth=int(mask.sum()) >= 12,
                    source_depth=decision["proposed"] >= 12,
                    source_colour=decision["compatible"] >= 12 and
                    decision["compatible"] >= .65*decision["proposed"])
    cx, cy = (box[0]+box[2])//2, (box[1]+box[3])//2
    patches = {}
    for side in (11, 15, 21, 25, 31):
        h = side//2
        centre = (cx-h, cy-h, cx+h+1, cy+h+1)
        patch = sample_request(frame, decision, box, colour, side=side)
        patches[side] = {name: patch_stats(frame, owners, loc, sel, colour)
                         for name, loc in (("centre", centre), ("requested", patch))}
    variants = {}
    for pad in (-8, -4, 0, 4, 8):
        expanded = tuple(c+pad*sign for c, sign in zip(box, (-1, -1, 1, 1)))
        variants[pad] = frame.assess(frame.digest, expanded, colour, sel)
    # Consumer uses the same exposure exactly once. A rejected cluster
    # cannot vote for the target, and a nearer neighbour needs clarification.
    cue = {"sample_conflict": "conflict", "missing_depth": "missing",
           "layer_ambiguity": "ambiguous", "supported": "match"}.get(decision["state"], "missing")
    if decision["order"] == "nearer_neighbour":
        cue = "ambiguous"
    ref = Reference(colour, row["frame"], SOURCE, "frames")
    memory = Recovery(ref, 8).step(Reading(ref, 0, frame.digest, cue, tuple(box) if cue == "match" else ()))
    return dict(source=key, proposed_total=int(sel.sum()), masked_owners=Counter(map(int, owners[mask])),
                baselines=baseline, result=decision, memory=memory, patches=patches, crop_stress=variants,
                depth_controls=depth_controls(frame, owners, sel, box, colour, obs))


def selection(stations, xy):
    centre = np.median(xy, axis=0)
    nearest = min(stations, key=lambda s: np.linalg.norm(centre-(s.x_m, s.y_m)))
    return dict(ordered=stations[0].name, nearest=nearest.name,
                centre=next_look(stations, [centre], [], budget=1)["frame"],
                spread=next_look(stations, xy, [], budget=1)["frame"])


def evaluate():
    streams, obs, stations, surfaces = unpack()
    # Each location is scored once. Only then consult detector output.
    choices = {k: selection(stations, xy) for k, xy in surfaces.items()}
    angles = {k: {a: next_look(stations, xy, [], budget=1, half_angle=a)
                  for a in (25, 30, 35, 40, 45)} for k, xy in surfaces.items()}
    tasks = {}
    for colour, (table, key) in TASKS.items():
        row = review(streams, obs, key, colour)
        frame = obs[key]["frame"]
        hit = {k: name == frame for k, name in choices[table].items()}
        # A second look is allowed only after the actual selected result.
        if hit["spread"]:
            row["next"] = next_look(stations, surfaces[table], [row["result"]], budget=2)
            row["forced_lookalike"] = next_look(stations, surfaces[table], [row["result"]],
                                                budget=2, lookalike=True)
            row["nearest_remaining"] = selection([s for s in stations if s.name != frame],
                                                 surfaces[table])["nearest"]
        tasks[colour] = dict(**row, table=table, retrieved=hit)
    return dict(source=SOURCE, stations=[vars(s) for s in stations], choices=choices, angles=angles,
                tasks=tasks, points=sum(len(s.samples) for s, _ in streams.values()),
                scope="Retrospective sparse sample audit only. No independent identity or action.")


def local_bowl_run(folder, model):
    """One task on all frames. Use geometry only to link a detection to a sample group."""
    from scene_memory.tabletop_semantics import TabletopDetector

    streams, _, _, _ = unpack()
    detector = TabletopDetector(model)
    results = {}
    for name, (frame, owners) in streams.items():
        raw = detector.inspect(frame.png, raw_dir=folder/name)["bowl"]
        reviews = []
        for candidate in raw["candidates"]:
            pair = []
            for key in ("bbox_xyxy", "reflected_box"):
                if key not in candidate:
                    continue
                box = candidate[key]
                inside = membership(frame, box)
                groups = Counter(map(int, owners[inside]))
                # No transfer across clusters. A split vote selects none.
                chosen = next((i for i, n in groups.items() if n > inside.sum()/2), None)
                selected = owners == chosen if chosen is not None else np.zeros(len(owners), bool)
                result = frame.assess(frame.digest, box, "pink", selected)
                pair.append(dict(group=chosen, review=result))
            supported = (len(pair) == 2 and pair[0]["group"] == pair[1]["group"]
                         and all(p["review"]["state"] == "supported" for p in pair))
            reviews.append(dict(pair=pair, supported=supported))
        results[name] = dict(raw=raw, reviews=reviews, physical_identity="unknown")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.model:
        report["local_bowl"] = local_bowl_run(args.output.with_suffix(".raw"), args.model)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(report["choices"])
    for name, trial in report["tasks"].items():
        print(name, trial["result"]["state"], trial["result"]["order"], trial.get("next"))
