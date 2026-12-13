"""Offline blocked-pixel controls and two-reference reinspection of archived D3."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scene_memory.sparse_reinspection import SparseFrame, sample_request, _colour
from io import BytesIO
from PIL import Image
from scene_memory.surface_recovery import Witness, corroborate, estimate, surface_samples
from scene_memory.target_visibility import project
from scripts.evaluate_619_sparse_reinspection import unpack, box_of, SOURCE, TASKS

NESTED = "6161c12b619af57e97148515a90329216f7c0a271d8ea9f350020e9c72523069"
D3 = Path("data/handover/d3_619_v1/rgbd_conceptgraphs")
PACKAGE = Path("artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip")


def blocked(frame, box, colour, selection, side):
    """Hold out whole image tiles before checking the candidate or fitting.

    Nine disjoint folds. Evaluation population uses measured members, not
    model colour scores. Each target pixel is in exactly one test fold.
    """
    samples = frame.samples
    x, y, r, b = box
    u, v, z = samples[:, :3].T
    inside = (x <= u) & (u < r) & (y <= v) & (v < b)
    folds = ((u//side) % 3)*3 + (v//side) % 3
    trials = []
    for k in range(9):
        keep = folds != k
        fresh = SparseFrame(frame.digest, frame.png, samples[keep])
        review = fresh.assess(fresh.digest, box, colour, selection[keep])
        surface = surface_samples(fresh, review, selection[keep])
        for i in np.flatnonzero(~keep & inside & selection & (z >= 200) & (z <= 4000)):
            uv = [int(u[i]), int(v[i])]
            prediction = estimate(surface, uv, gap_px=0)
            trials.append(dict(pixel=uv, fold=k, actual_mm=int(z[i]), **prediction))
    return trials


def metrics(rows, key):
    errors = [abs(r[key]-r["actual_mm"]) for r in rows if r[key] is not None]
    return dict(n=len(errors), unknown=len(rows)-len(errors),
                mae_mm=float(np.mean(errors)) if errors else None,
                p95_mm=float(np.percentile(errors, 95)) if errors else None,
                over_20mm=sum(x > 20 for x in errors))


def propose_unmeasured(frame, review, samples, stride=4):
    """Separate estimates on a fixed pixel grid. Never fill another cluster's pixels."""
    if not len(samples) or review["state"] != "supported":
        return dict(grid=[], reasons={})
    with Image.open(BytesIO(frame.png)) as image:
        match = _colour(np.asarray(image), review["colour"])
    x, y, r, b = review["box"]
    measured = {tuple(pair) for pair in frame.samples[:, :2]}
    reasons, grid = Counter(), []
    for u in range(x+2, r-2, stride):
        for v in range(y+2, b-2, stride):
            if (u, v) in measured or not match[v-2:v+3, u-2:u+3].all():
                continue
            pred = estimate(samples, (u, v), gap_px=0)
            reasons[pred["reason"]] += 1
            if pred["plane"] is not None:
                grid.append(dict(u=u, v=v, estimated_mm=pred["plane"], neighbours=pred["count"]))
    return dict(stride=stride, digest=frame.digest, grid=grid, reasons=reasons)


def surfaces():
    streams, obs, _, _ = unpack()
    results = {}
    for colour, (_, key) in TASKS.items():
        item = obs[key]
        frame, owners = streams[item["frame"]]
        selection = owners == item["index"]
        box = box_of(item)
        review = frame.assess(frame.digest, box, colour, selection)
        samples = surface_samples(frame, review, selection)
        patch = sample_request(frame, review, box, colour)
        entry = dict(review=review, patch=patch, accepted=len(samples),
                     estimates=propose_unmeasured(frame, review, samples))
        if patch:
            x, y, r, b = patch
            entry["patch_centre"] = estimate(samples, [(x+r)//2, (y+b)//2], gap_px=0)
        elif len(samples):
            entry["blocks"] = {}
            for size in (4, 12, 24):
                rows = blocked(frame, box, colour, selection, size)
                common = [r for r in rows if r["plane"] is not None]
                methods = ("nearest", "median", "plane")
                entry["blocks"][size] = dict(reasons=Counter(r["reason"] for r in rows),
                    overall={m: metrics(rows, m) for m in methods},
                    paired={m: metrics(common, m) for m in methods}, trials=rows)
        results[key] = entry
    return results


def measured_history():
    from scripts.evaluate_619_active_reinspection import read_scene, rgb
    from scripts.review_619_occlusion import depth

    raw = Path("artifacts/2026-12-13_619_nested_history/final.json").read_bytes()
    if sha256(raw).hexdigest() != NESTED:
        raise ValueError("unexpected archive")
    frozen = json.loads(raw)
    index, xyz, source, poses, intr, _, _, hashes = next(
        row for row in read_scene(D3, PACKAGE) if row[0].surface == 79)
    rows = frozen["observations"]
    keep = ~np.isin(source, [r["frame"] for r in rows])
    ids = np.array(sorted(index.universe))[keep]
    if (index.graph != frozen["graph"] or ids.tolist() != frozen["anchors"]
            or source[keep].tolist() != frozen["source_frames"]):
        raise ValueError("reference provenance drift")
    for row in rows:
        f = row["frame"]
        pose = poses[f]
        p = project((xyz[keep]-pose[:3, 3]) @ pose[:3, :3], intr)
        depth_m, excluded = depth(D3, f, hashes)
        valid = ((p.depth_states(depth_m, excluded, .055) == "matched")
                 & (p.distance >= .4) & (p.distance <= 4.))
        if (sha256(rgb(D3, f, hashes)).hexdigest() != row["digest"]
                or ids[valid].tolist() != row["matched"]):
            raise ValueError("frame or depth support mismatch")
        for side in row["sides"]:
            for proposal in side:
                box = proposal["box"]
                inside = ((p.uv >= box[:2]) & (p.uv < box[2:])).all(1)
                if ids[inside & valid].tolist() != proposal["ids"]:
                    raise ValueError("proposal changed")
    if any(frozen["files"].get(k) != v for k, v in hashes.items()):
        raise ValueError("input mismatch")
    return rows, poses, frozen["graph"], frozen["clipped"]


def observe(row, pose, scope, pair, allowed):
    def points(key):
        return frozenset(row["sides"][key[0]][key[1]]["ids"])
    common = points(pair[0]) & points(pair[1]) if pair else frozenset()
    return Witness(scope, row["frame"], row["digest"], tuple(pose[:3, 3]),
                   tuple(pose[:3, 2]), common, allowed)


def views():
    rows, poses, graph, clipped = measured_history()
    output = {}
    for start, end in ((43, 52), (437, 475)):
        scope = f"{graph}:79:{start}"
        references, trials, crops = [], [], []
        for row in rows:
            f = row["frame"]
            if not start <= f <= end:
                continue
            pair = row["selected"]["kind"]
            current = observe(row, poses[f], scope, pair, pair is not None)
            if len(references) < 2:
                if current.compatible and (not references or (
                        current.distinct(references[0]) and len(current.points & references[0].points) >= 3)):
                    references.append(current)
                continue
            result = corroborate(*references, current)
            # Existing crop panel: replace the current frame only, never a new vote.
            for variant in clipped.get(str(f), []):
                alternative = variant["selected"]["kind"]
                w = observe(dict(variant, digest=row["digest"]), poses[f], scope,
                            alternative, alternative is not None)
                crops.append(dict(frame=f, rect=variant["crop"]["rect"],
                                  selected=corroborate(*references, w),
                                  grade=variant["scores"].get("kind")))
            # Project all candidate pairs before consulting the scoring probes.
            judged = {}
            for item in row["all_pairs"]:
                a, b = item["a"], item["b"]
                trial = observe(row, poses[f], scope, (a, b), True)
                overlap = corroborate(*references, trial)
                judged[tuple(a), tuple(b)] = dict(overlap=overlap, gate=item["kind"])
            controls = {}
            for role, label in row["labels"].items():
                if role in ("same", "other") and label:
                    controls[role] = judged[tuple(label["a"]), tuple(label["b"])]
            trials.append(dict(frame=f, grade=row["scores"].get("kind"), selected=result,
                               current_pair=pair, controls=controls))
        output[start] = dict(reference_frames=[w.frame for w in references], trials=trials, crops=crops)
    return output


def summarize(groups):
    """Count location grades and negatives separately; no credit for unmarked frames."""
    summary = {}
    for name in ("trials", "crops"):
        rows = [r for group in groups.values() for r in group[name]]
        result = {method: Counter() for method in ("upstream", "first", "relaxed", "dual")}
        for row in rows:
            sel = row["selected"]
            grade = row["grade"] or "unmarked"
            eligible = sel["reason"] not in ("unconfirmed_current", "repeat")
            for mode, accepted in (("upstream", row.get("current_pair") is not None if name == "trials"
                                    else sel["reason"] != "unconfirmed_current"),
                                   ("first", sel["first"]), ("dual", sel["dual"]),
                                   ("relaxed", eligible and sel["hits"][0] >= 2)):
                result[mode][grade if accepted else "withheld_"+grade] += 1
        summary[name] = result
    for role in ("same", "other"):
        controls = [row["controls"][role] for group in groups.values()
                    for row in group["trials"] if role in row["controls"]]
        summary[role] = {mode: sum(c["overlap"][mode] for c in controls) for mode in ("first", "dual")}
        summary[role].update(n=len(controls),
                             gated_dual=sum(c["gate"] == "compatible" and c["overlap"]["dual"]
                                            for c in controls))
    return summary


def evaluate():
    groups = views()
    return dict(chen=SOURCE, history=NESTED, surfaces=surfaces(), views=groups, summary=summarize(groups),
                scope="Archived location support and estimates only; no physical binding.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, allow_nan=False, indent=2)
    for size, trial in report["surfaces"]["B2-2"]["blocks"].items():
        print(size, trial["paired"])
    for region in report["views"].values():
        print(region["reference_frames"], [r["frame"] for r in region["trials"] if r["selected"]["dual"]])
