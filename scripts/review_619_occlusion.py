"""Audit false occlusions and rank recorded frames with nearby fusion evidence only."""
import argparse
from collections import Counter
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scene_memory.occlusion_review import review_neighbours
from scene_memory.recognition_utility import progress
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.target_visibility import project
from scripts.audit_619_chen_views import digest
from scripts.audit_619_full_scene import read_package
from scripts.check_619_recognition_depth import predict, rank
from scripts.evaluate_619_target_visibility import inputs
from scripts.replay_619_v5 import offline, check


def witnesses(xyz, ids, pose):
    """Record the actual closest point in the legacy angular bucket, including self."""
    delta = xyz-pose[:3, 3]
    dist = np.linalg.norm(delta, axis=1)
    valid = np.flatnonzero((dist > .0001) & (dist <= 4))
    x, y, z = delta[valid].T
    az = np.floor(np.degrees(np.arctan2(y, x))+180).astype(int) % 360
    el = np.clip(np.floor(np.degrees(np.arcsin(z/dist[valid]))+90).astype(int), 0, 179)
    bins = np.full(len(xyz), -1, dtype=int)
    bins[valid] = az + 360*el
    near = valid[np.isin(bins[valid], bins[ids])]
    first = {bins[i]: i for i in near[np.argsort(dist[near])[::-1]]}
    nearest = np.array([first.get(ray, -1) for ray in bins[ids]])
    gap = dist[ids]-dist[nearest]
    return nearest, gap


def depth(root, frame, hashes):
    def load(name):
        path = f"results/{name}{frame:06}.png"
        raw = (root/path).read_bytes()
        sha = digest(raw)
        check(hashes.setdefault(path, sha) == sha, "depth changed")
        with Image.open(BytesIO(raw)) as image:
            check(image.size == (1280, 960), "wrong image size")
            return np.asarray(image)
    dep = load("depth")/1000.
    return dep, (load("mask") != 0) | (dep > 5.46)


def diagnose(xyz, ids, poses, k, i, dep, mask, labels):
    pose = poses[i]
    p = project((xyz[ids]-pose[:3, 3]) @ pose[:3, :3], k)
    donor, gap = witnesses(xyz, ids, pose)
    q = project((xyz[donor]-pose[:3, 3]) @ pose[:3, :3], k)
    old = (gap <= .055) & (donor >= 0) & p.in_frame & (p.distance >= .4)
    states = p.depth_states(dep, mask, .055)
    valid = p.in_frame & (p.distance >= .4) & (p.distance <= 4)
    shifts = {}
    for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]:
        # Shift the lookup coordinates, never wrap an image edge.
        moved = project((xyz[ids]-pose[:3, 3]) @ pose[:3, :3],
                        dict(k, cx=k["cx"]+dx, cy=k["cy"]+dy))
        shifts[f"{dx},{dy}"] = int((moved.depth_states(dep, mask, .055) == "matched").sum())
    details = []
    donor_states = q.depth_states(dep, mask, .055)
    for j in np.flatnonzero(valid):
        block = int(donor[j])
        details.append(dict(id=int(ids[j]), uv=p.uv[j].tolist(), optical_z_m=float(p.z[j]),
                            measured=states[j], old=bool(old[j]), closest=block,
                            closest_label=int(labels[block]), closest_depth_state=donor_states[j],
                            range_gap_m=float(gap[j]), offset_px=float(np.linalg.norm(p.uv[j]-q.uv[j]))))
    return dict(points=details, shifts_px=shifts)


def choices(views, supported):
    # The photographed target has known trace points. Rank opportunities for
    # verification by distinct supported IDs, using the previous utility for ties.
    def objective(pair):
        return (len(set().union(*(supported[i] for i in pair))),
                progress([views[i] for i in pair])[-1])
    return {n: max(combinations(sorted(views), n), key=objective) for n in (1, 2)}


def weighted_support(target, supported, observations, sources, scale):
    """Use in-frame non-returns to discount anticipated sampling, not to infer absence."""
    total = np.zeros(len(sources))
    matched = np.zeros(len(sources))
    for f, p, states, metres in observations:
        # Compare image displacement in units of one projected transverse probe.
        delta = np.linalg.norm(p.uv-target.uv, axis=1)
        width_ratio = delta*target.z/(target.fx*scale)
        weight = ((sources != f) & p.in_frame)/(1+(metres/scale)**2+width_ratio**2)
        total += weight
        matched += weight*(states == "matched")
    return np.divide(matched, total, out=np.zeros_like(total), where=supported & (total > 0))


def weighted_rank(views, weights):
    def objective(pair):
        best = np.maximum.reduce([weights[i] for i in pair])
        return float(best.sum()), progress([views[i] for i in pair])[-1]
    return {n: max(combinations(sorted(views), n), key=objective) for n in (1, 2)}


def scores(picks, truth):
    result = {}
    for n, pair in picks.items():
        result[n] = dict(frames=pair, measured={tol: len(set().union(*(truth[i][tol] for i in pair)))
                                               for tol in (30, 55, 100)})
    return result


def totals(frames, details, supported):
    values = {}
    for mode in ("old", "review", "union"):
        counts = Counter()
        for i in frames:
            for row in details[i]["points"]:
                if mode == "old":
                    positive = row["old"]
                elif mode == "review":
                    positive = row["id"] in supported[i]
                else:
                    positive = row["old"] or row["id"] in supported[i]
                counts[("picked_" if positive else "other_")+row["measured"]] += 1
        values[mode] = dict(counts)
    return values

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(
        "artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(offline)
    members = read_package(args.package)
    xyz, groups, k, report = inputs(args.rgbd, members)
    ids = groups[203]
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as data:
        sources = data["uv_frame"][ids, 2].astype(int)
        labels = data["object_id"]
    poses = np.loadtxt(args.rgbd/"traj.txt").reshape(-1, 4, 4)
    frames = json.loads(members["results/frames.json"])["frames"]
    fusion = {f["frame"] for f in frames if f["role"] == "fusion"}
    held = [f["frame"] for f in frames if f["role"] == "holdout"]
    check(len(fusion) == 414 and len(held) == 69 and fusion.isdisjoint(held), "frame split")
    _, rows = np.unique(np.floor(xyz[ids]/.05), axis=0, return_inverse=True)
    rows = rows.ravel()
    index = ProjectedCoverage("diagnostic-203", report["cloud_sha256"], 203, "paper-only/5cm",
                              frozenset(rows.tolist()))
    views = {i: predict(xyz, ids, rows, index, poses[i], k) for i in held}
    cache, hashes, projections = {}, {}, {}
    for f in sorted(fusion):
        pose = poses[f]
        p = project((xyz[ids]-pose[:3, 3]) @ pose[:3, :3], k)
        if p.in_frame.any():
            projections[f] = p
            cache[f] = p.depth_states(*depth(args.rgbd, f, hashes), .055)
    estimates = {}
    for radius in (.25, .5, .75):
        supported, votes = {}, {}
        weights = {s: {} for s in (.08, .12, .16)}
        for i in held:
            pose = poses[i]
            p = project((xyz[ids]-pose[:3, 3]) @ pose[:3, :3], k)
            eligible = p.in_frame & (p.distance >= .4) & (p.distance <= 4)
            refs = [f for f in cache if np.linalg.norm(poses[f, :3, 3]-pose[:3, 3]) <= radius]
            states = np.array([cache[f] for f in refs], dtype=str).reshape(-1, len(ids))
            evidence = review_neighbours(states, refs, sources, i, fusion)
            supported[i] = set(ids[eligible & evidence.supported].tolist())
            observations = [(f, projections[f], cache[f], np.linalg.norm(poses[f, :3, 3]-pose[:3, 3]))
                            for f in refs]
            for scale, scores_by_view in weights.items():
                scores_by_view[i] = weighted_support(p, eligible & evidence.supported,
                                                     observations, sources, scale)
            votes[i] = dict(refs=refs, selected=sorted(supported[i]), matches=evidence.matches.tolist(),
                            weights=weights[.12][i].tolist(),
                            nearer=evidence.nearer.tolist(), farther=evidence.farther.tolist())
        estimates[radius] = (supported, votes, choices(views, supported),
                             {s: weighted_rank(views, w) for s, w in weights.items()})
    original = {n: rank(views, n, False) for n in (1, 2)}
    # Only after ranking, join to the measured states; never use held pixels as neighbours.
    details, truth = {}, {}
    for i in held:
        raw, mask = depth(args.rgbd, i, hashes)
        details[i] = diagnose(xyz, ids, poses, k, i, raw, mask, labels)
        truth[i] = {tol: set(report["paper"][i]["tolerances"][tol]["ids"])
                    if i in report["paper"] else set() for tol in (30, 55, 100)}
        check({p["id"] for p in details[i]["points"] if p["measured"] == "matched"} ==
              {p["id"] for p in details[i]["points"] if p["id"] in truth[i][55]}, "depth drift")
    results = {}
    for radius, (supported, votes, picks, weighted) in estimates.items():
        results[radius] = dict(scores=scores(picks, truth), votes=votes,
                               weighted={s: scores(ranks, truth) for s, ranks in weighted.items()},
                               focus=totals([374, 409], details, supported),
                               other=totals(set(held)-{374, 409}, details, supported))
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(source_points=ids.tolist(), source_frames=sources.tolist(),
                       files=hashes, frames=details, original=scores(original, truth), review=results,
                       scope="Review priority only. No returned visibility, motion or object verdict."),
                  out, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
