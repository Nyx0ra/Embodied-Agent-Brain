"""Does the sampling score also recover real depth-consistent paper points?

This is a separate exposure-only diagnostic on recorded RGB-D views. It does
not attach real outcomes to Chen's virtual camera stations.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.recognition_utility import progress, WIDTHS_MM, View
from scene_memory.target_visibility import project
from scripts.audit_619_full_scene import read_package
from scripts.evaluate_619_target_visibility import inputs
from scripts.replay_619_v5 import offline, check


def predict(xyz, ids, rows, index, pose, k):
    delta = xyz - pose[:3, 3]
    d = np.linalg.norm(delta, axis=1)
    valid = np.flatnonzero((d > .0001) & (d <= 4))
    # Archived world-ray rule, now using the recorded camera origin and full rotation.
    x, y, z = delta[valid].T
    az = np.floor(np.degrees(np.arctan2(y, x))+180).astype(int) % 360
    el = np.clip(np.floor(np.degrees(np.arcsin(z/d[valid]))+90).astype(int), 0, 179)
    rays = az + 360*el
    depth = np.full(360*180, np.inf)
    np.minimum.at(depth, rays, d[valid])
    clear = np.zeros(len(xyz), dtype=bool)
    clear[valid] = d[valid] <= depth[rays]+.055
    p = project(delta[ids] @ pose[:3, :3], k)
    seen = p.in_frame & clear[ids] & (p.distance >= .4)
    mask = np.zeros(len(index.universe), dtype=bool)
    mask[rows[seen]] = True
    pixels = np.zeros((len(mask), len(WIDTHS_MM)))
    for j, mm in enumerate(WIDTHS_MM):
        hit = seen & p.sampled(mm/1000, 1e-6)
        np.maximum.at(pixels[:, j], rows[hit], p.fx*(mm/1000)/p.z[hit]*640/k["image_width"])
    return View(index, float(np.degrees(np.arctan2(pose[1, 2], pose[0, 2]))), mask, pixels)


def rank(views, shots, area):
    def score(pair):
        values = progress([views[i] for i in pair], area=area)
        return values[-1], sum(values)
    return max(combinations(sorted(views), shots), key=score)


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
    _, rows = np.unique(np.floor(xyz[ids]/.05), axis=0, return_inverse=True)
    rows = rows.ravel()
    index = ProjectedCoverage("diagnostic-203", report["cloud_sha256"], 203, "paper-only/5cm",
                              frozenset(rows.tolist()))
    poses = np.loadtxt(args.rgbd/"traj.txt").reshape(-1, 4, 4)
    views = {f["frame"]: predict(xyz, ids, rows, index, poses[f["frame"]], k)
             for f in json.loads(members["results/frames.json"])["frames"] if f["role"] == "holdout"}
    check(len(views) == 69, "changed candidate set")
    selections = {n: {name: rank(views, n, area) for name, area in (("area", True), ("target", False))}
                  for n in (1, 2)}
    # Frozen choices above have no access to measured depth or matched IDs.
    scores = {}
    for n, methods in selections.items():
        scores[n] = {}
        for tol in (30, 55, 100):
            measured = {i: set(report["paper"][i]["tolerances"][tol]["ids"])
                        for i in report["paper_order"]}
            def hits(pair):
                return len(set().union(*(measured.get(i, set()) for i in pair)))
            values = [hits(c) for c in combinations(sorted(views), n)]
            scores[n][tol] = dict(best_observed=max(values), mean=float(np.mean(values)),
                                  matches={m: hits(pair) for m, pair in methods.items()})
    single = {i: dict(area=int(v.visible.sum()), quality=progress([v])[0]) for i, v in views.items()}
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(scope="exposures only, not travel or recognition", cells=len(index.universe),
                       source_point_ids=ids.tolist(), choices=selections, scores=scores, predicted=single),
                  out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
