"""Compare frozen 619 prefix choices at matched exposure and travel budgets, CPU only."""
import argparse
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from scene_memory.adaptive_observation import Aperture, adaptive_choice
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.recognition_utility import View, WIDTHS_MM, choose, progress
from scene_memory.target_visibility import project
from scripts.audit_619_chen_views import archive, digest, inside, visible
from scripts.evaluate_619_observation_utility import setup, split_cells
from scripts.evaluate_619_target_visibility import inputs, KITS
from scripts.replay_619_v5 import check


DEFAULT = (1.3, 20)
SETTINGS = [DEFAULT] + [(z, p) for z in (1.2, 1.3, 1.4) for p in (10, 20, 30) if (z, p) != DEFAULT]
THRESHOLDS = (24, 48, 72)


def projections(xyz, ids, pose, yaw, setting, k, rays, *, aperture=False):
    height, pitch = setting
    a, b = np.radians([yaw, pitch])
    x, y, z = (xyz[ids]-[pose["x"], pose["y"], height]).T
    ahead = np.cos(a)*x + np.sin(a)*y
    p = project(np.column_stack((np.sin(a)*x - np.cos(a)*y,
                                 -np.sin(b)*ahead - np.cos(b)*z,
                                 np.cos(b)*ahead - np.sin(b)*z)), k)
    seen = p.in_frame & np.isin(ids, rays)
    if aperture:
        density = p.fx/(k["image_width"]*p.z[seen])
        u = p.uv[seen, 0]/k["image_width"]
        return seen, density, 2*np.minimum(u, 1-u)/density
    px = np.zeros((len(ids), len(WIDTHS_MM)))
    for j, mm in enumerate(WIDTHS_MM):
        valid = seen & p.sampled(mm/1000, 1e-6)
        px[valid, j] = p.fx*(mm/1000)/p.z[valid]*640/k["image_width"]
    return seen, px


def offers(sim, start, xyz, ids, voxels, index, setting, *, hidden=None, cache=None, aperture=False):
    """Withhold test cells from both the score and the selection-side ray buffer."""
    if hidden is not None:
        available = np.flatnonzero(~hidden)
        cloud = xyz[available]
        check(not hidden[ids].any(), "withheld point in selection")
    else:
        cloud = xyz
    if cache is None:
        cache = {}
    ordered = np.array(sorted(index.universe))
    rows = np.searchsorted(ordered, voxels[ids])
    check(np.array_equal(ordered[rows], voxels[ids]), "wrong voxel domain")
    out = {}
    for name, route in sim["routes"].items():
        stations = []
        for pose in route:
            pair = {}
            for method, yaw in (("archive", pose["yaw_deg"]), ("fixed", start)):
                key = pose["x"], pose["y"], yaw
                if key not in cache:
                    hit = visible(cloud, pose, *setting, yaw, sim["K"])
                    cache[key] = hit if hidden is None else available[hit]
                if aperture:
                    seen, density, span = projections(xyz, ids, pose, yaw, setting, sim["K"], cache[key],
                                                      aperture=True)
                    pair[method] = Aperture(index, yaw, rows[seen], density, span)
                    continue
                seen, px = projections(xyz, ids, pose, yaw, setting, sim["K"], cache[key])
                mask = np.zeros(len(ordered), dtype=bool)
                mask[rows[seen]] = True
                widths = np.zeros((len(ordered), len(WIDTHS_MM)))
                np.maximum.at(widths, rows, px)
                pair[method] = View(index, yaw, mask, widths)
            stations.append((pose["distance_m"], pair))
        out[name] = stations
    return out


def freeze(routes, start, shots):
    """Optimize each horizon separately. No suffix can contribute to a shorter horizon."""
    costs = {name: stations[shots-1][0] for name, stations in routes.items()}
    choices = {}
    for name in routes:
        for mode in ("archive", "fixed", "target"):
            choices[name+"/"+mode] = choose({name: routes[name]}, shots=shots, start_yaw=start,
                                            limit_m=costs[name], mode=mode)
    for mode in ("archive", "fixed", "area", "target"):
        choices["pool/"+mode] = choose(routes, shots=shots, start_yaw=start,
                                      limit_m=max(costs.values()), mode=mode)
    # Do not let the main comparison spend more than the local baseline.
    for mode in ("area", "fixed", "archive", "target", "guarded"):
        choices["cap/"+mode] = choose(routes, shots=shots, start_yaw=start,
                                     limit_m=costs["local"], mode=mode)
    check(all(choices.values()), "no valid prefix")
    return choices


def grade(routes, choice):
    views = [routes[choice.route][i][1][key] for i, key in enumerate(choice.directions)]
    quality = progress(views)
    widths = np.maximum.reduce([v.pixels for v in views])
    cumulative = np.maximum.accumulate([v.pixels[:, 1] for v in views], axis=0)
    seen = np.logical_or.reduce([v.visible for v in views])
    return dict(area=int(seen.sum()), quality=quality[-1],
                counts=[[int((column >= t).sum()) for t in THRESHOLDS] for column in widths.T],
                prefix=(cumulative >= 48).sum(axis=1).tolist(),
                primary=int((widths[:, 1] >= 48).sum()))


def evaluate(sim, start, xyz, groups, frames, voxels, query, graph, cloud):
    target = query["surface_id"]
    ids = groups[target]
    folds = []
    for train, test, known, withheld in split_cells(frames[ids].tolist(), voxels[ids].tolist()):
        def bind(universe):
            return ProjectedCoverage.start(query, graph_sha256=graph, surface_id=target,
                                           index_id=cloud+"/5cm", universe=universe)
        train_ids = ids[np.isin(frames[ids], train)]
        test_ids = ids[np.isin(voxels[ids], list(withheld))]
        check(set(voxels[train_ids]) == known and set(voxels[test_ids]) == withheld and
              set(frames[test_ids]) <= set(test) and known.isdisjoint(withheld), "leakage")
        hidden = np.zeros(len(xyz), dtype=bool)
        hidden[ids[~np.isin(frames[ids], train)]] = True
        cache = {}
        selected = offers(sim, start, xyz, train_ids, voxels, bind(known), DEFAULT, hidden=hidden, cache=cache)
        adaptive = offers(sim, start, xyz, train_ids, voxels, bind(known), DEFAULT,
                          hidden=hidden, cache=cache, aperture=True)
        plans = {n: freeze(selected, start, n) for n in range(1, len(selected["local"])+1)}
        for shots, choices in plans.items():
            cap = adaptive["local"][shots-1][0]
            for policy in ("balanced", "detail", "context", "coverage", "balanced_fixed", "balanced_free"):
                choices["adaptive/"+policy] = adaptive_choice(
                    adaptive, shots=shots, start_yaw=start, limit_m=cap,
                    priority=policy.split("_")[0], fixed=policy.endswith("_fixed"),
                    guard=not policy.endswith("_free"))
        folds.append(dict(selection_frames=train, evaluation_frames=test, known=sorted(known),
                          withheld=sorted(withheld), plans=plans, test_ids=test_ids,
                          evaluation_index=bind(withheld), evaluations=[]))
    return folds


def replay(kit, members, requests, xyz, groups, frames, voxels, k, cloud):
    sim = json.loads(kit["out/simulation.json"])
    graph = digest(members["results/scene_graph.json"])
    source = json.loads(kit["source_manifest.json"])["inputs"]
    check(kit["inputs/semantic_cloud.ply"] == members["results/semantic_cloud.ply"] and
          any(s["copy"] == "inputs/scene_graph.json" and s["derived_from_sha256"] == graph for s in source)
          and k == sim["K"] and sim["frame"] == requests["tabletop"]["coordinate_frame"]
          and sim["assumptions"]["view_turn_limit"] == 105, "input mismatch")
    start = float(np.degrees(json.loads(kit["inputs/trajectory.json"])["trajectory"][-1][2]))
    traces = {name: [dict(step=s["step"], x=s["x"], y=s["y"], yaw=s["yaw_deg"],
                          distance_m=s["distance_m"], in_old_bounds=inside(s["x"], s["y"]))
                     for s in route] for name, route in sim["routes"].items()}
    check({len(r) for r in traces.values()} in ({3}, {6}), "unequal exposure counts")
    tasks = {q["surface_id"]: evaluate(sim, start, xyz, groups, frames, voxels, q, graph, cloud)
             for q in (requests["tabletop"], requests["control_only"])}
    for setting in SETTINGS:
        cache = {}
        for folds in tasks.values():
            for fold in folds:
                test = offers(sim, start, xyz, fold["test_ids"], voxels, fold["evaluation_index"],
                              setting, cache=cache)
                grades = {n: {key: grade(test, choice) if choice is not None else None for key, choice in plans.items()}
                          for n, plans in fold["plans"].items()}
                fold["evaluations"].append(dict(height=setting[0], pitch=setting[1], grades=grades))
    for folds in tasks.values():
        for fold in folds:
            del fold["test_ids"], fold["evaluation_index"]
            fold["plans"] = {n: {key: asdict(c) if c is not None else None for key, c in plans.items()}
                             for n, plans in fold["plans"].items()}
    return dict(routes=traces, start_yaw=start, tasks=tasks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests, members = setup(args.root)
    xyz, groups, k, report = inputs(args.rgbd, members)
    _, voxels = np.unique(np.floor(xyz/.05).astype(int), axis=0, return_inverse=True)
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as evidence:
        frames = evidence["uv_frame"][:, 2].astype(int)
    folder = args.root/"2026-12-13_619_chen_views/received"
    results = {}
    for name, sha in KITS.items():
        kit = archive(folder/f"D3619-{name}-offline.zip", sha)
        results[name] = replay(kit, members, requests, xyz, groups, frames, voxels.ravel(), k,
                               report["cloud_sha256"])
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(requests=requests, results=results, kits=KITS, widths_mm=WIDTHS_MM,
                       thresholds_px=THRESHOLDS, cloud=report["cloud_sha256"],
                       scope="projected sampling only; no detection, absence or motion"), out,
                  allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
