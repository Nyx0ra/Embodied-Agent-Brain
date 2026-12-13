"""Evaluate only Chen's exported sight lines. Never write predicted visibility to the Agent."""
import argparse
import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scene_memory.host_bridge import build_task_service
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.table_search import TableSearch
from scripts.audit_619_chen_views import archive, digest, inside, visible
from scripts.audit_619_full_scene import read_package
from scripts.replay_619_surface_priority import source_cases, TABLE_GOAL
from scripts.replay_619_v5 import StateReader, check, offline


async def request(inputs, goal, budget, inventory=None):
    scene, anchors, tables, parts, _ = inputs
    reader = StateReader(goal)
    with TemporaryDirectory() as folder:
        service = build_task_service(reader, Path(folder)/"memory")
        try:
            host = dict(anchors=anchors, parts=parts, scene_sha256=digest(("fixture:"+scene.digest).encode()))
            tool = TableSearch(service.agent, scene, max_visits=budget, map_version="offline-no-grid",
                               surface_priority=True, tabletop_ids=tables if inventory is None else inventory,
                               open_inventory=host, observation_requests=True)
            session, state = await reader.read(service)
            need = state["observation_request"]
            check(state["search_status"] == "unresolved" and not state["pending"]
                  and not state.get("eligible_ids") and need["review_only"]
                  and need["visits_remaining"] == budget and not need["allows_motion"]
                  and tool.progress(session)["observation_request"] == need, "not a read-only review")
            return need
        finally:
            await service.close()


def setup(root):
    package = root/"2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"
    history = root/"2026-12-12_619_v5/received/619_HUME_20261211_160935_ID271.zip"
    summary, _, inputs = source_cases(package, history)
    scene = inputs["full"]
    check(scene[2] == [374], "unexpected host inventory")
    with asyncio.Runner() as runner:
        sys.addaudithook(offline)
        requests = {
            "tabletop": runner.run(request(scene, TABLE_GOAL, summary["round_limit"])),
            "open": runner.run(request(scene, summary["task_instruction"], summary["round_limit"])),
            "control_only": runner.run(request(scene, TABLE_GOAL, summary["round_limit"], [373])),
        }
    check([r["surface_id"] for r in requests.values()] == [374, 374, 373], "wrong task surface")
    return requests, read_package(package)


def split_cells(frames, cells):
    """Partition by source time. A shared voxel stays on the selection side only."""
    ordered = sorted(set(frames))
    check(len(ordered) >= 2, "need at least two source frames")
    halves = ordered[:len(ordered)//2], ordered[len(ordered)//2:]
    for train, test in (halves, halves[::-1]):
        known = {v for f, v in zip(frames, cells, strict=True) if f in train}
        withheld = set(cells)-known
        check(known and withheld, "no disjoint cells")
        yield train, test, known, withheld


def select(prefix, offers, start, policy):
    """One direction per existing position. No lookahead or access to scoring cells."""
    check(policy in ("archive", "fixed", "count", "new"), "unknown comparison")
    prev = start
    result = []
    for pair in offers:
        choices = []
        for name, (angle, cells) in pair.items():
            turn = abs((angle-prev+180) % 360-180)
            if turn > 105+1e-8 or (policy in ("archive", "fixed") and policy != name):
                continue
            updated, measures = prefix.measure(cells)
            if measures["new"] is None:
                continue
            gain = measures["new"] + (measures["repeated"] if policy == "count" else 0)
            choices.append(((gain, name == "archive"), name, angle, updated, measures))
        check(choices, "no comparable supported view")
        _, name, prev, prefix, measures = max(choices, key=lambda x: x[0])
        result.append(dict(direction=name, **measures))
    return result


def score(prefix, choice, offers):
    """Score a frozen choice on the disjoint target subset only."""
    rows = []
    for pick, pair in zip(choice, offers, strict=True):
        prefix, measures = prefix.measure(pair[pick["direction"]][1])
        rows.append(measures)
    return rows


def evaluate_route(route, start, prefix, withheld, projected):
    # Direction choices at the default calibration are frozen before scoring
    # any calibration. No previous path's seen set survives another replay.
    def subset(views, ids):
        return [{k: (angle, cells & ids) for k, (angle, cells) in pair.items()} for pair in views]

    nominal = subset(projected[1.3, 20], prefix.universe)
    choices = {p: select(prefix, nominal, start, p) for p in ("archive", "fixed", "count", "new")}
    runs = []
    for (height, pitch), views in projected.items():
        test = subset(views, withheld.universe)
        metrics = {p: score(withheld, choice, test) for p, choice in choices.items()}
        runs.append(dict(height=height, pitch=pitch, metrics=metrics))
    return dict(steps=[dict(step=r["step"], distance_m=r["distance_m"],
                            in_old_bounds=inside(r["x"], r["y"])) for r in route],
                choices=choices, runs=runs)


def evaluate(kit, members, requests):
    graph = members["results/scene_graph.json"]
    sha = digest(graph)
    sim = json.loads(kit["out/simulation.json"])
    meta = json.loads(kit["source_manifest.json"])
    source = {r["copy"]: r["derived_from_sha256"] for r in meta["inputs"]}
    cloud = kit["inputs/semantic_cloud.ply"]
    check(cloud == members["results/semantic_cloud.ply"] and source["inputs/scene_graph.json"] == sha
          and sim["K"] == json.loads(members["results/frames.json"])["intrinsics"]
          and all(q["coordinate_frame"] == sim["frame"] for q in requests.values()), "source mismatch")
    points = np.frombuffer(cloud.split(b"end_header\n", 1)[1], dtype=[
        ("xyz", "<f8", 3), ("rgb", "u1", 3), ("id", "<u2"), ("class", "<u2"),
        ("source", "u1"), ("quality", "u1")])
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as evidence:
        check(np.array_equal(points["id"], evidence["object_id"]) and
              np.array_equal(points["source"], evidence["source"]), "unmatched point order")
        frame = evidence["uv_frame"][:, 2]
    xyz = np.ascontiguousarray(points["xyz"])
    _, voxel = np.unique(np.floor(xyz/.05).astype(int), axis=0, return_inverse=True)
    voxel = voxel.ravel()
    index_id = digest(cloud)+"/5cm"
    start = float(np.degrees(json.loads(kit["inputs/trajectory.json"])["trajectory"][-1][2]))
    tasks = {}
    folds = {}
    for query in (requests["tabletop"], requests["control_only"]):
        target = query["surface_id"]
        ids = np.flatnonzero((points["id"] == target) & ((points["quality"] & 7) == 1)
                             & (xyz[:, 2] > .15) & (xyz[:, 2] < 1.85))
        check((points["source"][ids] == 2).all() and (frame[ids] < 483).all(), "unknown source")
        tasks[target] = []
        for train, test, known, other in split_cells(frame[ids].tolist(), voxel[ids].tolist()):
            def empty(values):
                return ProjectedCoverage.start(query, graph_sha256=sha, surface_id=target,
                                               index_id=index_id, universe=values)
            tasks[target].append(dict(selection_frames=train, test_frames=test, known=len(known),
                                      withheld=len(other), routes={}))
            folds[target, len(tasks[target])-1] = empty(known), empty(other)
    for name, route in sim["routes"].items():
        projected = {}
        for z in (1.2, 1.3, 1.4):
            for pitch in (10, 20, 30):
                views = []
                for pose in route:
                    pair = {}
                    for method, yaw in (("archive", pose["yaw_deg"]), ("fixed", start)):
                        hit = visible(xyz, pose, z, pitch, yaw, sim["K"])
                        keep = hit[(points["quality"][hit] & 7) == 1]
                        pair[method] = yaw, {t: set(voxel[keep[points["id"][keep] == t]].tolist())
                                             for t in tasks}
                    views.append(pair)
                projected[z, pitch] = views
        for (t, i), (train, test) in folds.items():
            views = {setting: [{m: (a, hits[t]) for m, (a, hits) in pair.items()} for pair in pairs]
                     for setting, pairs in projected.items()}
            tasks[t][i]["routes"][name] = evaluate_route(route, start, train, test, views)
    return tasks


def summary(tasks):
    out = {}
    for target, folds in tasks.items():
        groups = {}
        for fold in folds:
            for route in fold["routes"].values():
                for run in route["runs"]:
                    setting = "default" if (run["height"], run["pitch"]) == (1.3, 20) else "other"
                    for exposure, step in enumerate(route["steps"], 1):
                        key = f"{setting}_{exposure}"
                        s = groups.setdefault(key, dict(cases=0, cells=0, totals={}, repeats={}, comparisons={}))
                        # Check the risk of skipping an apparently redundant shot.
                        # No shot is actually removed. Start is not a movement step.
                        if step["step"] != 0:
                            zero = s.setdefault("predicted_zero", dict(n=0, positive=0, cells=0))
                            if route["choices"]["new"][exposure-1]["new"] == 0:
                                actual = run["metrics"]["new"][exposure-1]["new"]
                                zero["n"] += 1
                                zero["positive"] += int(actual > 0)
                                zero["cells"] += actual
                        s["cases"] += 1
                        s["cells"] += fold["withheld"]
                        totals = {}
                        for method, metrics in run["metrics"].items():
                            prefix = metrics[:exposure]
                            totals[method] = prefix[-1]["total"]
                            s["totals"][method] = s["totals"].get(method, 0)+totals[method]
                            repeats = sum(item["repeated"] for item in prefix)
                            s["repeats"][method] = s["repeats"].get(method, 0)+repeats
                        for method in ("archive", "fixed", "count"):
                            counts = s["comparisons"].setdefault(method, dict(win=0, tie=0, loss=0))
                            delta = totals["new"]-totals[method]
                            counts["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
        out[target] = groups
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests, members = setup(args.root)
    folder = args.root/"2026-12-13_619_chen_views/received"
    results = {}
    for name, sha in (("view3", "33c204de0905b8688b28989f23a9cb88f3c9298ec4c8aca712e4cde92919f238"),
                      ("view5", "c0ad754fac389e8d1e1d6371418981dfca826e9d94fd5611cc0b82476217b81b")):
        kit = archive(folder/f"D3619-{name}-offline.zip", sha)
        tasks = evaluate(kit, members, requests)
        results[name] = dict(sha256=sha, tasks=tasks, summary=summary(tasks))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(requests=requests, results=results, physical_result="unknown",
                       scope="Offline projected surface coverage only. No camera, host motion or object verdict.",
                       model_calls=0, navigation_calls=0), stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
