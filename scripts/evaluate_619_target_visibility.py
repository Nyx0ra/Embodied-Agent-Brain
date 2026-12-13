"""Read-only 619 observability audit. Geometry never writes a detection or a search outcome."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_memory.target_visibility import complement, overlap, project
from scripts.audit_619_chen_views import archive, digest, inside, visible
from scripts.evaluate_619_observation_utility import setup
from scripts.replay_619_v5 import check


KITS = {"view3": "33c204de0905b8688b28989f23a9cb88f3c9298ec4c8aca712e4cde92919f238",
        "view5": "c0ad754fac389e8d1e1d6371418981dfca826e9d94fd5611cc0b82476217b81b"}
PROBES = [(mm, px) for mm in (80, 120, 160) for px in (24, 48, 72)]


def desk(members):
    data = json.loads(members["results/desk_eval.json"])
    views = {}
    for name, photo in data["photos"].items():
        raw = members[f"second_inputs/{name}.jpg"]
        check(digest(raw) == photo["image_sha256"], "photo mismatch")
        with Image.open(BytesIO(raw)) as image:
            w, h = image.size
        detections = {d["id"]: d for d in photo["detections"]}
        views[name] = {}
        for ref in photo["references"]:
            # Preserve the archive's semantic matching, recompute only geometry.
            x, y, r, b = ref["box"]
            d = detections.get(ref["best_named"])
            iou = 0.
            if d is not None:
                check(d["rel"] == "on" and d["confidence"] >= .65, "ineligible match")
                iou = overlap(ref["box"], d["box"])
            check(abs(iou-ref["iou"]) < .00001, "desk IoU drift")
            views[name][ref["name"]] = dict(width_px=w*(r-x)/1000, height_px=h*(b-y)/1000,
                                           iou=iou, named_id=ref["best_named"])
    common = set.intersection(*(set(v) for v in views.values()))
    scores = {}
    for threshold in (.25, .50):
        hits = [{key for key, row in v.items() if row["iou"] >= threshold} for v in views.values()]
        scores[str(threshold)] = dict(by_photo=[sorted(s) for s in hits], all_classes=complement(hits),
                                      common_classes=complement([s & common for s in hits]))
    return dict(views=views, model=data["model"], common=sorted(common), scores=scores)


def centre_span(uv):
    if len(uv) < 2:
        return None
    return np.ptp(uv, axis=0).tolist()


def inputs(root, members):
    meta = json.loads(members["results/frames.json"])
    k = meta["intrinsics"]
    files = {"traj.txt": "a496cc60e7d563fae7579fb742aa255d13163c5ffe31dad6642ada503673b6ce",
             "manifest.json": "540e9588f6e98b19da21eeda7ad78918e80fe59fb3d8b15a79ae45bb53ed7e22",
             "replica_config.yaml": "980dcdd078bbb4682780e9d9bc321921dc82283c508ad262d810165fae2b20f4"}
    for name, sha in files.items():
        check(digest((root/name).read_bytes()) == sha, "unexpected D3 version")
    manifest = json.loads((root/"manifest.json").read_bytes())
    intr = np.array(manifest["camera"]["K_undistorted"])
    poses = np.loadtxt(root/"traj.txt").reshape(-1, 4, 4)
    check(np.array_equal(intr, [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
          and (k["image_width"], k["image_height"], k["png_depth_scale"]) == (1280, 960, 1000)
          and len(poses) == len(meta["frames"]) == len(manifest["frames"]) == 483
          and np.array_equal(poses[:, :3, 3], [f["center_m"] for f in meta["frames"]]),
          "camera mismatch")
    cloud = members["results/semantic_cloud.ply"]
    points = np.frombuffer(cloud.split(b"end_header\n", 1)[1], dtype=[
        ("xyz", "<f8", 3), ("rgb", "u1", 3), ("id", "<u2"), ("class", "<u2"),
        ("source", "u1"), ("quality", "u1")])
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as evidence:
        check(np.array_equal(points["id"], evidence["object_id"]) and
              np.array_equal(points["source"], evidence["source"]), "point order")
        uvf = evidence["uv_frame"].astype(int)
    groups = {}
    for target, source in ((374, 2), (373, 2), (203, 4)):
        groups[target] = np.flatnonzero((points["id"] == target) & (points["source"] == source)
                                        & ((points["quality"] & 7) == 1))
    ids = np.concatenate(list(groups.values()))
    check([len(v) for v in groups.values()] == [851, 2234, 48] and (uvf[ids] >= 0).all()
          and (uvf[ids] < [1280, 960, 483]).all(), "untraceable sample")
    hold = {f["frame"] for f in meta["frames"] if f["role"] == "holdout"}
    check(len(hold) == 69 and hold.isdisjoint(uvf[groups[203], 2]), "paper source reuse")
    paper = points["xyz"][groups[203]]
    rows, matches, evidence = [], {}, {}
    max_error = 0.
    for i, pose in enumerate(poses):
        check(i == meta["frames"][i]["frame"] == manifest["frames"][i]["index"], "frame order")
        sel = ids[uvf[ids, 2] == i]
        if not len(sel) and i not in hold:
            continue

        def load(name, ext):
            file = f"results/{name}{i:06}.{ext}"
            raw = (root/file).read_bytes()
            files[file] = digest(raw)
            with Image.open(BytesIO(raw)) as image:
                check(image.size == (1280, 960), "unexpected size")
                return np.asarray(image)

        depth = load("depth", "png") / 1000.
        mask = (load("mask", "png") != 0) | (depth > manifest["max_depth_m"])
        rgb = load("frame", "jpg")
        if len(sel):
            u, v = uvf[sel, :2].T
            check((depth[v, u] > 0).all() and not mask[v, u].any()
                  and np.array_equal(rgb[v, u], points["rgb"][sel]), "unsupported source")
            rays = np.linalg.inv(intr) @ np.vstack((u, v, np.ones(len(sel))))
            xyz = (pose[:3, :3] @ rays * depth[v, u]).T + pose[:3, 3]
            max_error = max(max_error, float(np.abs(xyz-points["xyz"][sel]).max()))
        if i not in hold:
            continue
        p = project((paper-pose[:3, 3]) @ pose[:3, :3], k)
        if not p.in_frame.any():
            continue
        evidence[i] = dict(frame=i, range_m=float(np.median(p.distance)),
                           camera=pose[:3, 3].tolist(), span_px=centre_span(p.uv[p.in_frame]),
                           in_frame=int(p.in_frame.sum()), tolerances={})
        for tol in (30, 55, 100):
            states = p.depth_states(depth, mask, tol/1000)
            same = states == "matched"
            match = groups[203][same].tolist()
            matches.setdefault(tol, []).append(match)
            evidence[i]["tolerances"][tol] = dict(counts={s: int((states == s).sum()) for s in
                ("matched", "nearer", "farther", "unknown")}, ids=match, span_px=centre_span(p.uv[same]))
        rows.append(i)
    check(max_error < 1e-8 and rows, "D3 reprojection drift")
    report = dict(files=files, max_axis_error_m=max_error, holdout_frames=len(hold),
                  paper_order=rows, paper=evidence, overlap={t: complement(v) for t, v in matches.items()},
                  cloud_sha256=digest(cloud), groups={i: a.tolist() for i, a in groups.items()})
    return np.ascontiguousarray(points["xyz"]), groups, k, report

def exported_views(kit, members, xyz, groups, k, requests):
    sim = json.loads(kit["out/simulation.json"])
    manifest = json.loads(kit["source_manifest.json"])
    graph = digest(members["results/scene_graph.json"])
    check(kit["inputs/semantic_cloud.ply"] == members["results/semantic_cloud.ply"]
          and any(r["copy"] == "inputs/scene_graph.json" and r["derived_from_sha256"] == graph
                  for r in manifest["inputs"]) and k == sim["K"]
          and all(q["coordinate_frame"] == sim["frame"] for q in requests.values()), "kit mismatch")
    start = float(np.degrees(json.loads(kit["inputs/trajectory.json"])["trajectory"][-1][2]))
    results = {}
    for name, route in sim["routes"].items():
        results[name] = {}
        for method in ("archive", "fixed"):
            steps = []
            sets = {t: {} for t in groups}
            for pose in route:
                yaw = pose["yaw_deg"] if method == "archive" else start
                hit = visible(xyz, pose, 1.3, 20, yaw, k)
                step = dict(step=pose["step"], yaw=yaw, in_old_bounds=inside(pose["x"], pose["y"]),
                            targets={})
                a, b = np.radians([yaw, 20])
                for t, ids in groups.items():
                    x, y, z = (xyz[ids]-[pose["x"], pose["y"], 1.3]).T
                    ahead = np.cos(a)*x + np.sin(a)*y
                    p = project(np.column_stack((np.sin(a)*x - np.cos(a)*y,
                                -np.sin(b)*ahead - np.cos(b)*z, np.cos(b)*ahead - np.sin(b)*z)), k)
                    framed = p.in_frame & (p.distance >= .4) & (p.distance <= 4)
                    seen = framed & np.isin(ids, hit)
                    step["targets"][t] = dict(range_m=float(np.median(p.distance)),
                        framed=int(framed.sum()), ray_blocked=int((framed & ~seen).sum()),
                        visible=int(seen.sum()), span_px=centre_span(p.uv[seen]), ids=ids[seen].tolist())
                    sets[t].setdefault("visible", []).append(ids[seen].tolist())
                    if t == 203:
                        continue
                    # Conditional transverse sampling only. No object placed in the map.
                    for mm, pixels in PROBES:
                        sampled = p.sampled(mm/1000, pixels*k["image_width"]/640)
                        sets[t].setdefault(f"{mm}mm_{pixels}px", []).append(ids[seen & sampled].tolist())
                steps.append(step)
            results[name][method] = dict(steps=steps, targets={
                t: {key: complement(v) for key, v in by_size.items()} for t, by_size in sets.items()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests, members = setup(args.root)
    photos = desk(members)
    xyz, groups, k, report = inputs(args.rgbd, members)
    folder = args.root/"2026-12-13_619_chen_views/received"
    results = {}
    for name, sha in KITS.items():
        kit = archive(folder/f"D3619-{name}-offline.zip", sha)
        results[name] = exported_views(kit, members, xyz, groups, k, requests)
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(requests=requests, desk=photos, d3=report, routes=results, kits=KITS,
                       scope="offline only, sampling at 640 width, no identity or physical outcome"),
                  out, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
