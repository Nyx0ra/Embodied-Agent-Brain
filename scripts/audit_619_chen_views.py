"""Read-only cross-check of Chen's exported 619 views. No planning or kit execution."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def require(condition, where):
    if not condition:
        raise ValueError(where)


def digest(data):
    return sha256(data).hexdigest()


def archive(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, path.name)
    with ZipFile(BytesIO(data)) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        files = {n.partition("/")[2]: z.read(n) for n in names}
    manifest = files.pop("SHA256SUMS.txt").decode().splitlines()
    require(len(names) == len(files)+1 == len(manifest)+1, "duplicate members")
    require(sorted(manifest) == sorted(f"{digest(b)}  {n}" for n, b in files.items()), "manifest")
    return files


def records(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def sources(root, ref, three, five):
    audit = json.loads(ref["results_391/version_audit.json"])
    original = root/"2026-12-12_619_v5/received/619_HUME_20261211_160935_ID271.zip"
    combined = root/"2026-12-13_619_full_scene/received"/audit["source_archive"]
    require(digest(original.read_bytes()) == "dcb62baaa42d750bd9dcb98d0d5722778602c95ba7934ee641b8912a1de6101b"
            and digest(combined.read_bytes()) == audit["source_archive_sha256"], "prior packages")
    with ZipFile(original) as old, ZipFile(combined) as new:
        def previous(suffix):
            name, = [n for n in old.namelist() if n.endswith(suffix)]
            return old.read(name)
        for key in ("scene_graph.json", "scene_graph_edges.json"):
            require(new.read("original/"+key) == previous("/scene/"+key), key)
        old_map = previous("/03_navigation/map.npz")
        overlay = previous("/scene/overlay.json")
        require(overlay == ref["original_373/overlay.json"] and
                old_map == ref["navigation_archive/map.npz"], "old snapshot")
        for key, value in audit["results_sha256"].items():
            require(digest(new.read("results/"+key)) == value, key)
        metadata = previous("/scene/scene_metadata.json")
        trimmed = json.loads(ref["original_373/scene_metadata.json"])
        require(all(json.loads(metadata)[k] == v for k, v in trimmed.items()), "metadata")
        source = {"map.npz": old_map, "scene_metadata.json": metadata,
                  "trajectory.json": previous("/03_navigation/task_002/trajectory.json")}
        for key in ("scene_graph.json", "semantic_cloud.ply", "frames.json"):
            source[key] = new.read("results/"+key)
        for kit in (three, five):
            items = json.loads(kit["source_manifest.json"])["inputs"]
            require({i["copy"] for i in items} == {"inputs/"+k for k in source}, "input list")
            for item in items:
                name = item["copy"]
                require(kit[name] == three[name] and digest(kit[name]) == item["sha256"] and
                        digest(source[Path(name).name]) == item["derived_from_sha256"], name)
    graph = json.loads(source["scene_graph.json"])
    compact = json.loads(three["inputs/scene_graph.json"])
    require(len(graph) == len(compact) == 391 and
            all(all(g[k] == v for k, v in c.items()) for g, c in zip(graph, compact)), "node fields")
    overlay = json.loads(overlay)
    old_ids = {n["object_id"] for n in overlay["object_region_index"]}
    added = {g["id"] for g in graph} - old_ids
    require(old_ids == set(range(373)) and added == set(audit["new_ids_without_historical_assignment"])
            == {int(r["object_id"]) for r in records(ref["results_391/new_ids.csv"])}, "old assignments")
    grid = json.loads(ref["navigation_archive/manifest_excerpt.json"])
    with np.load(BytesIO(old_map), allow_pickle=False) as m:
        require(float(m["res"]) == grid["resolution_m"] == .05 and
                np.allclose(m["origin"]-m["scene_origin"], grid["map_origin_scene_xy"]), "grid")
        shape = list(m["occ"].shape)
    nav = json.loads(three["inputs/trajectory.json"])
    raw = json.loads(source["trajectory.json"])
    require(nav["map_sha256"] == digest(old_map) == grid["map_sha256"] and
            all(nav[k] == raw[k][-1:] for k in ("trajectory", "receipt_timestamps")), "last feedback")
    require(json.loads(three["inputs/frames.json"])["intrinsics"] ==
            json.loads(source["frames.json"])["intrinsics"], "K")
    require(grid["semantic_alignment_verified"] is False and
            audit["verified_grid_to_repaired_graph_transform_available"] is False and
            audit["previous_overlay_applies_to_391"] is False, "unexpected binding status")
    return dict(historical_ids=len(old_ids), regions=overlay["regions"], new_ids=sorted(added),
                grid=grid, grid_shape=shape, verified_binding=False, physical_result="unknown")


def visible(xyz, pose, height, pitch, yaw, k):
    # Replay only the supplied sight lines. All heights may occlude scored points.
    delta = xyz - [pose["x"], pose["y"], height]
    dist = np.linalg.norm(delta, axis=1)
    ids = np.flatnonzero((dist > .0001) & (dist <= 4))
    x, y, z = delta[ids].T
    d = dist[ids]
    az = np.floor(np.degrees(np.arctan2(y, x))+180).astype(int) % 360
    el = np.clip(np.floor(np.degrees(np.arcsin(z/d))+90).astype(int), 0, 179)
    ray = az + 360*el
    depth = np.full(360*180, np.inf)
    np.minimum.at(depth, ray, d)
    a, b = np.radians([yaw, pitch])
    ahead = np.cos(a)*x + np.sin(a)*y
    forward = np.cos(b)*ahead - np.sin(b)*z
    horizontal = k["fx"]*(np.sin(a)*x - np.cos(a)*y) + k["cx"]*forward
    vertical = k["fy"]*(-np.sin(b)*ahead - np.cos(b)*z) + k["cy"]*forward
    return ids[(d >= .4) & (d <= depth[ray]+.055) & (forward > 1e-6) &
               (horizontal >= 0) & (horizontal < k["image_width"]*forward) &
               (vertical >= 0) & (vertical < k["image_height"]*forward) &
               (xyz[ids, 2] > .15) & (xyz[ids, 2] < 1.85)]


def inside(x, y):
    # Historical cable_area_619.contains bounds, inset by 0.35 m for station centres.
    return -9.80 <= x <= -4.31 and -2.41 <= y <= 3.39


def review(kit, steps):
    sim = json.loads(kit["out/simulation.json"])
    k = json.loads(kit["inputs/frames.json"])["intrinsics"]
    start, = json.loads(kit["inputs/trajectory.json"])["trajectory"]
    require(k == sim["K"], "camera")
    graph = {r["id"]: r for r in json.loads(kit["inputs/scene_graph.json"])}
    payload = kit["inputs/semantic_cloud.ply"].split(b"end_header\n", 1)[1]
    points = np.frombuffer(payload, dtype=[("xyz", "<f8", 3), ("rgb", "u1", 3),
                                          ("obj", "<u2"), ("other", "u1", 3), ("quality", "u1")])
    xyz = np.ascontiguousarray(points["xyz"])
    cells, index = np.unique(np.floor(xyz/.05).astype(int), axis=0, return_inverse=True)
    index = index.ravel()
    valid = (xyz[:, 2] > .15) & (xyz[:, 2] < 1.85)
    eligible = set(index[valid])
    table = graph[373]
    offset = (cells+.5)*.05 - table["bbox_center"]
    desk = set(np.flatnonzero((abs(offset[:, :2]) <= np.array(table["bbox_extent"][:2])/2+.06).all(1)
                               & (offset[:, 2] >= -.08) & (offset[:, 2] <= .4))) & eligible
    require((len(points), len(eligible), len(desk)) == (307977, 32151, 933), "units")
    targets = (373, 374)
    output = dict(eligible=len(eligible), desk=len(desk), routes={}, sensitivity=[],
                  labelled={t: len(set(index[valid & (points["obj"] == t)])) for t in targets})
    stations = records(kit["out/stations.csv"])
    scenarios = records(kit["out/camera_sensitivity.csv"])
    require(len(scenarios) == 27 and len(stations) == (9 if steps == 3 else 18), "rows")
    for s in scenarios:
        name = s["route"]
        height, pitch = float(s["camera_z_m"]), int(s["down_deg"])
        main = (height, pitch) == (1.3, 20)
        rows = sim["routes"][name]
        require([r["step"] for r in rows] == list(range(1 if steps == 3 else 0, steps+1)), "steps")
        seen, fixed = set(), set()
        labelled = {t: set() for t in targets}
        baseline = {t: set() for t in targets}
        supported = {t: set() for t in targets}
        fixed_supported = {t: set() for t in targets}
        visits = []
        for pose in rows:
            ids = visible(xyz, pose, height, pitch, pose["yaw_deg"], k)
            same = visible(xyz, pose, height, pitch, np.degrees(start[2]), k)
            now = set(index[ids])
            gain = now - seen
            seen.update(now)
            fixed.update(index[same])
            objects = {}
            for t in targets:
                hits = ids[points["obj"][ids] == t]
                voxels = set(index[hits])
                objects[t] = dict(visible=len(voxels), new=len(voxels-labelled[t]))
                labelled[t].update(voxels)
                control = same[points["obj"][same] == t]
                baseline[t].update(index[control])
                for selected, destination in ((hits, supported), (control, fixed_supported)):
                    # Full-scene README: retain support without conflict for this comparison.
                    destination[t].update(index[selected[(points["quality"][selected] & 7) == 1]])
            if main:
                station, = [r for r in stations if r["simulation"] == name and int(r["step"]) == pose["step"]]
                counts = dict(visible=len(now), gain=len(gain), total=len(seen), pale_gain=len(gain & desk),
                              pale_total=len(seen & desk), fixed_heading_total=len(fixed))
                require(all(pose[key] == v == int(station[key]) for key, v in counts.items()),
                        (steps, name, pose["step"], counts))
                visits.append(dict(step=pose["step"], historical_station_bounds=inside(pose["x"], pose["y"]),
                                   distance_m=pose["distance_m"], labelled=objects, **counts))
        result = dict(route=name, height=height, pitch=pitch, total=len(seen), desk_total=len(seen & desk),
                      same_path_fixed=len(fixed), labelled={t: len(v) for t, v in labelled.items()},
                      fixed_labelled={t: len(v) for t, v in baseline.items()},
                      supported={t: len(v) for t, v in supported.items()},
                      fixed_supported={t: len(v) for t, v in fixed_supported.items()})
        require(all(result[key] == int(s[key]) for key in ("total", "desk_total", "same_path_fixed")), result)
        output["sensitivity"].append(result)
        if main:
            output["routes"][name] = dict(**result, visits=visits)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON file. Defaults to audit.json inside base.")
    args = parser.parse_args()
    base = args.base
    folder = base/"received"
    ref = archive(folder/"D3619-original-reference-only.zip",
                  "77a34ad2baee737d72a42b20a46829585a74c67a7ff4313b775bf62727cc3d30")
    three = archive(folder/"D3619-view3-offline.zip",
                    "33c204de0905b8688b28989f23a9cb88f3c9298ec4c8aca712e4cde92919f238")
    five = archive(folder/"D3619-view5-offline.zip",
                   "c0ad754fac389e8d1e1d6371418981dfca826e9d94fd5611cc0b82476217b81b")
    content = (folder/"D3619_三点主动观察技术报告.html").read_bytes()
    report = digest(content)
    require(report == "4d89013c2ec77c7fc7bc55a963fc548044f5f2b9f938e87c65a6087a8c11efea", "report")
    html = content.decode()
    facts = json.loads(html.split('id="facts">')[1].split("</script>")[0])
    for name, route in json.loads(three["out/simulation.json"])["routes"].items():
        for fact, pose in zip(facts[name]["seq"], route, strict=True):
            for key, column in zip(("x", "y", "angle", "leg", "path", "visible", "extra", "total", "target"),
                                   ("x", "y", "yaw_deg", "segment_m", "distance_m", "visible", "gain",
                                    "total", "pale_total"), strict=True):
                require(fact[key] == pose[column], "embedded report")
    timing = html.split('id="runtime"')[1].split("初始化单独测量")[0]
    seconds = np.array(re.findall(r"\b[0-9]\.\d{4}\b", re.sub(r"<[^>]+>", " ", timing)), float).reshape(9, 3)
    medians = dict(zip(("local", "pale", "greedy"), np.median(seconds, axis=0).tolist()))
    result = dict(report_sha256=report, reported_seconds=medians, version=sources(base.parent, ref, three, five),
                  view3=review(three, 3), view5=review(five, 5))
    with (args.out or base/"audit.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
