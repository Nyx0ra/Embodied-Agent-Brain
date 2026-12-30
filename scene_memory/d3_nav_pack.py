"""Pair the 619 offline task grid with the exact TopAgent semantic export."""
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from core.structured_output import strict_json
from .d3_scene import D3Scene, _members, _require, load_d3_scene
from .household_grounding import _bbox


OFFLINE_MAP_ID = "D3-619_20261222_epoch_0002_task_20261227_offline"
OFFLINE_SOURCE = "D3-619_Nav_Map_Pack_20261222_v1"
SOURCE_PCD_SHA256 = "389b8e66e72355523432d02fbf150a7962f29ede20d3163b0dcaa669a151c3ff"
OFFLINE_ARCHIVE_SHA256 = "5ff97e71c62d1c0bf8d321f5915196ceb42fabe184bdf6bdd9db749180052ff4"
_SEMANTIC_FILES = ("scene_graph.json", "scene_graph_edges.json", "id_mapping.json", "metadata.json")


@dataclass(frozen=True, slots=True)
class D3NavPack:
    scene: D3Scene
    grid: dict
    coordinates: dict
    transforms: dict
    report: dict


def _semantic_pair(scene_path, coordinates):
    scene = load_d3_scene(scene_path)
    raw = Path(scene_path).read_bytes()
    _require(sha256(raw).hexdigest() == scene.map_id, "scene changed during read")
    files = _members(raw)
    hashes = {name: sha256(files[name]).hexdigest() for name in _SEMANTIC_FILES}
    _require(hashes == coordinates["semantic_files_sha256"], "different semantic export")
    _require(scene.coordinate_frame == "D3-619/2026-12-22/epoch_0002/map"
             and coordinates["id"] == OFFLINE_MAP_ID and coordinates["source"] == OFFLINE_SOURCE
             and coordinates["source_map_pcd_sha256"] == SOURCE_PCD_SHA256
             and coordinates["frame_id"] == "map" and coordinates["deployed"] is False
             and np.array_equal(coordinates["T_map_from_topagent"], np.eye(4)),
             "unrecognised semantic-to-grid registration")
    return scene


def _in_room(x, y, polygon):
    """Ray crossing at grid or object centres. This grid excludes the boundary."""
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    on_edge = np.zeros_like(inside)
    for (a, b), (c, d) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x - a) * (d - b) - (y - b) * (c - a)
        on_edge |= (np.abs(cross) <= 1e-10) & ((x-a)*(x-c) <= 1e-10) & ((y-b)*(y-d) <= 1e-10)
        inside ^= ((y > b) != (y > d)) & ((cross < 0) == (d > b))
    return inside & ~on_edge


def _crosses_room(box, polygon):
    """Clip every wall segment to the open XY box, including concave intrusions."""
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        first, last = 0., 1.
        for a, b, (lo, hi) in zip(start, end, box):
            if a == b:
                if not lo < a < hi:
                    break
                continue
            enter, leave = sorted(((lo-a)/(b-a), (hi-a)/(b-a)))
            first, last = max(first, enter), min(last, leave)
            if first >= last:
                break
        else:
            return True
    return False


def _wall_distance(xy, polygon):
    start = np.asarray(polygon)
    delta = np.roll(start, -1, axis=0) - start
    t = np.clip(np.sum((xy-start)*delta, axis=1) / np.sum(delta**2, axis=1), 0., 1.)
    return float(np.linalg.norm(xy-start-t[:, None]*delta, axis=1).min())


def _inside(x, y, zone):
    a, b = zone["center_xy_m"]
    return (x-a)**2 + (y-b)**2 <= zone["radius_m"]**2


def _check_grid(grid, coordinates, yaml, pgm):
    """Audit the supplied trinary export and the three *uninflated* masks."""
    occ, raw, clean = grid["occ"], grid["raw"], grid["clean"]
    origin, res = grid["origin"], grid["res"]
    _require(occ.shape == (292, 464) and np.array_equal(origin, coordinates["origin_xy_m"])
             and origin.tolist() == [-20., -8.3] and res.shape == ()
             and res == coordinates["resolution_m"] == .05, "wrong grid geometry")
    # The reviewed bundle has one fixed YAML dialect. Never follow a path from the file.
    _require(yaml.decode("ascii").splitlines() == [
        "image: map.pgm", "mode: trinary", "resolution: 0.05", "origin: [-20.0, -8.3, 0.0]",
        "negate: 0", "occupied_thresh: 0.65", "free_thresh: 0.25"], "unrecognised map.yaml")
    for name, layer in grid.items():
        if name not in ("origin", "res"):
            dtype = np.uint8 if name in ("raw", "clean") else np.bool_
            _require(layer.shape == occ.shape and layer.dtype == dtype, f"wrong grid layer {name}")
    y, x = np.ogrid[:occ.shape[0], :occ.shape[1]]
    x, y = origin[0] + (x + .5)*res, origin[1] + (y + .5)*res
    clearing = coordinates["conditional_clearing"]
    k1 = _inside(x, y, clearing["K1"])
    sx, sy = clearing["single_cell_xy_m"]
    single = (np.abs(x-sx) < 1e-10) & (np.abs(y-sy) < 1e-10)
    keep = np.logical_or.reduce([_inside(x, y, z) for z in coordinates["task_keepouts"]])
    outside = ~_in_room(x, y, coordinates["room_polygon_xy_m"])
    black, gray = grid["removed_black"], grid["filled_gray"]
    _require(np.isin(raw, [0, 205, 254]).all() and (raw[black] == 0).all()
             and (raw[gray] == 205).all() and single.sum() == 1 and (raw[single] == 0).all()
             and np.array_equal(np.where(k1 | single | black | gray, 254, raw), clean),
             "raw/clean grid mismatch")
    fixed = outside | keep | (clean == 205)
    blocked = fixed | (clean == 0)
    expected = dict(outside=outside, keepout=keep, original_keepout=keep | k1,
                    cleared_zone=k1, cleared_singleton=single, unknown=clean == 205, fixed=fixed,
                    occ=blocked, occ_without_overrides=blocked | k1 | single,
                    occ_without_singleton=blocked | single)
    for key, value in expected.items():
        _require(np.array_equal(grid[key], value), f"mismatched {key} mask")
    pixels = np.where(outside | keep, 0, clean).astype(np.uint8)
    _require(pgm == b"P5\n464 292\n255\n" + pixels[::-1].tobytes(), "PGM/NPZ mismatch")
    return dict(shape_yx=list(occ.shape), origin_xy_m=origin.tolist(), resolution_m=float(res),
                inflated=False, free_cells=int((~occ).sum()), unknown_pgm_cells=int((pixels == 205).sum()),
                free_without_overrides=int((~grid["occ_without_overrides"]).sum()),
                free_without_singleton=int((~grid["occ_without_singleton"]).sum()),
                k1_cells=int(k1.sum()), k1_raw_occupied=int((raw[k1] == 0).sum()),
                k1_raw_unknown=int((raw[k1] == 205).sum()), singleton_xy_m=[sx, sy])


def _check_objects(nodes, grid, coordinates, table):
    rows = list(csv.DictReader(StringIO(table.decode("utf-8-sig"))))
    _require(len(rows) == len(nodes), "wrong number of mapped objects")
    zones = coordinates["task_keepouts"]
    parking = coordinates["conditional_clearing"]["K1"]
    polygon = coordinates["room_polygon_xy_m"]
    origin = grid["origin"]
    high = origin + grid["res"] * np.array(grid["occ"].shape[::-1])
    report = dict(count=len(nodes), centres_outside_grid=[], boxes_outside_grid=[],
                  centres_outside_room=[], boxes_crossing_room=[], outside_room_distances_m={},
                  centres_in_keepouts={z["id"]: [] for z in zones}, centres_in_k1=[],
                  boxes_intersecting_keepouts={z["id"]: [] for z in zones}, boxes_intersecting_k1=[],
                  untransformed_centres_outside_old_grid_csv=[])
    centres = np.array([node["bbox_center"][:2] for node in nodes])
    inside = _in_room(*centres.T, polygon)
    for node, row, xy, in_room in zip(nodes, rows, centres, inside):
        i = node["id"]
        box = np.array(_bbox(node)[:2])
        columns = ("center_x_m", "center_y_m", "bbox_xmin_m", "bbox_xmax_m", "bbox_ymin_m", "bbox_ymax_m")
        _require(row["id"] == str(i) and row["object_tag"] == node["object_tag"]
                 and np.allclose([float(row[k]) for k in columns], [*xy, *box.ravel()], rtol=0, atol=1e-10),
                 f"wrong CSV object geometry or identity at {i}")
        in_grid = np.all((origin <= xy) & (xy < high))
        full = np.all((origin <= box[:, 0]) & (box[:, 1] < high))
        crosses = _crosses_room(box, polygon)
        keep = next((z["id"] for z in zones if _inside(*xy, z)), "")
        k1 = _inside(*xy, parking)
        expected = dict(center_in_grid=in_grid, full_box_in_grid=full, center_in_room_polygon=in_room,
                        box_crosses_room_boundary=crosses, center_in_task_keepout=keep, center_in_k1=k1)
        old = row["center_outside_old_grid_if_untransformed"]
        _require(old in ("True", "False") and all(row[k] == str(value) for k, value in expected.items()),
                 f"wrong CSV coverage at {i}")
        if not in_room:
            report["outside_room_distances_m"][str(i)] = _wall_distance(xy, polygon)
        if keep:
            report["centres_in_keepouts"][keep].append(i)
        # A centre may be clear while the mapped support extends into the clearing.
        for zone in [parking, *zones]:
            nearest = np.clip(zone["center_xy_m"], box[:, 0], box[:, 1])
            if _inside(*nearest, zone):
                ids = (report["boxes_intersecting_k1"] if zone is parking
                       else report["boxes_intersecting_keepouts"][zone["id"]])
                ids.append(i)
        for key, flag in (("centres_outside_grid", not in_grid), ("boxes_outside_grid", not full),
                          ("centres_outside_room", not in_room), ("boxes_crossing_room", crosses),
                          ("centres_in_k1", k1), ("untransformed_centres_outside_old_grid_csv", old == "True")):
            if flag:
                report[key].append(i)
    return report


def load_nav_pack(path, scene_path):
    """Read only the reviewed offline delivery. No new registration for the deployed map."""
    raw = Path(path).read_bytes()
    _require(sha256(raw).hexdigest() == OFFLINE_ARCHIVE_SHA256, "unrecognised navigation archive")
    with ZipFile(BytesIO(raw)) as archive:
        def member(name):
            return archive.read("D3-619_1222_导航对接/" + name)

        coordinates = strict_json(member("coordinates.json"))
        scene = _semantic_pair(scene_path, coordinates)
        transforms = strict_json(member("old_to_new_transforms.json"))
        data = member("map/grid.npz")
        with np.load(BytesIO(data), allow_pickle=False) as layers:
            grid = dict(layers)
        for layer in grid.values():
            layer.setflags(write=False)
        summary = _check_grid(grid, coordinates, member("map/map.yaml"), member("map/map.pgm"))
        objects = _check_objects(scene.nodes, grid, coordinates, member("objects_90.csv"))
    report = dict(map_version=coordinates["id"], frame_id=coordinates["frame_id"],
                  archive_sha256=OFFLINE_ARCHIVE_SHA256, grid_sha256=sha256(data).hexdigest(),
                  scene_sha256=scene.map_id, semantic_files_sha256=coordinates["semantic_files_sha256"],
                  source_map_pcd_sha256=SOURCE_PCD_SHA256, pcd_verified=False, deployed=False,
                  grid=summary, objects=objects, execution_authorized=False)
    return D3NavPack(scene, grid, coordinates, transforms, report)
