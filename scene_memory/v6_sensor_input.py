"""Consume current 04/05 RGB-D with owner-supplied acquisition and identity evidence."""
from math import dist, pi

import numpy as np

from .action_evidence import _id
from .desk_placement import _number, _vector
from .v6_cup_depth import describe_region, region_masks
from .v6_desk_geometry import _project
from .v6_log import _require
from .v6_rgbd import attach_rgbd, inspect_rgbd


_SCOPE = ("task_id", "call_id", "subgoal_id", "scene_version", "after_call")
_GEOMETRY = ("translation_error_m", "rotation_error_rad", "depth_error_m", "ray_error", "max_skew_s")


def _capture_ready(packet, view, calibration, task, capture, missing):
    req = packet["request"]
    rgb_key = "frame_id" if task == "04" else "frame_ref"
    for key, value in dict(run_id=packet["run_id"], **{k: req[k] for k in _SCOPE}).items():
        if key not in view:
            missing.append(key)
        else:
            _require(type(view[key]) is type(value) and view[key] == value, "foreign sensor scope: " + key)
    refs = {rgb_key: capture["frame_ref"], "depth_ref": capture["depth_ref"]}
    if "camera_ref" in view:
        refs["camera_ref"] = capture["camera_ref"]
    for key, expected in refs.items():
        if view.get(key) is None:
            missing.append(key)
        else:
            _require(view[key] == expected, "foreign sensor bytes: " + key)
    for key in ("camera_id", "calibration_id", "clock_id", "registration_ref"):
        if not _id(view.get(key)):
            missing.append(key)
    for key in ("rgb_s", "depth_s"):
        interval = view.get(key)
        if interval is None:
            missing.append(key)
        else:
            _require(_vector(interval, 2) and 0 <= interval[0] <= interval[1], "invalid exposure interval: " + key)
    if view.get("registered") is not True:
        missing.append("color_depth_registration")
    if view.get("depth_kind") != "optical_axis_z_mm":
        missing.append("optical_axis_z_mm")
    if calibration is None or calibration.get("verified") is not True or calibration.get("rectified") is not True:
        missing.append("verified_calibration")
    if missing:
        return
    _require((_id(calibration.get("id")) and _id(calibration.get("camera_id")))
             and (view["calibration_id"], view["camera_id"]) == (calibration["id"], calibration["camera_id"])
             and _vector(calibration.get("intrinsics"), 4) and calibration["intrinsics"] == capture["intrinsics"]
             and isinstance(calibration.get("shape"), list)
             and all(type(n) is int for n in calibration["shape"])
             and calibration["shape"] == [capture["height"], capture["width"]], "foreign sensor calibration")
    skew = calibration.get("max_skew_s")
    _require(_number(skew) and skew >= 0, "invalid calibration exposure bound")
    rgb, depth = view["rgb_s"], view["depth_s"]
    _require(max(abs(rgb[0] - depth[1]), abs(depth[0] - rgb[1])) <= skew,
             "color and depth exposure intervals exceed the registration bound")
    if task == "04":
        _require(view.get("interval_s") == [min(rgb[0], depth[0]), max(rgb[1], depth[1])],
                 "cup observation interval differs from the bound exposures")


def _grid(value, shape, *, boolean):
    dtype = np.bool_ if boolean else np.uint8
    if isinstance(value, list):
        _require(len(value) == shape[0] and all(isinstance(row, list) and len(row) == shape[1] for row in value)
                 and all(type(v) is bool if boolean else type(v) is int and 0 <= v <= 4
                         for row in value for v in row), "invalid RGB-D grid values or dimensions")
        value = np.asarray(value, dtype=dtype)
    _require(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype,
             "invalid RGB-D grid values or dimensions")
    return value


def _table_rotation(view, cal):
    _require(all(_id(view.get(k)) for k in ("coordinate_frame", "table_id", "map_version"))
             and (cal.get("frame_id"), cal.get("table_id"), cal.get("map_version"))
                 == (view["coordinate_frame"], view["table_id"], view["map_version"])
             and cal.get("direction") == "camera_to_table" and cal.get("unit") == "m"
             and cal.get("angle_unit") == "rad" and _vector(cal.get("translation_m"), 3)
             and all(_number(cal.get(k)) and cal[k] >= 0 for k in _GEOMETRY)
             and cal["rotation_error_rad"] <= pi and type(cal.get("min_samples")) is int and cal["min_samples"] > 0,
             "invalid camera-to-table calibration")
    rotation = cal.get("rotation")
    _require(isinstance(rotation, list) and len(rotation) == 3 and all(_vector(row, 3) for row in rotation),
             "invalid camera-to-table rotation")
    rotation = np.asarray(rotation, dtype=float)
    with np.errstate(all="ignore"):
        _require(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0)
                 and np.isclose(np.linalg.det(rotation), 1., atol=1e-9, rtol=0), "invalid camera-to-table rotation")
    return rotation


def _cup_view(packet, view, cal, rgbd, missing):
    req = packet["request"]
    _require("depth_mm" not in view, "cup sensor view expects raw depth bytes only")
    prepared = {key: val for key, val in view.items() if key not in ("source", "excluded")}
    if req["fields"] == ["bowl_ready"]:
        return prepared, []  # The existing bowl effect verifier owns this evidence.
    cups = view.get("cups")
    if (view.get("table_verified") is not True or view.get("inventory_complete") is not True
            or not isinstance(cups, list) or not all(isinstance(cup, dict) for cup in cups)):
        missing.append("complete_cup_inventory")
        return None, []
    frame = view["frame_id"]
    if any(not _id(c.get("id")) or not _id(c.get("identity_ref")) or c.get("identity_verified") is not True
           or c.get("identity_method") not in ("physical_marker", "independent_review") for c in cups):
        missing.append("independent_cup_identity")
    if "cup_empty" in req["fields"] and cups:
        check = view.get("contents")
        if (not isinstance(check, dict) or check.get("verified") is not True
                or check.get("independent_of_executor") is not True or check.get("interior_visible") is not True
                or not _id(check.get("source_ref")) or type(check.get("empty")) is not bool):
            missing.append("independent_cup_contents")
        else:
            _require(check.get("frame_ref") == frame and check.get("id") in {c.get("id") for c in cups},
                     "foreign independent cup contents")
    if cups and any(view.get(k) is None for k in ("source", "excluded")):
        missing.append("depth_provenance")
    if any(c.get("anchor_mask") is None or c.get("bbox_xyxy") is None or not _id(c.get("anchor_ref"))
           or c.get("anchor_kind") != "instance_axis" or not _number(c.get("axis_offset_bound_m"))
           for c in cups):
        missing.append("independent_cup_axis_anchors")
    if missing:
        return None, []

    rotation = _table_rotation(view, cal)
    if not cups:
        return prepared, []
    _require(len({cup["anchor_ref"] for cup in cups}) == len(cups),
             "cup axis anchors require distinct sources")
    z = attach_rgbd(dict(view, frame_ref=frame), cal, *rgbd)["depth_mm"]
    source = _grid(view["source"], z.shape, boolean=False)
    excluded = _grid(view["excluded"], z.shape, boolean=True)
    _require(not np.any(source > 4) and np.array_equal(source == 0, z == 0), "invalid depth provenance")
    measured = (source == 1) & ~excluded & (350 <= z) & (z <= 3000)
    candidates = [dict(label="cup", proposal_index=i, bbox_xyxy=cup["bbox_xyxy"], colors={})
                  for i, cup in enumerate(cups)]
    raster = dict(width=z.shape[1], height=z.shape[0], candidates=candidates)
    diagnostics, bound, used = [], [], np.zeros(z.shape, bool)
    for cup, region in zip(cups, candidates):
        _require(cup.get("frame_ref") == frame and cup["axis_offset_bound_m"] >= 0, "foreign cup axis anchor")
        inside, outside = region_masks(raster, region)
        mask = _grid(cup["anchor_mask"], z.shape, boolean=True)
        _require(not np.any(mask & (used | ~inside)), "cup axis anchors overlap or leave their exclusive region")
        used |= mask
        keep = measured & mask
        diagnostics.append(dict(anchor_pixels=int(keep.sum()),
                                **describe_region(z, measured, inside, outside, region)))
        if keep.sum() < cal["min_samples"]:
            missing.append("retained_cup_depth")
            continue
        try:
            with np.errstate(all="raise"):
                point = _project(dict(cup, yaw_rad=None, yaw_error_rad=None), keep, z, cal, rotation)
        except ArithmeticError as exc:
            raise ValueError("invalid cup projection") from exc
        if "xy_m" in cup or "xy_error_m" in cup:
            xy, error = cup.get("xy_m"), cup.get("xy_error_m")
            _require(_vector(xy, 2) and _number(error) and error >= 0
                     and dist(point["xy_m"], xy) <= point["xy_error_m"] + error,
                     "projected cup axis disagrees with supplied footprint")
        row = {key: val for key, val in cup.items() if key != "anchor_mask"}
        bound.append(dict(row, xy_m=point["xy_m"], xy_error_m=point["xy_error_m"]))
    return dict(prepared, cups=bound), diagnostics


def desk_obstruction(req, view):
    independent = view.get("independent") or {}
    _require(isinstance(independent, dict), "invalid independent desk observations")
    return independent.get("cable_in_zone") is True or req["kind"] == "observe" and (
        independent.get("center") in ("occupied", "cable") or independent.get("white_unchanged") is False)


def prepare_sensor_view(task, packet, view, calibration, rgbd):
    """Return a module view only when original RGB-D and owner evidence can be joined.

    Capture diagnostics are useful on their own for historical data. Passing
    packet=None is an audit with no current call. Module consumers still own
    acceptance, independent process evidence and the action/effect decisions.
    """
    _require(task in ("04", "05") and isinstance(rgbd, (list, tuple)) and len(rgbd) == 3,
             "expected task 04 or 05 and three original RGB-D files")
    capture = inspect_rgbd(*rgbd)
    missing, diagnostics, prepared = [], [], None
    if packet is None:
        missing.append("current_v6_request")
    else:
        _require(isinstance(packet, dict) and isinstance(packet.get("request"), dict), "invalid current RGB-D packet")
        req = packet.get("request", {})
        goals = ("retrieve", "demo") if task == "04" else ("stage",)
        _require(_id(packet.get("run_id")) and req.get("kind") in ("observe", "verify_effect")
                 and req.get("subgoal_id") in goals and req.get("execution_authorized") is False
                 and all(key in req for key in _SCOPE), "invalid current RGB-D request")
    if view is None:
        missing.extend(["same_capture_observation", "color_depth_registration", "exposure_intervals",
                        "independent_cup_identity"])
        if task == "04":
            missing.append("independent_cup_contents")
    if calibration is None:
        missing.append("verified_calibration")
    if packet is not None and view is not None:
        _require(isinstance(view, dict) and (calibration is None or isinstance(calibration, dict)),
                 "expected owner sensor view and calibration objects")
        _capture_ready(packet, view, calibration, task, capture, missing)
        if not missing:
            if task == "04":
                prepared, diagnostics = _cup_view(packet, view, calibration, rgbd, missing)
            else:
                _require("depth_mm" not in view, "desk sensor view expects raw depth bytes only")
                instances = view.get("instances")
                obstruction = desk_obstruction(req, view)
                if not obstruction and (not isinstance(instances, list) or len(instances) != 2
                        or any(not isinstance(i, dict) or not _id(i.get("id")) or not _id(i.get("identity_ref"))
                               or i.get("identity_confirmed") is not True for i in instances)):
                    missing.append("independent_cup_identity")
                prepared = dict(view)
    return dict(status="unknown" if missing else "ready", missing=sorted(set(missing)),
                view=None if missing else prepared, capture=capture, cup_diagnostics=diagnostics)
