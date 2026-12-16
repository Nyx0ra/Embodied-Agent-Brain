"""Desk-local evidence for the stage observation after returning from the box.

Only accept registered instance anchors with independently bounded offsets
from the cup axis. Depth is optical Z in mm, in the rectified colour grid.
Desk coordinates are right-handed, camera axes right/down/forward.
A certified survey covers the whole zone and all remaining obstructions
apart from the two cups. It must cover the full relevant height interval.
This module cannot certify the upstream masks, survey or calibration.
"""
from math import dist, hypot, pi, sin

import numpy as np

from .action_evidence import _id
from .desk_placement import _configured, _margin, _number, _vector


def _nonnegative(x):
    return _number(x) and x >= 0


def _rectangle(x):
    return _vector(x, 4) and x[0] < x[2] and x[1] < x[3]


def _project(item, mask, z, calibration, rotation):
    """Bound the distance from the mean projected anchor to the cup axis.

    Use worst-case errors. More samples do not shrink a shared bias.
    """
    y, x = np.nonzero(mask)
    fx, fy, cx, cy = calibration["intrinsics"]
    rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
    camera = rays * (z[y, x, None] * .001)
    desk = camera @ rotation.T + calibration["translation_m"]
    # Ray error (including registration) bounds normalized x/y displacement.
    camera_error = (np.linalg.norm(rays, axis=1) * calibration["depth_error_m"]
                    + (camera[:, 2] + calibration["depth_error_m"]) * calibration["ray_error"])
    errors = (camera_error + calibration["translation_error_m"]
              + 2 * np.linalg.norm(camera, axis=1) * sin(calibration["rotation_error_rad"] / 2)
              + item["axis_offset_bound_m"])
    center = desk[:, :2].mean(axis=0)
    bound = float(errors.mean())
    if not np.isfinite(desk).all() or not np.isfinite(bound) or not np.isfinite(center).all():
        raise ValueError("nonfinite projection")
    # A point further from the estimated mean than both bounds combined
    # cannot belong to the same bounded axis.
    if np.any(np.linalg.norm(desk[:, :2] - center, axis=1) > errors + bound):
        raise ValueError("inconsistent axis anchors")
    return dict(id=item["id"], color=item["color"], confirmed=True, xy_m=center.tolist(),
                xy_error_m=bound, yaw_rad=item["yaw_rad"], yaw_error_rad=item["yaw_error_rad"])


def _clearance(policy, survey, white, radius, placed=None):
    """Before placement use the target. Afterwards use the measured blue axis."""
    x0, y0, x1, y1 = policy["zone_bounds_m"]
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    if placed is not None:
        x, y = placed["xy_m"]
    a, b, c, d = survey["bounds_m"]
    # Unknown space outside the surveyed domain is treated as occupied.
    distances = [min(x - a, c - x, y - b, d - y), dist((x, y), white["xy_m"]) - radius]
    for left, bottom, right, top in survey["obstacles_m"]:
        distances.append(hypot(max(left - x, x - right, 0), max(bottom - y, y - top, 0)))
    gap = min(distances) - policy["blue_radius_m"]
    center_error = survey["target_error_m"] if placed is None else placed["xy_error_m"]
    error = max(survey["distance_error_m"], white["xy_error_m"]) + center_error
    if not all(_number(v) for v in (*distances, gap, error)):
        raise ValueError("nonfinite clearance")
    return max(0., gap), error, distances[0] < min(distances[1:])


def measure_desk(request, view, calibration, policy, *, placed=False):
    """Return requested geometry before placement or on its own effect frame.

    All timestamps in seconds are exposure interval bounds on one clock.
    Masks, depth and survey are supplied by the observation owner. Camera
    extrinsics are camera-to-desk. Survey and pose errors are absolute bounds.
    Policy radii and white radius must include full exterior envelopes.
    Ready only indicates measured geometry, never an execution decision.
    """
    missing, conflicts, diagnostics = [], [], {}

    def result(facts=None):
        state = "conflict" if conflicts else "unknown" if missing else "ready"
        return dict(status=state, missing=missing, conflicts=conflicts, diagnostics=diagnostics,
                    facts=facts if state == "ready" else {})

    def check(row, **rules):
        for key, rule in rules.items():
            v = row.get(key)
            if v is None:
                missing.append(key)
            elif not (rule(v) if callable(rule) else type(v) is type(rule) and v == rule):
                conflicts.append(key)

    if not all(isinstance(o, dict) for o in (request, view, calibration, policy)):
        missing.append("desk_inputs")
        return result()
    req, initial = request.get("request"), policy.get("white_start")
    if (not isinstance(req, dict) or not _id(request.get("run_id")) or not isinstance(initial, dict)
            or not _id(initial.get("id")) or not _id(initial.get("frame_ref"))
            or not _configured(policy, initial["frame_ref"], initial["id"])):
        missing.append("bound_request_or_policy")
        return result()
    check(req, task_id=_id, call_id=_id, after_call=_id, subgoal_id="stage",
          kind="verify_effect" if placed else "observe",
          execution_authorized=False, scene_version=lambda x: type(x) is int and x > 0,
          fields=lambda x: isinstance(x, list) and "cups" in x and all(map(_id, x)))
    check(calibration, id=_id, frame_id=policy["frame_id"], camera_id=_id, verified=True,
          unit="m", angle_unit="rad", direction="camera_to_desk", rectified=True,
          intrinsics=lambda x: _vector(x, 4) and min(x[:2]) > 0,
          shape=lambda x: isinstance(x, list) and len(x) == 2 and all(type(n) is int and n > 0 for n in x),
          rotation=lambda x: isinstance(x, list) and len(x) == 3 and all(_vector(row, 3) for row in x),
          translation_m=lambda x: _vector(x, 3), translation_error_m=_nonnegative,
          rotation_error_rad=lambda x: _nonnegative(x) and x <= pi, depth_error_m=_nonnegative,
          ray_error=_nonnegative, max_skew_s=_nonnegative,
          min_samples=lambda x: type(x) is int and x > 0)
    if missing or conflicts:
        return result()
    check(view, **{k: req[k] for k in ("task_id", "call_id", "after_call", "scene_version")},
          run_id=request["run_id"], frame_ref=_id, calibration_id=calibration["id"],
          camera_id=calibration["camera_id"], clock_id=_id, settle=lambda x: isinstance(x, dict),
          registered=True, registration_ref=_id, depth_kind="optical_axis_z_mm",
          depth_ref=_id, instances=lambda x: isinstance(x, list) and len(x) == 2,
          survey=lambda x: isinstance(x, dict))
    for key in ("rgb_s", "depth_s"):
        check(view, **{key: lambda x: _vector(x, 2) and 0 <= x[0] <= x[1]})
    for key, dtype in (("depth_mm", np.uint16), ("source", np.uint8), ("excluded", np.bool_)):
        check(view, **{key: lambda v: isinstance(v, np.ndarray) and v.dtype == dtype
                       and list(v.shape) == calibration["shape"]})
    if missing or conflicts:
        return result()
    image = view["frame_ref"]
    rgb, depth = view["rgb_s"], view["depth_s"]
    action_key = "action_id" if placed else "box_call_id"
    check(view["settle"], source_ref=_id, clock_id=view["clock_id"], run_id=request["run_id"],
          task_id=req["task_id"], verified=True, upper_s=_nonnegative, **{action_key: req["after_call"]})
    if missing or conflicts:
        return result()
    if image in (initial["frame_ref"], req.get("input_frame")):
        conflicts.append("reused_frame")
    if (min(rgb[0], depth[0]) <= view["settle"]["upper_s"]
            or max(abs(rgb[0] - depth[1]), abs(depth[0] - rgb[1])) > calibration["max_skew_s"]):
        conflicts.append("exposure_order_or_skew")
    survey = view["survey"]
    check(survey, frame_ref=image, frame_id=policy["frame_id"], calibration_id=calibration["id"],
          source_ref=_id, unit="m", bounds_m=_rectangle, distance_error_m=_nonnegative,
          target_error_m=_nonnegative,
          obstacles_m=lambda x: isinstance(x, list) and all(map(_rectangle, x)))
    for key in ("complete_height_coverage", "full_zone_visible"):
        if survey.get(key) is not True:
            missing.append(key)
    if missing or conflicts:
        return result()
    x0, y0, x1, y1 = policy["zone_bounds_m"]
    a, b, c, d = survey["bounds_m"]
    if min(x0 - a, y0 - b, c - x1, d - y1) < survey["distance_error_m"]:
        missing.append("zone_coverage")
    if min((x1 - x0) / 2, (y1 - y0) / 2) < policy["blue_radius_m"] + survey["target_error_m"]:
        missing.append("bounded_target_footprint")
    z, source = view["depth_mm"], view["source"]
    if (np.any(source > 4) or not np.array_equal(source == 0, z == 0)
            or np.any((z != 0) & ((z < 350) | (z > 4500)))):
        conflicts.append("invalid_depth_source")
    retained = (source == 1) & ~view["excluded"] & (z >= 350) & (z <= 3000)
    seen, cups = np.zeros_like(retained), {}
    rotation = np.asarray(calibration["rotation"], dtype=float)
    with np.errstate(all="ignore"):
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-9, rtol=0)):
            conflicts.append("invalid_rotation")
    if missing or conflicts:
        return result()

    refs = set()
    for item in view["instances"]:
        if not isinstance(item, dict):
            conflicts.append("invalid_instance")
            continue
        check(item, id=_id, identity_ref=_id, mask_ref=_id, frame_ref=image, color=lambda c: c in ("white", "blue"),
              anchor_ref=_id, anchor_kind="instance_axis", axis_offset_bound_m=_nonnegative,
              yaw_rad=_number, yaw_frame_id=policy["frame_id"], angle_unit="rad", unit="m",
              yaw_error_rad=lambda x: _nonnegative(x) and x <= pi,
              anchor_mask=lambda m: isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == z.shape)
        if item.get("color") == "white":
            check(item, exterior_radius_m=lambda r: _number(r) and r > 0)
        if item.get("identity_confirmed") is not True or item.get("occluded") is not False:
            missing.append("independent_visible_identity")
        if missing or conflicts:
            continue
        color, mask = item["color"], item["anchor_mask"]
        if (color in cups or item["mask_ref"] in refs or (color == "white") != (item["id"] == initial["id"])
                or np.any(seen & mask)):
            conflicts.append("ambiguous_instance_binding")
            continue
        refs.add(item["mask_ref"])
        seen |= mask
        valid = mask & retained
        diagnostics[color + "_samples"] = int(valid.sum())
        if valid.sum() < calibration["min_samples"]:
            missing.append(color + "_retained_depth")
            continue
        try:
            with np.errstate(all="raise"):
                cups[color] = _project(item, valid, z, calibration, rotation)
        except (ArithmeticError, ValueError):
            conflicts.append("invalid_projection")
    if missing or conflicts:
        return result()
    white = cups["white"]
    radius = next(i["exterior_radius_m"] for i in view["instances"] if i["color"] == "white")
    try:
        gap, error, boundary_limited = _clearance(policy, survey, white, radius, cups["blue"] if placed else None)
    except (ValueError, ArithmeticError):
        conflicts.append("invalid_clearance")
        return result()
    verdict = _margin(gap - policy["grasp_clearance_m"], error)
    diagnostics.update(clearance_m=gap, clearance_error_m=error)
    if placed:
        # An obstruction at the measured position can disprove a placement.
        # Unknown space just outside the survey cannot prove a collision.
        if verdict is not True and boundary_limited:
            missing.append("placement_clearance")
        else:
            cups["blue"].update(clearance_m=gap, clearance_error_m=error)
    elif verdict is not True:
        (missing if verdict is None or boundary_limited else conflicts).append("target_clearance")
    facts = dict(frame_id=policy["frame_id"], unit="m", angle_unit="rad", fresh_after_settle=True,
                 full_zone_visible=True, blue_bound=True, white_bound=True, current_id=white["id"],
                 cups=[cups["blue"], white], clearance_m=gap, clearance_error_m=error)
    return result({k: v for k, v in facts.items() if k in req["fields"]})
