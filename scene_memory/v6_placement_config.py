"""Assemble task 05's initial white-cup reference in desk coordinates.

All inputs are independent of the later placement outcome. The observation
owner supplies the accepted shelf reply and the corresponding planar
measurement, not pixels or a camera extrinsic. The calibration is a rigid
transform between right-handed planar frames, in metres and radians.
"""
from math import cos, hypot, pi, remainder, sin, tau

from .action_evidence import _id
from .desk_placement import _configured, _number, _vector


def _positive(x):
    return _number(x) and x > 0


def _error(x):
    return _number(x) and x >= 0


def _angular_error(x):
    return _error(x) and x <= pi


def _xy(x):
    return _vector(x, 2)


_METRIC = dict(frame_id=_id, unit="m", angle_unit="rad")
_TARGET = dict(_METRIC, zone_bounds_m=lambda x: _vector(x, 4),
               blue_radius_m=_positive, grasp_clearance_m=_positive,
               white_translation_tolerance_m=_error, white_yaw_tolerance_rad=_angular_error,
               orientation_required=lambda x: type(x) is bool)


def build_placement_config(anchor, white, calibration, target):
    """Return a policy only when the binding and static checks are feasible.

    anchor: raw V6 shelf observation reply with facts.original_id and white_bound.
    white: measurement of that ID in frame_ref (image ID), with frame_id naming
        the measurement coordinate system. Include run_id on both if available.
    calibration: p_desk = R(yaw_rad) p_source + translation_m. Error inputs
        are absolute bounds, not variances. calibration_id identifies a revision.
    target: desk-local policy fields excluding white_start, with explicit units
        and orientation_required. This function does not choose any thresholds.

    A ready result only means some exact follow-up measurements could pass.
    It does not certify calibration, table visibility, placement or clearance.
    """
    missing, conflicts, diagnostics = [], [], {}

    def result(policy=None):
        status = "conflict" if conflicts else "unknown" if missing else "ready"
        return dict(status=status, missing=missing, conflicts=conflicts,
                    diagnostics=diagnostics, placement_policy=policy if status == "ready" else None)

    def validated(name, row, fields):
        if not isinstance(row, dict):
            (missing if row is None else conflicts).append(name)
            return {}
        for key, check in fields.items():
            value = row.get(key)
            if value is None:
                missing.append(f"{name}.{key}")
            elif not (check(value) if callable(check) else type(value) is type(check) and value == check):
                conflicts.append(f"{name}.{key}")
        return row

    anchor = validated("anchor", anchor, dict(task_id=_id, call_id=_id, subgoal_id="shelf",
                                             scene_version=0, frame_id=_id, usable=True))
    if "after_call" not in anchor:
        missing.append("anchor.after_call")
    elif anchor["after_call"] is not None:
        conflicts.append("anchor.after_call")
    if _id(anchor.get("task_id")) and _id(anchor.get("call_id")):
        prefix = anchor["task_id"] + "."
        index = anchor["call_id"].removeprefix(prefix)
        if not (anchor["call_id"].startswith(prefix) and len(index) == 3 and index.isascii()
                and index.isdigit() and int(index) > 0):
            conflicts.append("anchor.call_id")
    facts = validated("anchor.facts", anchor.get("facts"), dict(white_bound=True, original_id=_id))
    white = validated("white", white, dict(_METRIC, task_id=_id, frame_ref=_id, id=_id,
                                           color="white", confirmed=True, calibration_id=_id,
                                           xy_m=_xy, yaw_rad=_number, xy_error_m=_error,
                                           yaw_error_rad=_angular_error))
    if "occluded" in white:
        validated("white", white, dict(occluded=False))
    calibration = validated("calibration", calibration, dict(
        _METRIC, calibration_id=_id, source_frame_id=_id, direction="source_to_desk",
        translation_m=_xy, yaw_rad=_number, translation_error_m=_error, yaw_error_rad=_angular_error))
    target = validated("target", target, _TARGET)
    target_fields = dict(_TARGET)
    if "white_start" in target:
        conflicts.append("target.white_start")
    if target.get("orientation_required") is True:
        yaw = dict(target_yaw_rad=_number, target_yaw_tolerance_rad=_angular_error)
        validated("target", target, yaw)
        target_fields.update(yaw)
    elif target.get("orientation_required") is False:
        validated("target", target, dict(axisymmetric=True))
        target_fields.update(axisymmetric=True)
        if "target_yaw_rad" in target or "target_yaw_tolerance_rad" in target:
            conflicts.append("target.orientation_required")

    def match(name, left, right):
        if _id(left) and _id(right) and left != right:
            conflicts.append(name)

    if "run_id" in anchor or "run_id" in white:
        validated("anchor", anchor, dict(run_id=_id))
        validated("white", white, dict(run_id=_id))
        match("white.run_id", anchor.get("run_id"), white.get("run_id"))
    match("white.task_id", anchor.get("task_id"), white.get("task_id"))
    match("white.frame_ref", anchor.get("frame_id"), white.get("frame_ref"))
    match("white.id", facts.get("original_id"), white.get("id"))
    match("white.calibration_id", calibration.get("calibration_id"), white.get("calibration_id"))
    match("white.frame_id", calibration.get("source_frame_id"), white.get("frame_id"))
    match("target.frame_id", calibration.get("frame_id"), target.get("frame_id"))
    if missing or conflicts:
        return result()

    x, y = white["xy_m"]
    dx, dy = calibration["translation_m"]
    angle = remainder(calibration["yaw_rad"], tau)
    if white["frame_id"] == target["frame_id"] and (angle or dx or dy):
        conflicts.append("nonidentity_same_frame")
        return result()
    c, s = cos(angle), sin(angle)
    xy = [c * x - s * y + dx, s * x + c * y + dy]
    yaw = remainder(remainder(white["yaw_rad"], tau) + angle, tau)

    # A bounded rotation displaces the observation by at most the chord
    # length. Translation and observation errors add in the worst case.
    rotation_error = hypot(x, y) * (2 * sin(calibration["yaw_error_rad"] / 2))
    xy_error = rotation_error + white["xy_error_m"] + calibration["translation_error_m"]
    yaw_error = min(pi, white["yaw_error_rad"] + calibration["yaw_error_rad"])
    radius = target["blue_radius_m"]
    x0, y0, x1, y1 = target["zone_bounds_m"]
    inside = [x0 + radius, y0 + radius, x1 - radius, y1 - radius]
    if not (_vector(xy, 2) and _number(xy_error) and _vector(inside, 4)):
        conflicts.append("nonfinite_transform_or_bounds")
        return result()

    diagnostics.update(calibration_id=calibration["calibration_id"], task_id=anchor["task_id"],
                       call_id=anchor["call_id"], frame_ref=anchor["frame_id"],
                       white_id=white["id"], rotation_error_m=rotation_error,
                       initial_xy_error_m=xy_error, initial_yaw_error_rad=yaw_error,
                       remaining_translation_m=target["white_translation_tolerance_m"] - xy_error,
                       remaining_yaw_rad=target["white_yaw_tolerance_rad"] - yaw_error)
    if "run_id" in anchor:
        diagnostics["run_id"] = anchor["run_id"]
    if x0 >= x1 or y0 >= y1 or inside[0] > inside[2] or inside[1] > inside[3]:
        conflicts.append("target.zone_bounds_m")
    else:
        diagnostics["blue_center_bounds_m"] = inside
    if diagnostics["remaining_translation_m"] < 0:
        missing.append("tighter_initial_xy_bound")
    if diagnostics["remaining_yaw_rad"] < 0:
        missing.append("tighter_initial_yaw_bound")
    if missing or conflicts:
        return result()

    policy = {key: target[key] for key in target_fields}
    policy["zone_bounds_m"] = list(target["zone_bounds_m"])
    policy["white_start"] = dict(id=white["id"], frame_ref=white["frame_ref"], frame_id=target["frame_id"],
                                 unit="m", angle_unit="rad", xy_m=xy, yaw_rad=yaw,
                                 xy_error_m=xy_error, yaw_error_rad=yaw_error)
    if not _configured(policy, anchor["frame_id"], facts["original_id"]):
        conflicts.append("incompatible_placement_policy")
    return result(policy)
