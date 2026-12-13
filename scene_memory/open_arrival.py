"""Read-only V4 navigation review. Arrival alone grants no motion or object claim."""
from hashlib import sha256
import json
from math import hypot, isclose, pi

from .handoff_review import pose_errors
from .nav_handoff_adapter import _measured_pose, _named, _number, _object, _ros_ns, _wire


def _observation_bound(verdict, observation, node, command):
    refs = verdict.get("evidence")
    if not isinstance(refs, list) or len(refs) != 1:
        return False
    ref = _object(refs[0])
    meta = _object(ref.get("metadata"))
    # V4 writes pretty JSON in insertion order with one native trailing newline.
    text = json.dumps(observation, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return (ref.get("uri") == f"nodes/{node}/observation.json"
            and ref.get("media_type") == "application/json" and meta.get("command_id") == command
            and any(meta.get("sha256") == sha256(text.replace("\n", end).encode()).hexdigest()
                    for end in ("\n", "\r\n")))


def _navigation_errors(goal, approved, result, observation, scope, start, observed, issues):
    # nebula.navigation.tcp.v1 uses planar metres and radians.
    target = [goal.get(k) for k in ("g_x", "g_y", "g_yaw")]
    pos, yaw = goal.get("pos_tol"), goal.get("yaw_tol")
    if (not all(map(_number, target)) or abs(target[2]) > pi
            or not all(_number(goal.get(k)) and goal[k] == 0 for k in ("g_z", "g_roll", "g_pitch"))
            or not isinstance(approved, list) or not all(map(_number, approved)) or approved != target):
        issues.append("approved_goal_mismatch")
        return {}
    if not (_number(pos) and pos > 0 and _number(yaw) and 0 < yaw <= pi):
        issues.append("invalid_tolerance")
        return {}
    stamped = _object(result.get("final_pose"))
    measured = _measured_pose(stamped, scope["map_version"])
    raw = _object(stamped.get("pose"))
    q, point = _object(raw.get("orientation")), _object(raw.get("position"))
    if (not measured or not _number(point.get("z")) or point["z"] != 0 or q["x"] != 0 or q["y"] != 0
            or not isclose(hypot(q["z"], q["w"]), 1., abs_tol=1e-6)):
        issues.append("measured_final_pose_invalid")
        return {}
    stamp = _ros_ns(stamped["header"]["stamp"])
    if not (_number(start) and _number(observed) and 0 < start * 1e9 <= stamp <= observed * 1e9):
        issues.append("final_pose_time_unbound")
    # A ROS frame alias (e.g. "scene") needs a same-run frame binding.
    if observation.get("pose_frame_id", scope["coordinate_frame"]) != measured["frame_id"]:
        issues.append("pose_frame_unbound")
    requested = dict(zip(("x", "y", "yaw"), target))
    distance, angular = pose_errors(requested, measured["pose"])
    if distance > pos:
        issues.append("position_out_of_tolerance")
    if angular > yaw:
        issues.append("yaw_out_of_tolerance")
    if "internal_error" in result and not (_number(result["internal_error"]) and
                                           isclose(result["internal_error"], distance, abs_tol=1e-6)):
        issues.append("controller_error_conflict")
    return dict(goal=requested, final_pose=measured["pose"], pose_frame_id=measured["frame_id"],
                position_error_m=distance, yaw_error_rad=angular,
                position_tolerance_m=pos, yaw_tolerance_rad=yaw)


def assess_arrival(scope, evidence):
    """Review one already recorded attempt. The caller pins the original receipt bytes."""
    keys = ("region", "request_id", "command_id", "v4_session", "scene_sha256",
            "coordinate_frame", "graph_hash", "map_version")
    if (not isinstance(scope, dict) or not isinstance(evidence, dict)
            or type(scope.get("anchor_id")) is not int or not all(_named(scope.get(k)) for k in keys)):
        raise ValueError("invalid arrival scope or evidence")
    json.dumps(evidence, allow_nan=False)
    task, sent, terminal, dispatch, obs, verdict = (
        _object(evidence.get(k)) for k in ("task", "sent", "terminal", "dispatch", "observation", "verdict"))
    data = _object(task.get("data"))
    wire = _object(terminal.get("transport_feedback"))
    feedback = _object(wire.get("data"))
    result = _object(feedback.get("result"))
    classification = _object(terminal.get("g1_classification"))
    command, session, request = scope["command_id"], scope["v4_session"], scope["request_id"]
    node = command.removeprefix(session + ":")
    if not _named(node) or command != f"{session}:{node}":
        raise ValueError("V4 command does not belong to session")
    common = dict(command_id=command, task_id=session, node_id=node, scene_sha256=scope["scene_sha256"])
    frame = {k: scope[k] for k in ("coordinate_frame", "graph_hash", "map_version")}
    bindings = [
        (task, dict(request_id=request, coordinate_frame=scope["coordinate_frame"])),
        (data, dict(source_action_id=command, target_element_id=scope["anchor_id"])),
        (sent, dict(common, request_id=request)), (terminal, dict(common, request_id=request)),
        (wire, dict(request_id=request, coordinate_frame=scope["coordinate_frame"])),
        (classification, dict(request_id=request)), (dispatch, dict(command_id=command)),
        (obs, dict(common, request_id=request, **frame)), (verdict, dict(subject=node, related_call_id=command)),
    ]
    issues = []
    region, near = obs.get("robot_region_id"), obs.get("near_object_ids")
    if not _named(region):
        issues.append("observed_region_missing")
    elif region != scope["region"]:
        issues.append("observed_region_mismatch")
    if not isinstance(near, list) or any(type(i) is not int for i in near):
        issues.append("observed_near_object_ids_missing")
    elif scope["anchor_id"] not in near:
        issues.append("observed_anchor_missing")
    stamped = _object(result.get("final_pose"))
    metadata = dict(common, **frame, request_id=request, position_unit="m", angle_unit="rad",
                    reference_point="radar_imu", source_action_id=command, target_element_id=scope["anchor_id"])
    for record in (data.get("goal"), feedback, result, stamped, stamped.get("header"), stamped.get("pose")):
        bindings.append((_object(record), {}))
    for record, required in bindings:
        for key, expected in {**metadata, **required}.items():
            if key in record and (type(record[key]) is not type(expected) or record[key] != expected):
                raise ValueError(f"arrival identity mismatch: {key}")
        if not required.keys() <= record.keys() and "identity_incomplete" not in issues:
            issues.append("identity_incomplete")
    if (task.get("type") != "dispatch_reserved" or wire.get("protocol") != "nebula.navigation.tcp.v1"
            or wire.get("type") != "result" or dispatch.get("submit_invoked") is not True
            or _wire(dispatch.get("feedback")) != _wire([terminal])
            or dispatch.get("status") != "succeeded" or terminal.get("status") != "succeeded"
            or feedback.get("ros_goal_status") != 4 or feedback.get("server_reported_arrival") is not True
            or result.get("success") is not True or result.get("reason") != "arrived"
            or classification.get("event") != "result" or classification.get("terminal") is not True
            or classification.get("ros_goal_status") != 4 or classification.get("success") is not True
            or classification.get("code") != "arrived" or classification.get("reason") != "arrived"):
        issues.append("controller_terminal_unconfirmed")
    synthetic = obs.get("synthetic")
    if (dispatch.get("mode") not in ("simulated", "field_g1_619")
            or synthetic is not (dispatch.get("mode") == "simulated")
            or not _named(dispatch.get("source")) or not _named(obs.get("observation_id"))
            or not _named(obs.get("source")) or obs["source"] == dispatch["source"]
            or obs.get("independent_of_executor") is not True):
        issues.append("independent_observation_unconfirmed")
    start, end = dispatch.get("action_started_at"), dispatch.get("action_finished_at")
    observed = obs.get("observed_at")
    if not (all(map(_number, (start, end, observed))) and 0 < start <= end < observed <= end + 300):
        issues.append("observation_time_invalid")
    if (dispatch.get("physical_stop_confirmed") is not True or not all(obs.get(k) is True for k in
            ("standstill", "stop_move_confirmed", "balance_stand_confirmed"))):
        issues.append("physical_stop_unconfirmed")
    if not _observation_bound(verdict, obs, node, command):
        issues.append("observation_digest_mismatch")
    if (verdict.get("conclusion") != "success" or verdict.get("failure_type") is not None
            or verdict.get("reason") != "post-action region/object observation matches"):
        issues.append("v4_verdict_unconfirmed")
    pose = _navigation_errors(_object(data.get("goal")), sent.get("approved_pose_xy_yaw"), result,
                              obs, scope, start, observed, issues)
    return dict(status="uncertain" if issues else "confirmed", issues=issues,
                reason=issues[0] if issues else "independent_arrival_confirmed", allows_motion=False,
                synthetic=synthetic if type(synthetic) is bool else None, **pose)
