"""Read-only 619 Action result and later odometry, with no ROS dependency.

The second receipt is an Agent-side projection pending a field example. It
does not alter NavigateTo or infer a transform, a clock or a stop threshold.
The host retains the originals at the two distinct source references.
"""
from math import isclose, pi

from .action_evidence import _id
from .desk_placement import _number
from .g1_protocol import _pose
from .handoff_review import pose_errors
from .topagent_effect import _external
from .v6_log import _matches, _require
from .v6_navigation import _STATION, _check_station_bounds, _navigation, _ns


_BINDING = ("run_id", "task_id", "navigation_call_id", "clock_id", "frame_id",
            "map_version", "transform_version")
_STATES = ("observing", "estimated_stationary", "observed_moving", "data_insufficient")


def _stamped(stamped):
    header = stamped["header"]
    _require(_id(header.get("frame_id")), "action_pose_frame_required")
    # The G1 decoder needs a literal "map". Preserve the actual frame for the
    # binding check, as in v6_navigation. Never rename the original packet.
    _, xyz = _pose(dict(stamped, header=dict(header, frame_id="map")))
    return header["frame_id"], _ns(header["stamp"]), dict(zip(("x", "y", "yaw"), xyz))


def read_action_result(reply):
    """Decode a raw successful 619 result. No host, map or time binding implied."""
    try:
        _require(_matches(reply, type="result") and _id(reply.get("request_id"))
                 and "motion_observation" not in reply and "pose_after_settle" not in reply,
                 "original_action_result_required")
        data = reply["data"]
        result = data["result"]
        _require(_matches(data, ros_goal_status=4) and data.get("server_reported_arrival", True) is True
                 and _matches(result, success=True, reason="arrived"), "action_arrival_unconfirmed")
        error = result.get("internal_error")
        _require(_number(error) and error >= 0, "action_internal_error_required")
        frame, stamp, pose = _stamped(result["final_pose"])
        return dict(transport_request_id=reply["request_id"], ros_goal_status=data["ros_goal_status"],
                    action_arrived=True, internal_error_m=error, pose_frame_id=frame,
                    final_pose_stamp_ns=stamp, final_pose=pose)
    except (KeyError, TypeError, AttributeError, OverflowError):
        raise ValueError("invalid_action_result") from None


def check_phase_source(capture, *records):
    """Check any binding metadata supplied by independent sources for conflict."""
    binding = {k: capture[k] for k in _BINDING}
    binding.update(request_id=capture["request_id"], coordinate_frame=capture["frame_id"],
                   station_id=capture["station_id"], ros_clock_id=capture["clock_id"],
                   unit="m", position_unit="m", angle_unit="rad", reference_point="radar_imu")
    for item in records:
        _require(_external(item) and _matches(item, **{k: binding[k] for k in binding.keys() & item.keys()})
                 and item.get("interlock", False) is False and not item.get("feedback_error")
                 and item.get("timed_out", False) is False, "conflicting_action_update")


def _update(capture, row):
    _require(_matches(row, **{k: capture[k] for k in _BINDING})
             and _id(row.get("source_ref")) and type(row.get("at_ns")) is int, "action_update_binding_required")
    reply = row["reply"]
    _require(_matches(reply, request_id=capture["request_id"]), "action_request_id_mismatch")
    data = reply.get("data", {})
    records = (row, reply, data, data.get("result", {}), reply.get("motion_observation", {}))
    check_phase_source(capture, *records)
    for item in records:
        _require(item.get("physical_stop_confirmed") is None and item.get("control_handoff_confirmed") is None,
                 "independent_control_evidence_required")
    return reply


def phase_window(capture):
    """Both the native Action and the field20 CLI require one clock and one binding."""
    _require(_external(capture)
             and all(_id(capture.get(k)) for k in (*_BINDING, "request_id", "source_ref", "station_id"))
             and capture.get("ros_clock_id") == capture["clock_id"], "bound_action_request_required")
    _require(capture.get("timed_out", False) is False and capture.get("interlock", False) is False
             and not capture.get("feedback_error"), "action_timeout_or_interlock")
    check_phase_source(capture, capture)
    start, deadline, now, age = (capture[k] for k in ("started_ns", "deadline_ns", "reviewed_ns", "max_age_ns"))
    _require(all(type(t) is int for t in (start, deadline, now, age)) and 0 < start <= now
             and age > 0 and start < deadline, "action_clock_window_required")
    _require(now <= deadline, "action_review_expired")
    return start, deadline, now, age


def review_motion_update(capture, row, profile, report):
    """Standalone odometry received after the original terminal record."""
    arrived = capture["arrived_ns"]
    now, age, deadline = capture["reviewed_ns"], capture["max_age_ns"], capture["deadline_ns"]
    _require(row is not None, "motion_observation_timeout" if now >= deadline else "awaiting_motion_observation")
    reply = _update(capture, row)
    _require(_matches(row, arrival_ref=capture["source_ref"]) and row["source_ref"] != row["arrival_ref"]
             and arrived < row["at_ns"] <= min(now, deadline) and "data" not in reply
             and reply.get("type", "motion_observation") == "motion_observation",
             "independent_post_result_observation_required")
    motion = reply["motion_observation"]
    state = motion["state"]
    _require(state in _STATES, "unknown_motion_observation")
    report.update(motion_state=state, motion_ref=row["source_ref"], motion_at_ns=row["at_ns"])
    _require(state == "estimated_stationary", "motion_" + state)
    _require(reply.get("pose_after_settle") is not None, "settled_pose_unconfirmed")
    frame, stamp, pose = _stamped(reply["pose_after_settle"])
    begin, end = motion["start_ns"], motion["end_ns"]
    _require(motion.get("source") == "FAST-LIO" and frame == capture["frame_id"]
             and type(begin) is type(end) is int and arrived < begin < end <= row["at_ns"]
             and begin <= stamp <= end and now - stamp <= age, "fresh_post_result_odometry_required")
    distance, yaw = pose_errors(capture["goal"], pose)
    report.update(pose_after_settle=pose, settled_pose_stamp_ns=stamp,
                  settled_distance_m=distance, settled_yaw_error_rad=yaw)
    _check_station_bounds(profile, pose, (0, 0), "settled estimate")
    report.update(settled_estimate_in_tolerance=True)


def review_navigation_phases(capture, *, stations=None):
    """Replay one host capture up to the odometry estimate, always paused.

    The host supplies ordered action_updates, each with _BINDING, source_ref,
    at_ns and reply. The second links arrival_ref to the first. Both replies
    carry the transport request_id; navigation_call_id remains the host ID.
    All times including PoseStamped must be on one registered clock. The host
    supplies started_ns, arrived_ns, deadline_ns, reviewed_ns and max_age_ns.
    A fresh post-result FAST-LIO interval can carry a second PoseStamped.
    """
    report = dict(status="paused", sent=False, retry_allowed=False, execution_authorized=False,
                  physical_result_verified=False, action_arrived=False, motion_state=None,
                  physical_stop_confirmed=None, control_handoff_confirmed=None,
                  settled_estimate_in_tolerance=False)
    stage = "request"
    try:
        _require(_external(capture) and not {"reply", "args", "stdout", "returncode", "navigation_status",
                                            "motion_update", "motion_observation", "pose_after_settle"} & capture.keys(),
                 "bound_action_request_required")
        report.update(request_id=capture["navigation_call_id"], transport_request_id=capture["request_id"],
                      nav_evidence_ref=capture["source_ref"], transform_version=capture["transform_version"])
        start, deadline, now, age = phase_window(capture)
        profile = (stations or {}).get(capture["station_id"])
        _require(profile is not None, "registered_station_required")
        _navigation(profile)
        _require(_matches(capture, **{k: profile[k] for k in _STATION}) and abs(capture["goal"]["yaw"]) <= pi
                 and not any(pose_errors(profile["goal"], capture["goal"])), "sent_goal_mismatch")
        stage = "action_result"
        rows = capture["action_updates"]
        _require(isinstance(rows, list) and len(rows) <= 2, "ordered_action_pair_required")
        _require(rows, "action_result_timeout" if now >= deadline else "awaiting_action_result")
        first = _update(capture, rows[0])
        arrived = rows[0]["at_ns"]
        _require(_matches(capture, arrived_ns=arrived, source_ref=rows[0]["source_ref"])
                 and start < arrived <= min(now, deadline), "action_result_time_or_source_mismatch")
        report.update(transport_reason=first["data"]["result"].get("reason"),
                      ros_goal_status=first["data"].get("ros_goal_status"))
        report.update(read_action_result(first))
        stamp = report["final_pose_stamp_ns"]
        _require(report["pose_frame_id"] == capture["frame_id"] and start <= stamp <= arrived
                 and arrived - stamp <= age, "stale_or_unbound_action_pose")
        distance, yaw = pose_errors(capture["goal"], report["final_pose"])
        report.update(distance_m=distance, yaw_error_rad=yaw)
        _require(isclose(distance, report["internal_error_m"], abs_tol=1e-6), "action_pose_error_conflict")
        _check_station_bounds(profile, report["final_pose"], (0, 0), "action arrival")
        stage = "motion_observation"
        review_motion_update(capture, rows[1] if len(rows) == 2 else None, profile, report)
        return dict(report, blocked_at="stop", reason="independent_stop_required")
    except ValueError as exc:
        return dict(report, reason=str(exc), blocked_at=stage)
    except (AttributeError, KeyError, TypeError, OverflowError):
        return dict(report, reason="invalid_action_evidence", blocked_at=stage)
