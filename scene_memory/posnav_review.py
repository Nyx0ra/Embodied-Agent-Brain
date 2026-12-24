"""Read-only review of 619 PosNav telemetry and its separate workstation reply.

The G1_NAV run counter is local to a controller. Never join it to a host call
by time, pose or log order. Only the host's captured request/reply pair can
participate in a station handoff.
"""
from math import isclose, pi

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _number, _vector
from .handoff_review import pose_errors
from .topagent_cycle import _timed_record
from .topagent_effect import _coral, _external
from .topagent_story import _navigation
from .v6_log import _matches, _require
from .v6_navigation import _STATION


_COMPLETE = "Final approach completed"
_SCOPE = ("run_id", "task_id", "navigation_call_id", "clock_id")
_CLI_PAUSE = {
    "pending": (2, "navigation_preparing"),
    "busy": (1, "navigation_busy"),
    "unknown": (1, "navigation_state_unknown"),
    "offline": (1, "navigation_offline"),
    "failed": (1, "navigation_failed"),
    "idle": (0, "navigation_idle"),
    "unlocked": (0, "navigation_interlock_acknowledged"),
    "stop_requested": (0, "navigation_stop_requested"),
}


def _pose(xyyaw):
    _require(_vector(xyyaw, 3), "invalid_posnav_pose")
    return dict(zip(("x", "y", "yaw"), xyyaw))


def _trace(run, rows):
    first, last = rows[0], rows[-1]
    names = [r["event"] for r in rows]
    result = dict(run=run, events=len(rows), commands=names.count("command"),
                  terminal=names[-1], reason=last.get("reason"),
                  status="incomplete_trace", stop_verified=False, execution_authorized=False)
    if names[0] != "request" or names.count("request") != 1:
        return result
    result["goal"] = _pose(first["goal"])
    result["map_stamps_ns"] = [first.get("map_stamp_ns"), last.get("map_stamp_ns")]
    result["pose_stamps_ns"] = [first.get("pose_stamp_ns"), last.get("pose_stamp_ns")]
    gaps = [r["body_gap_m"] for r in rows if _number(r.get("body_gap_m"))]
    result["min_body_gap_m"] = min(gaps, default=None)
    # Keep changes of phase or blocking reason, not every heartbeat. Sampling
    # cannot prove the number of replans or the duration of a physical stop.
    result["changes"] = []
    previous = None
    for row in rows:
        key = (row["event"], row.get("state"), row.get("reason"))
        if key != previous:
            result["changes"].append({k: row.get(k) for k in (
                "event", "state", "reason", "pose_stamp_ns", "map_stamp_ns", "body_gap_m", "distance_m")})
        previous = key
    if names == ["request", "rejected"]:
        result["status"] = "rejected"
    elif (names[:2] == ["request", "start"] and names[-1] in ("end", "cancel")
          and all(n == "command" for n in names[2:-1])):
        result["status"] = "cancelled" if names[-1] == "cancel" else "command_ended"
        if last.get("pose") is not None:
            result["last_pose"] = _pose(last["pose"])
            result["distance_m"], result["yaw_error_rad"] = pose_errors(result["goal"], result["last_pose"])
    return result


def review_navigation_log(lines):
    """Read chronological navigation.log lines, including ROS prefixes, without dispatching."""
    groups, invalid = {}, []
    for number, line in enumerate(lines, 1):
        if "G1_NAV " not in line:
            continue
        try:
            row = strict_json(line.partition("G1_NAV ")[2])
            run = row["run"]
            if type(run) is not int or run < 0 or not _id(row["event"]):
                raise ValueError
            groups.setdefault(run, []).append(row)
        except (ValueError, KeyError, TypeError):
            invalid.append(number)
    reports = []
    for run, rows in groups.items():
        try:
            reports.append(_trace(run, rows))
        except (ValueError, KeyError, TypeError, OverflowError):
            reports.append(dict(run=run, status="invalid_trace", stop_verified=False))
    return dict(traces=reports, malformed_lines=invalid, sent=False, execution_authorized=False,
                physical_result_verified=False, request_correlation="unavailable_in_navigation_log")


def _terminal(reply):
    _require(_external(reply), "original_transport_reply_required")
    _require(reply.get("interlock", False) is False and not reply.get("feedback_error"), "feedback_or_interlock")
    _require(reply.get("outcome") != "not_reached", "not_reached")
    _require(_matches(reply, status="completed", reason=_COMPLETE)
             and not reply.get("outcome"), "command_not_confirmed")
    # This version explicitly returns false even on completion. It has no
    # controller-level stop evidence. A different schema needs its own review.
    _require(reply.get("stop_verified") is False, "unexpected_transport_stop_contract")
    return _pose(reply.get("pose"))


def _cli_reply(capture, report):
    """Interpret the saved Agent command envelope, including its nonzero exits."""
    _require("reply" not in capture and type(capture.get("stdout")) is str,
             "original_g1config_stdout_required")
    try:
        reply = strict_json(capture["stdout"])
    except (ValueError, OverflowError):
        raise ValueError("invalid_g1config_json") from None
    _require(_external(reply) and _id(reply.get("status")), "invalid_g1config_reply")
    state = reply["status"]
    report.update(transport_status=state, transport_reason=reply.get("reason"))
    _require(state == "completed" or state in _CLI_PAUSE, "invalid_g1config_status")
    code = capture.get("returncode")
    expected, reason = (0, None) if state == "completed" else _CLI_PAUSE[state]
    _require(type(code) is int and code == expected, "g1config_exit_status_mismatch")
    if state == "pending":
        _require(reply.get("queued") is False, "invalid_g1config_queue_state")
        report["queued"] = False
    if (state == "idle" and type(reply.get("ready")) is bool
            and reply.get("interlock", False) is False and not reply.get("feedback_error")):
        report["localization_ready"] = reply["ready"]
    if reason is not None:
        raise ValueError(reason)
    return reply


def _verify_cli_goal(capture):
    # The field CLI does not echo the effective goal for a hand-drawn arrow.
    # Only the explicit coordinate arguments can be compared on this path.
    args = capture.get("args")
    _require(isinstance(args, list) and len(args) == 3 and all(_id(a) for a in args),
             "explicit_sent_goal_required")
    try:
        xyz = [float(a) for a in args]
    except ValueError:
        raise ValueError("invalid_g1config_goal") from None
    _require(_vector(xyz, 3) and abs(xyz[2]) <= pi, "invalid_g1config_goal")
    actual = _pose(xyz)
    recorded = capture["goal"]
    _require(isinstance(recorded, dict) and all(_number(recorded.get(k)) for k in actual)
             and actual == recorded, "sent_goal_mismatch")


def review_posnav(capture, *, handoff=None, stations=None, inventory=None):
    """Join a host-scoped native reply, independent stop/transfer records and a new exposure.

    capture keeps the unmodified g1_transport reply under 'reply', the actual
    sent goal (x,y,yaw), station metadata, call scope, arrived_ns and source_ref.
    For the workstation Agent command, supply saved 'stdout' and 'returncode'
    instead of 'reply', plus the actual 'args' after nav for an explicit goal.
    The host supplies the scope and records the evidence outside this review.
    handoff follows topagent_story's navigation schema plus control_released and
    receiver_accepted records under control_events. No clock conversion is guessed.
    """
    result = dict(status="paused", arrival_verified=False, stop_verified=False,
                  control_returned=False, fresh_frame=False, execution_authorized=False,
                  sent=False, physical_result_verified=False, retry_allowed=False)
    try:
        _require(_external(capture), "request_capture_required")
        cli = "stdout" in capture or "returncode" in capture
        if cli and all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref")):
            result.update(request_id=capture["navigation_call_id"], nav_evidence_ref=capture["source_ref"])
        _require(capture.get("interlock", False) is False and not capture.get("feedback_error"),
                 "feedback_or_interlock")
        reply = _cli_reply(capture, result) if cli else capture.get("reply")
        if not cli and isinstance(reply, dict):
            result.update(transport_status=reply.get("status"), transport_reason=reply.get("reason"))
        pose = _terminal(reply)
        _require(all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref", "station_id")),
                 "host_call_scope_required")
        scope = {k: capture[k] for k in _SCOPE}
        _require(all(reply[k] == capture[k] for k in (*_SCOPE, *_STATION) if k in reply),
                 "conflicting_transport_scope")
        if cli:
            _verify_cli_goal(capture)
        else:
            result.update(request_id=scope["navigation_call_id"], nav_evidence_ref=capture["source_ref"])
        station = capture["station_id"]
        profile = (stations or {}).get(station)
        _require(profile and _matches(capture, **{k: profile[k] for k in _STATION})
                 and not any(pose_errors(profile["goal"], capture["goal"])), "sent_goal_mismatch")
        distance, angle = pose_errors(capture["goal"], pose)
        result.update(distance_m=distance, yaw_error_rad=angle)
        for key in ("distance_m", "yaw_error_rad"):
            _require(_number(reply.get(key)) and reply[key] >= 0
                     and isclose(reply[key], result[key], abs_tol=1e-8), "transport_pose_mismatch")
        _require(_external(handoff) and _matches(handoff, **scope, arrival_ref=capture["source_ref"],
                                                 arrived_ns=capture["arrived_ns"], final_pose=pose)
                 and type(capture["arrived_ns"]) is int and capture["arrived_ns"] >= 0,
                 "same_call_handoff_required")
        _require(handoff.get("interlock", False) is False and not handoff.get("feedback_error")
                 and all(handoff.get(k, True) is True for k in
                         ("arrival_verified", "stop_verified", "control_returned", "fresh_frame")),
                 "conflicting_handoff_evidence")
        data = inventory
        _require(isinstance(data, dict) and _coral(data)
                 and _matches(data, run_id=scope["run_id"], task_id=scope["task_id"],
                              clock_id=scope["clock_id"], after_call_id=scope["navigation_call_id"],
                              synthetic=False, timestamp_source="exposure")
                 and _id(data.get("observation_call_id"))
                 and data["observation_call_id"] != scope["navigation_call_id"]
                 and type(data.get("exposure_ns")) is int
                 and data.get("robot_station", station) == station, "same_call_exposure_required")
        nav = _navigation(dict(station_id=station, navigation=handoff), None, data, stations)
        refs = {nav["arrival_ref"], nav["stop_ref"], data["evidence_ref"]}
        for name in ("StopMove", "BalanceStand"):
            refs.add(nav["stop_events"][name]["source_ref"])
        _require(len(refs) == 5, "distinct_navigation_sources_required")
        result.update(arrival_verified=True, stop_verified=True)
        events = nav.get("control_events", {})
        released = _timed_record(events.get("control_released"), "control_released", scope, refs)
        accepted = _timed_record(events.get("receiver_accepted"), "receiver_accepted", scope, refs)
        _require(released is not None and accepted is not None
                 and nav["standstill_ns"] <= released <= accepted < data["exposure_ns"],
                 "control_transfer_before_exposure_required")
        result.update({k: data[k] for k in ("run_id", "task_id", "observation_call_id",
                                            "image_sha256", "camera_session", "frame_id", "evidence_ref")})
        return dict(result, status="confirmed", control_returned=True, fresh_frame=True)
    except ValueError as exc:
        return dict(result, reason=str(exc))
    except (AttributeError, TypeError, KeyError, OverflowError):
        return dict(result, reason="invalid_navigation_evidence")
