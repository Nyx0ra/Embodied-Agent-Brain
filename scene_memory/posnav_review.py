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
from .topagent_cycle import _timed_record, stopped
from .topagent_effect import _coral, _external
from .topagent_memory import reviewed_identity
from .v6_log import _matches, _require, digest
from .v6_navigation import _STATION, _check_station_bounds, _navigation as check_station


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
    _require(_vector(xyyaw, 3) and abs(xyyaw[2]) <= pi, "invalid_posnav_pose")
    return dict(zip(("x", "y", "yaw"), xyyaw))


def _trace(run, rows):
    first, last = rows[0], rows[-1]
    names = [r["event"] for r in rows]
    result = dict(run=run, events=len(rows), commands=names.count("command"),
                  terminal=names[-1], reason=last.get("reason"),
                  status="incomplete_trace", stop_verified=False, execution_authorized=False)
    if names[0] != "request" or names.count("request") != 1:
        return result
    for field in ("pose_stamp_ns", "map_stamp_ns"):
        stamps = [row[field] for row in rows if row.get(field) is not None]
        _require(all(type(t) is int and t >= 0 for t in stamps)
                 and all(a <= b for a, b in zip(stamps, stamps[1:])), "invalid_controller_timestamps")
    result["goal"] = _pose(first["goal"])
    if "pose" in first and first["pose"] is not None:
        result["start_pose"] = _pose(first["pose"])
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
        if "body_gap_m" in last and _number(last["body_gap_m"]):
            result["terminal_body_gap_m"] = last["body_gap_m"]
        if "distance_m" in last:
            result["reported_distance_m"] = last["distance_m"]
    return result


def review_navigation_log(lines, *, expected=None):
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
            if expected and run == expected["run"]:
                _require(_external(row) and all(_matches(row, **{k: v}) for k, v in expected.items() if k in row),
                         "conflicting_controller_source")
            groups.setdefault(run, []).append((number, row))
        except (ValueError, KeyError, TypeError, OverflowError):
            invalid.append(number)
    reports = []
    for run, entries in groups.items():
        try:
            trace = _trace(run, [row for _, row in entries])
        except (ValueError, KeyError, TypeError, OverflowError):
            trace = dict(run=run, status="invalid_trace", stop_verified=False, execution_authorized=False)
        # A local end event may be a controller failure, even a few cm from the goal.
        trace["completion_reported"] = (trace["status"] == "command_ended"
                                        and trace.get("reason") == _COMPLETE)
        trace.update(first_line=entries[0][0], last_line=entries[-1][0])
        reports.append(trace)
    return dict(traces=reports, malformed_lines=invalid, sent=False, execution_authorized=False,
                physical_result_verified=False, request_correlation="unavailable_in_navigation_log")


def _terminal(reply):
    _require(_external(reply), "original_transport_reply_required")
    _require(reply.get("interlock", False) is False and not reply.get("feedback_error"), "feedback_or_interlock")
    _require(reply.get("outcome") != "not_reached", "not_reached")
    _require(_matches(reply, status="completed", reason=_COMPLETE)
             and reply.get("outcome") is None and reply.get("measured", True) is True,
             "command_not_confirmed")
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


def _controller(capture, scope, result, refs):
    """Verify a caller's explicit association with one controller session and local run.

    The workstation transport doesn't return a run number. Only an independent
    dispatch record can supply this link. Never choose a trace by matching a goal.
    """
    link = capture.get("controller_link")
    _require(_external(link) and _matches(link, **scope, arrival_ref=capture["source_ref"])
             and _id(link.get("controller_session")) and _id(link.get("source_ref"))
             and type(link.get("run")) is int and link["run"] >= 0, "controller_link_required")
    log = link.get("log")
    _require(_external(log) and _matches(log, controller_session=link["controller_session"],
                                        frame_id=capture["frame_id"], map_version=capture["map_version"])
             and _id(log.get("source_ref")) and isinstance(log.get("lines"), list)
             and all(type(line) is str for line in log["lines"]), "same_controller_log_required")
    for row in (link, log):
        _require(row["source_ref"] not in refs, "distinct_navigation_sources_required")
        refs.add(row["source_ref"])
    result.update(controller_run=link["run"], controller_session=link["controller_session"],
                  controller_log_ref=log["source_ref"], controller_link_ref=link["source_ref"])
    expected = dict(scope, run=link["run"], controller_session=link["controller_session"],
                    **{k: capture[k] for k in _STATION})
    parsed = review_navigation_log(log["lines"], expected=expected)
    item = next((t for t in parsed["traces"] if t["run"] == link["run"]), None)
    _require(item is not None and not parsed["malformed_lines"], "controller_trace_required")
    result["controller_trace"] = {k: v for k, v in item.items() if k != "changes"}
    _require(item["status"] in ("command_ended", "cancelled", "rejected"),
             "controller_trace_incomplete")
    _require(not any(pose_errors(capture["goal"], item["goal"])), "controller_goal_mismatch")
    return item


def _fresh_exposure(data, scope, station, refs, accepted, handoff):
    _require(_coral(data)
             and _matches(data, run_id=scope["run_id"], task_id=scope["task_id"],
                          clock_id=scope["clock_id"], map_version=station["map_version"],
                          synthetic=False, timestamp_source="exposure")
             and _id(data.get("observation_call_id")) and _id(data.get("evidence_ref"))
             and data["observation_call_id"] != scope["navigation_call_id"]
             and type(data.get("exposure_ns")) is int
             and data.get("robot_station", station["station_id"]) == station["station_id"],
             "same_call_exposure_required")
    # TopAgent's after_call_id denotes a manipulation or None on a plain observe.
    # Preserve it. An explicit independent link is then needed for the navigation.
    if "observation_link" in handoff or data.get("after_call_id") != scope["navigation_call_id"]:
        link = handoff.get("observation_link")
        _require("after_call_id" in data and (data["after_call_id"] is None or _id(data["after_call_id"]))
                 and data["after_call_id"] != data["observation_call_id"]
                 and _external(link) and _id(link.get("source_ref")) and link["source_ref"] not in refs
                 and _matches(link, **scope, **{k: data[k] for k in (
                     "observation_call_id", "after_call_id", "exposure_ns", "image_sha256", "evidence_ref")}),
                 "same_call_observation_link_required")
        refs.add(link["source_ref"])
    _require(data["evidence_ref"] not in refs, "distinct_navigation_sources_required")
    error = data.get("exposure_error_ns", 0)
    _require(type(error) is int and error >= 0 and data["exposure_ns"] - error > accepted,
             "post_handoff_exposure_required")


def _arrival_inventory(data):
    """Keep the original exposure intact for same-stance follow-up reviews."""
    snapshot = {k: data[k] for k in (
        "run_id", "task_id", "clock_id", "exposure_ns", "exposure_error_ns", "observation_call_id",
        "after_call_id", "image_sha256", "camera_session", "frame_id", "web_frame_id", "evidence_ref",
        "source_kind", "source_id", "device_timestamp_ms", "scene_version", "robot_station", "pose_id",
        "receipt_sha256") if k in data}
    objects = data.get("objects")
    if isinstance(objects, dict):
        snapshot["frame_objects_sha256"] = digest(objects)
        roles = {}
        for oid, obj in objects.items():
            if not (_id(oid) and _external(obj) and _id(obj.get("noun"))):
                continue
            role = dict(noun=obj["noun"])
            if _id(obj.get("color")):
                role["color"] = obj["color"]
            if reviewed_identity(data, dict(obj, object_id=oid)):
                role["instance_id"] = obj["instance_id"]
            roles[oid] = role
        snapshot["observed_roles"] = roles
    return snapshot


def review_posnav(capture, *, handoff=None, stations=None, inventory=None, require_controller=False):
    """Join a host-scoped native reply, independent stop/transfer records and a new exposure.

    capture keeps the unmodified g1_transport reply under 'reply', the actual
    sent goal (x,y,yaw), station metadata, call scope, arrived_ns and source_ref.
    For the workstation Agent command, supply saved 'stdout' and 'returncode'
    instead of 'reply', plus the actual 'args' after nav for an explicit goal.
    The host supplies the scope and records the evidence outside this review.
    handoff follows topagent_story's navigation schema plus control_released and
    receiver_accepted records under control_events. No clock conversion is guessed.

    For field integration pass require_controller=True. The caller retains
    capture.controller_link (scope, arrival_ref, source_ref, controller_session,
    run, log). Its log holds that session's frame_id, map_version, source_ref,
    controller_session and unmodified G1_NAV lines. A supplied link is always
    checked. Without one only the historical paired-transport contract is tested.
    For a native story observation use handoff.observation_link to bind the
    original after_call_id to the nav scope, exposure and exact image.
    """
    result = dict(status="paused", arrival_verified=False, stop_verified=False, controller_verified=False,
                  control_returned=False, fresh_frame=False, execution_authorized=False,
                  sent=False, physical_result_verified=False, retry_allowed=False)
    stage = "request"
    try:
        _require(_external(capture) and type(require_controller) is bool, "request_capture_required")
        cli = "stdout" in capture or "returncode" in capture
        if all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref")):
            result.update(request_id=capture["navigation_call_id"], nav_evidence_ref=capture["source_ref"])
        stage = "transport"
        _require(capture.get("interlock", False) is False and not capture.get("feedback_error"),
                 "feedback_or_interlock")
        # Retain failure location on the explicitly linked controller even if
        # the CLI subsequently failed or timed out. A log cannot settle a call.
        refs, trace = {capture.get("source_ref")}, None
        if "controller_link" in capture:
            stage = "controller"
            trace = _controller(capture, {k: capture[k] for k in _SCOPE}, result, refs)
        stage = "transport"
        reply = _cli_reply(capture, result) if cli else capture.get("reply")
        if not cli and isinstance(reply, dict):
            result.update(transport_status=reply.get("status"), transport_reason=reply.get("reason"))
        pose = _terminal(reply)
        _require(all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref", "station_id")),
                 "host_call_scope_required")
        scope = {k: capture[k] for k in _SCOPE}
        _require(all(reply[k] == capture[k] for k in (*_SCOPE, *_STATION) if k in reply),
                 "conflicting_transport_scope")
        stage = "goal"
        if cli:
            _verify_cli_goal(capture)
        station = capture["station_id"]
        profile = (stations or {}).get(station)
        _require(profile is not None, "registered_station_required")
        check_station(profile)
        _require(_matches(capture, **{k: profile[k] for k in _STATION})
                 and abs(capture["goal"]["yaw"]) <= pi
                 and not any(pose_errors(profile["goal"], capture["goal"])), "sent_goal_mismatch")
        result.update(goal=dict(capture["goal"]), station_id=station, map_version=profile["map_version"],
                      final_pose=pose)
        stage = "controller"
        if require_controller or trace is not None:
            _require(trace is not None, "controller_link_required")
            _require(trace["completion_reported"] and trace.get("last_pose") is not None,
                     "controller_completion_unconfirmed")
            _require(max(pose_errors(trace["last_pose"], pose)) <= 1e-8, "controller_pose_mismatch")
            if "reported_distance_m" in trace:
                _require(_number(trace["reported_distance_m"]) and trace["reported_distance_m"] >= 0
                         and isclose(trace["reported_distance_m"], trace["distance_m"], abs_tol=1e-8),
                         "controller_distance_mismatch")
            result["controller_verified"] = True
        stage = "arrival"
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
                 and handoff.get("arrival_verified", True) is True,
                 "conflicting_handoff_evidence")
        errors = handoff.get("alignment_error_m_rad")
        _require(_matches(handoff, measured=True, **{k: profile[k] for k in _STATION})
                 and _vector(errors, 2) and min(errors) >= 0, "measured_station_and_frame_required")
        _check_station_bounds(profile, handoff["final_pose"], errors, "measured arrival")
        result.update(arrival_verified=True, arrived_ns=handoff["arrived_ns"])
        stage = "stop"
        _require(handoff.get("stop_verified", True) is True
                 and _id(handoff.get("stop_ref")) and handoff["stop_ref"] not in refs
                 and type(handoff.get("standstill_ns")) is int, "independent_stop_required")
        refs.add(handoff["stop_ref"])
        _require(stopped(handoff.get("stop_events"), scope, handoff["arrived_ns"],
                         handoff["standstill_ns"], refs), "navigation_stop_move_and_balance_stand_required")
        result.update(stop_verified=True, standstill_ns=handoff["standstill_ns"], stop_ref=handoff["stop_ref"])
        stage = "handoff"
        events = handoff.get("control_events", {})
        released = _timed_record(events.get("control_released"), "control_released", scope, refs)
        accepted = _timed_record(events.get("receiver_accepted"), "receiver_accepted", scope, refs)
        _require(handoff.get("control_returned", True) is True
                 and released is not None and accepted is not None
                 and handoff["standstill_ns"] <= released <= accepted,
                 "control_transfer_before_exposure_required")
        result.update(control_returned=True, released_ns=released, accepted_ns=accepted)
        stage = "camera"
        _require(handoff.get("fresh_frame", True) is True, "conflicting_handoff_evidence")
        _fresh_exposure(inventory, scope, profile, refs, accepted, handoff)
        result.update(_arrival_inventory(inventory))
        return dict(result, status="confirmed", fresh_frame=True)
    except ValueError as exc:
        return dict(result, reason=str(exc), blocked_at=stage)
    except (AttributeError, TypeError, KeyError, OverflowError):
        return dict(result, reason="invalid_navigation_evidence", blocked_at=stage)
