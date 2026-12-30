"""Read-only review of 619 PosNav telemetry and its separate workstation reply.

The G1_NAV run counter is local to a controller. Never join it to a host call
by time, pose or log order. Only the host's captured request/reply pair can
participate in a station handoff.
"""
from math import isclose, pi
import re

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _number, _vector
from .handoff_review import pose_errors
from .posnav_phases import check_phase_source, phase_window, review_motion_update, review_navigation_phases
from .topagent_cycle import _timed_record, stopped
from .topagent_effect import _coral, _external
from .topagent_memory import reviewed_identity
from .v6_log import _matches, _require, digest
from .v6_navigation import _STATION, _check_station_bounds, _navigation as check_station


_COMPLETE = "Final approach completed"
FIELD20 = "619-field20-20261224"
FIELD20_FRAME = "d3_619_slam_world_x_forward_y_left_z_up_m"
_SCOPE = ("run_id", "task_id", "navigation_call_id", "clock_id")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ADJUSTED = re.compile(r"goal adjusted (\S+) m: \(([^()]*)\) -> \(([^()]*)\)$")
_START_REPLY = "start result via navigation status: "
_START_FIELD = re.compile(r"'(goal_stamp_ns|reply_id|success)': (\d+|True|False)(?=[,}])")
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
            result["terminal_pose_stamp_ns"] = last.get("pose_stamp_ns")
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


def review_desktop_navigation_log(lines):
    """Read the desktop GUI diagnostics without assigning commands to controller runs."""
    adjustments, start_replies, endings, invalid = [], [], [], []
    for number, original in enumerate(lines, 1):
        line = _ANSI.sub("", original).strip()
        try:
            if "goal adjusted " in line:
                match = _ADJUSTED.search(line)
                _require(match is not None, "invalid_desktop_adjustment")
                distance, drawn, adjusted = match.groups()
                distance = float(distance)
                _require(_number(distance) and distance >= 0, "invalid_desktop_adjustment")
                adjustments.append(dict(line=number, backoff_m=distance,
                                        drawn_goal=_pose([float(v) for v in drawn.split(",")]),
                                        adjusted_goal=_pose([float(v) for v in adjusted.split(",")])))
            elif _START_REPLY in line:
                fields = _START_FIELD.findall(line.partition(_START_REPLY)[2])
                values = dict(fields)
                _require(len(fields) == len(values) == 3 and values["success"] in ("True", "False"),
                         "invalid_desktop_start_reply")
                start_replies.append(dict(line=number, goal_stamp_ns=int(values["goal_stamp_ns"]),
                                          reply_id=int(values["reply_id"]), success=values["success"] == "True"))
            elif " end after " in line:
                # GUI endings can occur without a drawn/adjusted goal or start reply.
                stage, sep, reason = line.partition(" end after ")[2].partition(": ")
                _require(sep and _id(stage) and _id(reason), "invalid_desktop_end")
                endings.append(dict(line=number, stage=stage, reason=reason,
                                    completion_reported=reason == _COMPLETE))
        except (ValueError, KeyError, OverflowError):
            invalid.append(number)
    return dict(adjustments=adjustments, start_replies=start_replies, terminal_events=endings,
                malformed_lines=invalid, stop_verified=False, control_returned=False,
                request_correlation="desktop_records_have_no_host_call_or_controller_run",
                sent=False, retry_allowed=False, execution_authorized=False, physical_result_verified=False)


def _terminal(reply):
    _require(_external(reply), "original_transport_reply_required")
    _require(not {"direction", "velocity", "duration_s"} & reply.keys(),
             "movement_requires_new_arrival")
    _require("arm_phase" not in reply, "arm_release_is_not_navigation")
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
    if "direction" in reply or capture.get("command") == "move":
        # A broken connection to station.sock can omit direction even though
        # the caller attempted a movement. Do not recover the old station.
        report.update(movement_direction=reply.get("direction"), previous_station_invalidated=True)
        raise ValueError("movement_requires_new_arrival")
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


def is_field20(capture):
    """Route candidate CLI records to the stricter checks. Only status proves a build."""
    if not isinstance(capture, dict):
        return False
    if {"navigation_build", "navigation_status", "motion_update", "arm_handoff"} & capture.keys():
        return True
    # Missing phase metadata must not downgrade an identified request to the
    # historical CLI contract. Native Action captures use action_updates.
    return ("action_updates" not in capture
            and (capture.get("frame_id") == FIELD20_FRAME or "request_id" in capture))


def _field20_arrival(capture, reply, trace, refs, report):
    """Cross-check a CLI response against the independently retained status and controller.

    The CLI echoes neither the request ID nor the terminal pose timestamp. The
    dispatch owner supplies the same request ID on the session/run link and
    navigation_status envelope. Only the terminal G1_NAV sample dates the pose.
    """
    start, _, now, age = phase_window(capture)
    arrived = capture["arrived_ns"]
    stamp = trace.get("terminal_pose_stamp_ns")
    _require(type(arrived) is type(stamp) is int and start <= stamp <= arrived <= now
             and arrived > start and arrived - stamp <= age, "stale_or_unbound_field20_pose")
    _require(_matches(capture, frame_id=FIELD20_FRAME) and capture.get("navigation_build", FIELD20) == FIELD20,
             "field20_frame_or_build_mismatch")
    status = capture.get("navigation_status")
    link = capture["controller_link"]
    _require(_matches(status, request_id=capture["request_id"], navigation_call_id=capture["navigation_call_id"],
                      controller_session=link["controller_session"], run=link["run"],
                      clock_id=capture["clock_id"], arrival_ref=capture["source_ref"])
             and type(status.get("at_ns")) is int and stamp <= status["at_ns"] <= now
             and _id(status.get("source_ref")) and status["source_ref"] not in refs,
             "field20_navigation_status_required")
    raw = status["reply"]
    check_phase_source(capture, reply, status, raw)
    _require(all(item.get("physical_stop_confirmed") is None and item.get("control_handoff_confirmed") is None
                 for item in (capture, reply, status, raw)), "independent_control_evidence_required")
    radius = raw.get("goal_inflation_cells")
    _require(_matches(raw, navigation_build=FIELD20, active=False, controller_reason=_COMPLETE)
             and type(radius) is int and radius in (1, 2)
             and _pose(raw["final_goal"]) == capture["goal"], "field20_terminal_goal_required")
    distance, angle = raw.get("internal_error_m"), raw.get("final_yaw_error_rad")
    _require(_number(distance) and distance >= 0 and _number(angle)
             and isclose(distance, report["distance_m"], abs_tol=1e-6)
             and isclose(abs(angle), report["yaw_error_rad"], abs_tol=1e-6),
             "field20_terminal_error_mismatch")
    refs.add(status["source_ref"])
    report.update(navigation_build=FIELD20, navigation_status_ref=status["source_ref"],
                  goal_inflation_cells=radius, final_pose_stamp_ns=stamp, pose_frame_id=capture["frame_id"],
                  transport_stop_verified=False, transform_version=capture["transform_version"])
    # This optional receipt describes release *before* navigation. It cannot
    # establish stop, post-navigation acceptance, or continued object retention.
    if "arm_handoff" in capture:
        arm = capture["arm_handoff"]
        _require(_matches(arm, request_id=capture["request_id"], navigation_call_id=capture["navigation_call_id"],
                          clock_id=capture["clock_id"], action="release_for_navigation")
                 and _id(arm.get("source_ref")) and arm["source_ref"] not in refs
                 and type(arm.get("at_ns")) is int and start <= arm["at_ns"] <= stamp
                 and _matches(arm.get("reply"), status="completed", finished=True, arm_phase="idle"),
                 "pre_navigation_release_unconfirmed")
        check_phase_source(capture, arm, arm["reply"])
        refs.add(arm["source_ref"])
        report["pre_navigation_release_ref"] = arm["source_ref"]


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
    if "action_updates" in capture or is_field20(capture):
        check_phase_source(capture, link, log)
        expected.update(request_id=capture["request_id"], transform_version=capture["transform_version"])
    if is_field20(capture):
        _require(all(row.get("navigation_build", FIELD20) == FIELD20 for row in (link, log)),
                 "field20_frame_or_build_mismatch")
        expected["navigation_build"] = FIELD20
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
    For field20 also keep navigation_status (reply, source_ref, arrival_ref,
    request_id, navigation_call_id, controller_session, run, clock_id and at_ns),
    the phase clock window and the second Action-style row as motion_update.
    The request_id must come from an independent paired dispatch record.
    The terminal timestamp is from the linked controller, not CLI receipt time.
    Alternatively, supply 'action_updates' per posnav_phases. The transport
    request ID is kept separate from the host call ID. An odometry estimate
    never supplies the controller link, physical stop or release evidence.
    For this path both controller_link and handoff must explicitly bind the
    same transport request_id and transform_version as the two updates.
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
        workstation = is_field20(capture)
        phased = "action_updates" in capture or workstation
        if workstation:
            result.update(action_arrived=False, settled_estimate_in_tolerance=False, motion_state=None,
                          physical_stop_confirmed=None, control_handoff_confirmed=None)
            _require(cli and "action_updates" not in capture, "field20_cli_capture_required")
        if all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref")):
            result.update(request_id=capture["navigation_call_id"], nav_evidence_ref=capture["source_ref"])
        if phased and _id(capture.get("request_id")):
            result["transport_request_id"] = capture["request_id"]
        stage = "transport"
        _require(capture.get("interlock", False) is False and capture.get("timed_out", False) is False
                 and not capture.get("feedback_error"),
                 "feedback_or_interlock")
        # Retain failure location on the explicitly linked controller even if
        # the CLI subsequently failed or timed out. A log cannot settle a call.
        refs, trace = {capture.get("source_ref")}, None
        if "controller_link" in capture:
            stage = "controller"
            trace = _controller(capture, {k: capture[k] for k in _SCOPE}, result, refs)
        stage = "transport"
        _require(not {"motion_observation", "pose_after_settle"} & capture.keys(), "ordered_action_pair_required")
        if phased and not workstation:
            result.update(review_navigation_phases(capture, stations=stations))
            if not result["settled_estimate_in_tolerance"]:
                return result
            result.pop("blocked_at")
            result.pop("reason")
            _require(result["motion_ref"] not in refs, "distinct_navigation_sources_required")
            refs.add(result["motion_ref"])
            pose = result["final_pose"]
        else:
            reply = _cli_reply(capture, result) if cli else capture.get("reply")
            if not cli and isinstance(reply, dict):
                result.update(transport_status=reply.get("status"), transport_reason=reply.get("reason"))
            pose = _terminal(reply)
            _require(not {"action_updates", "motion_observation", "pose_after_settle", "motion_update",
                          "navigation_status", "navigation_build", "arm_handoff"} & reply.keys(),
                     "ordered_action_pair_required")
            _require(all(_id(capture.get(k)) for k in (*_SCOPE, "source_ref", "station_id")),
                     "host_call_scope_required")
            _require(all(reply[k] == capture[k] for k in (*_SCOPE, *_STATION) if k in reply),
                     "conflicting_transport_scope")
        scope = {k: capture[k] for k in _SCOPE}
        binding = {k: capture[k] for k in ("request_id", "transform_version")} if phased else {}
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
        if phased or require_controller or trace is not None:
            _require(trace is not None and _matches(capture["controller_link"], **binding),
                     "controller_link_required")
            _require(trace["completion_reported"] and trace.get("last_pose") is not None,
                     "controller_completion_unconfirmed")
            _require(max(pose_errors(trace["last_pose"], pose)) <= 1e-8, "controller_pose_mismatch")
            if "reported_distance_m" in trace:
                _require(_number(trace["reported_distance_m"]) and trace["reported_distance_m"] >= 0
                         and isclose(trace["reported_distance_m"], trace["distance_m"], abs_tol=1e-8),
                         "controller_distance_mismatch")
            result["controller_verified"] = True
        stage = "arrival"
        if not phased or workstation:
            distance, angle = pose_errors(capture["goal"], pose)
            result.update(distance_m=distance, yaw_error_rad=angle)
            for key in ("distance_m", "yaw_error_rad"):
                _require(_number(reply.get(key)) and reply[key] >= 0
                         and isclose(reply[key], result[key], abs_tol=1e-8), "transport_pose_mismatch")
        if workstation:
            _field20_arrival(capture, reply, trace, refs, result)
            _check_station_bounds(profile, pose, (0, 0), "field20 arrival")
            result["action_arrived"] = True
            stage = "motion_observation"
            row = capture.get("motion_update")
            if row is not None:
                _require(row.get("source_ref") not in refs, "distinct_navigation_sources_required")
            review_motion_update(capture, row, profile, result)
            refs.add(result["motion_ref"])
            stage = "arrival"
        _require(_external(handoff) and _matches(handoff, **scope, **binding, arrival_ref=capture["source_ref"],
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
        if phased:
            check_phase_source(capture, handoff)
            _check_station_bounds(profile, result["pose_after_settle"], errors, "settled estimate")
        result.update(arrival_verified=True, arrived_ns=handoff["arrived_ns"])
        stage = "stop"
        _require(handoff.get("stop_verified", True) is True
                 and _id(handoff.get("stop_ref")) and handoff["stop_ref"] not in refs
                 and type(handoff.get("standstill_ns")) is int, "independent_stop_required")
        refs.add(handoff["stop_ref"])
        _require(stopped(handoff.get("stop_events"), scope, handoff["arrived_ns"],
                         handoff["standstill_ns"], refs), "navigation_stop_move_and_balance_stand_required")
        if phased:
            check_phase_source(capture, *(handoff["stop_events"][k] for k in ("StopMove", "BalanceStand")))
            _require(handoff.get("physical_stop_confirmed", True) is True, "conflicting_handoff_evidence")
            result["physical_stop_confirmed"] = True
        result.update(stop_verified=True, standstill_ns=handoff["standstill_ns"], stop_ref=handoff["stop_ref"])
        stage = "handoff"
        events = handoff.get("control_events", {})
        released = _timed_record(events.get("control_released"), "control_released", scope, refs)
        accepted = _timed_record(events.get("receiver_accepted"), "receiver_accepted", scope, refs)
        _require(handoff.get("control_returned", True) is True
                 and released is not None and accepted is not None
                 and handoff["standstill_ns"] <= released <= accepted,
                 "control_transfer_before_exposure_required")
        if phased:
            check_phase_source(capture, events["control_released"], events["receiver_accepted"])
            _require(result["motion_at_ns"] <= released <= accepted <= capture["reviewed_ns"],
                     "motion_observation_before_release_required")
            if workstation:
                _require(capture["navigation_status"]["at_ns"] <= released,
                         "terminal_status_before_release_required")
            _require(handoff.get("control_handoff_confirmed", True) is True, "conflicting_handoff_evidence")
            result.update(control_handoff_confirmed=True,
                          release_ref=events["control_released"]["source_ref"],
                          acceptance_ref=events["receiver_accepted"]["source_ref"])
        result.update(control_returned=True, released_ns=released, accepted_ns=accepted)
        stage = "camera"
        _require(handoff.get("fresh_frame", True) is True, "conflicting_handoff_evidence")
        _fresh_exposure(inventory, scope, profile, refs, accepted, handoff)
        if phased:
            if "observation_link" in handoff:
                check_phase_source(capture, handoff["observation_link"])
            _require(inventory["exposure_ns"] + inventory.get("exposure_error_ns", 0) <= capture["reviewed_ns"],
                     "exposure_after_action_review")
        result.update(_arrival_inventory(inventory))
        return dict(result, status="confirmed", fresh_frame=True)
    except ValueError as exc:
        return dict(result, reason=str(exc), blocked_at=stage)
    except (AttributeError, TypeError, KeyError, OverflowError):
        return dict(result, reason="invalid_navigation_evidence", blocked_at=stage)
