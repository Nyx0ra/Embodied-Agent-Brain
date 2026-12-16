"""Translate one captured TCP navigation attempt into an offline V6 arrival row."""
from datetime import datetime
from fractions import Fraction
from math import inf, nextafter, pi
from uuid import UUID

from .action_evidence import _id
from .desk_placement import _number, _vector
from .g1_protocol import _pose, _stamp
from .handoff_review import pose_errors
from .v6_alignment import _convert_interval, _transform_pose, validate_alignment
from .v6_log import _matches, _require


_PROTOCOL = "nebula.navigation.tcp.v1"
_CORRELATION = ("source_ref", "navigation_call_id", "source_action_id", "request_id",
                "client_connection_id", "ros_frame_id")
_ROW_FIELDS = {"kind", "source_ref", "interval_s", "verified", "status", "reason", "measured", "final_pose"}
_STATION = ("station_id", "frame_id", "map_version", "unit", "angle_unit")
_NAV_FIELDS = {"goal", "position_tolerance_m", "yaw_tolerance_rad"}


def _navigation(nav):
    _require(isinstance(nav, dict) and set(nav) == set(_STATION) | _NAV_FIELDS
             and all(_id(nav[k]) for k in _STATION)
             and nav["unit"] == "m" and nav["angle_unit"] == "rad"
             and _number(nav["position_tolerance_m"]) and nav["position_tolerance_m"] >= 0
             and _number(nav["yaw_tolerance_rad"]) and 0 <= nav["yaw_tolerance_rad"] <= pi,
             "invalid station configuration")
    pose_errors(nav["goal"], nav["goal"])


def _object(value, name):
    _require(isinstance(value, dict), f"missing or invalid navigation {name}")
    return value


def _ns(stamp):
    _stamp(stamp)
    return stamp["sec"] * 1_000_000_000 + stamp["nanosec"]


def _seconds_bounds(ns):
    exact = Fraction(ns, 1_000_000_000)
    rounded = float(exact)
    return [nextafter(rounded, -inf) if rounded > exact else rounded,
            nextafter(rounded, inf) if rounded < exact else rounded]


def _packet_time(packet):
    value = packet.get("utc")
    _require(_id(value), "invalid navigation packet UTC")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("invalid navigation packet UTC") from None
    _require(stamp.utcoffset() is not None, "navigation packet UTC has no timezone")
    return stamp


def _request_goal(request, transport, correlation):
    request_binding = dict(request_id=transport["request_id"], coordinate_frame=transport["coordinate_frame"],
                           source_action_id=correlation["source_action_id"])
    _require(_matches(request, **request_binding), "navigation request does not match the captured action and frame")
    if request.get("type") == "agent_call":
        _require(_matches(request, transport="tcp", client_connection_id=transport["client_connection_id"])
                 and request.get("protocol", _PROTOCOL) == _PROTOCOL,
                 "navigation send record does not match the TCP connection")
        return _object(request.get("goal16"), "send-record goal")
    _require(_matches(request, type="navigate", protocol=_PROTOCOL)
             and ("client_connection_id" not in request
                  or request["client_connection_id"] == transport["client_connection_id"]),
             "invalid navigation request protocol or connection")
    return _object(request.get("goal"), "request goal")


def _check_metadata(nodes, correlation):
    declared = {k: correlation[k] for k in (*_CORRELATION, *_STATION) if k != "source_ref"}
    declared.update(position_unit="m", coordinate_frame=correlation["frame_id"], reference_point="radar_imu")
    for key in ("ros_goal_uuid", "ros_action_goal_uuid"):
        if any(key in node for node in nodes):
            _require("ros_goal_uuid" in correlation, "ROS goal UUID is missing from the navigation mapping")
        if "ros_goal_uuid" in correlation:
            declared[key] = correlation["ros_goal_uuid"]
    if "ros_goal_uuid" in correlation:
        value = correlation["ros_goal_uuid"]
        try:
            valid = _id(value) and UUID(value).int != 0
        except ValueError:
            valid = False
        _require(valid, "invalid mapped ROS goal UUID")
    for node in nodes:
        for key in node.keys() & declared.keys():
            if (key == "reference_point" and node.get("type") == "agent_call"
                    and node[key] == "MID-360/FAST-LIO IMU; no body-reference conversion"):
                continue  # The 619 host's original name for the radar IMU reference point.
            _require(_matches(node, **{key: declared[key]}), f"conflicting captured navigation {key}")


def _aligned_pose_time(capture, correlation, alignment, clock_id, start, stamp, end):
    ref = correlation["source_ref"]
    ros_clock = correlation.get("ros_clock_id")
    window = dict(source_clock_id=ros_clock, clock_id=clock_id, alignment=alignment, source_ref=ref)
    # Check the declared bracketing interval against the clock registration too.
    _convert_interval([_seconds_bounds(start)[0], _seconds_bounds(end)[1]], **window)
    lower, upper = _convert_interval(_seconds_bounds(stamp), **window)
    begin, finish = _convert_interval(capture["interval_s"], source_clock_id=capture["clock_id"],
                                      clock_id=clock_id, alignment=alignment, source_ref=ref, inner=True)
    _require(begin <= lower <= upper <= finish, "aligned ROS pose time is outside or uncertain within its TCP interval")


def _check_station_bounds(navigation, pose, errors, subject):
    distance, yaw = pose_errors(navigation["goal"], pose)
    _require(distance + errors[0] <= navigation["position_tolerance_m"]
             and min(pi, yaw + errors[1]) <= navigation["yaw_tolerance_rad"],
             f"{subject} exceeds station tolerance including frame alignment uncertainty")


def arrival(scope, capture, navigation, *, clock_id, alignment=None):
    """Return a measured-arrival row from an owner-bound TCP capture.

    The capture contains the exact pending scope, run-relative clock/interval,
    request, accepted event, terminal response and a correlation object. The
    correlation supplies trace IDs, source reference, registered station fields,
    the original ROS frame name and `ros_interval` (two ROS stamps bracketing
    this attempt in the PoseStamped clock). The owner supplies these bindings
    from the same run. By default the station, TCP packets and PoseStamped use
    one frame name. A separate owner alignment can register direct conversions
    for the original TCP frame/map, ROS frame/map and the original source clocks.
    The row represents navigation localization only. The caller applies its
    station tolerances and separately consumes stop, handoff and task evidence.
    """
    _require(isinstance(scope, dict) and {"run_id", "task_id"} <= scope.keys()
             and not scope.keys() & (_ROW_FIELDS | set(_STATION))
             and all(_id(k) and (type(v) is int and v >= 0 if k == "scene_version" else _id(v))
                     for k, v in scope.items()), "invalid pending navigation scope")
    _navigation(navigation)
    capture = _object(capture, "capture")
    captured_scope = _object(capture.get("scope"), "scope")
    _require(captured_scope.keys() == scope.keys() and _matches(captured_scope, **scope), "foreign navigation scope")
    correlation = _object(capture.get("correlation"), "correlation")
    _require(all(_id(correlation.get(k)) for k in _CORRELATION), "incomplete navigation correlation")
    station = {k: navigation[k] for k in _STATION}
    validate_alignment(alignment, clock_id=clock_id, frame_id=station["frame_id"], map_version=station["map_version"])
    raw_interval = capture.get("interval_s")
    _require(_vector(raw_interval, 2) and 0 <= raw_interval[0] < raw_interval[1], "invalid navigation clock or interval")
    bridge_frame, bridge_map = correlation.get("frame_id"), correlation.get("map_version")
    ros_frame = correlation["ros_frame_id"]
    ros_map = correlation.get("ros_map_version", bridge_map)
    target_frame_map = station["frame_id"], station["map_version"]
    bridge_conversion = (bridge_frame, bridge_map) != target_frame_map
    ros_conversion = (ros_frame, ros_map) != target_frame_map
    if alignment is None:
        _require(capture.get("clock_id") == clock_id and correlation.get("ros_clock_id", clock_id) == clock_id,
                 "invalid navigation clock or interval")
        _require(_matches(correlation, **station), "navigation station, frame, map or unit mismatch")
        _require(ros_frame == station["frame_id"], "ROS frame differs from the registered station frame")
        _require(ros_map == station["map_version"], "ROS map differs from the registered station map")
    _require(_matches(correlation, **{k: station[k] for k in ("station_id", "unit", "angle_unit")})
             and all(map(_id, (bridge_frame, bridge_map, ros_map))), "navigation station, frame, map or unit mismatch")
    aligned = (bridge_conversion or ros_conversion or capture.get("clock_id") != clock_id
               or "ros_clock_id" in correlation)
    _require(correlation.get("reference_point", None if aligned else "radar_imu") == "radar_imu",
             "navigation reference point is not the registered radar IMU")
    ref = correlation["source_ref"]
    interval = _convert_interval(raw_interval, source_clock_id=capture.get("clock_id"), clock_id=clock_id,
                                 alignment=alignment, source_ref=ref)
    transport = dict(protocol=_PROTOCOL, request_id=correlation["request_id"],
                     coordinate_frame=bridge_frame, client_connection_id=correlation["client_connection_id"])
    request = _object(capture.get("request"), "request")
    accepted = _object(capture.get("accepted"), "acceptance")
    response = _object(capture.get("response"), "response")
    goal = _request_goal(request, transport, correlation)
    _require(_matches(accepted, **transport, type="goal_accepted")
             and _matches(response, **transport, type="result"),
             "navigation acceptance and response do not match the request and connection")
    acknowledgement = _object(accepted.get("data", {}), "acceptance data")
    _require(all(node.get("accepted", True) is True for node in (accepted, acknowledgement)),
             "navigation acceptance is contradicted by rejection")
    if "utc" in accepted or "utc" in response:
        _require(_packet_time(accepted) < _packet_time(response), "navigation acceptance follows its response")

    target = {k: goal.get(f"g_{k}") for k in ("x", "y", "yaw")}
    _require(all(map(_number, target.values())) and abs(target["yaw"]) <= pi
             and all(_number(goal[k]) and goal[k] == 0 for k in ("g_z", "g_roll", "g_pitch") if k in goal),
             "request goal differs from the registered station")
    if bridge_conversion:
        target, target_bounds = _transform_pose(target, source_frame=bridge_frame, source_map=bridge_map,
                                                target=station, interval=interval, alignment=alignment, source_ref=ref)
        # Permit only floating-point round-off from the directed transform.
        _require(all(error <= 1e-8 for error in pose_errors(navigation["goal"], target)),
                 "aligned request goal differs from the registered station")
        _check_station_bounds(navigation, target, target_bounds, "aligned request goal")
    else:
        _require(pose_errors(navigation["goal"], target) == (0, 0), "request goal differs from the registered station")
    data = _object(response.get("data"), "result envelope")
    result = _object(data.get("result"), "result data")
    _require(_matches(data, ros_goal_status=4, server_reported_arrival=True)
             and _matches(result, success=True, reason="arrived"), "navigation result does not confirm arrival")

    stamped = _object(result.get("final_pose"), "measured PoseStamped")
    header = _object(stamped.get("header"), "PoseStamped header")
    _require(_matches(header, frame_id=correlation["ros_frame_id"]), "navigation final pose is in an unbound ROS frame")
    # The existing G1 decoder expects a literal map name. The captured ROS
    # frame was checked above. Adapt the name on this validation copy only.
    try:
        _, coords = _pose(dict(stamped, header=dict(header, frame_id="map")))
        stamp = _ns(header["stamp"])
        ros_interval = correlation.get("ros_interval")
        _require(isinstance(ros_interval, list) and len(ros_interval) == 2, "missing ROS capture interval")
        start, end = map(_ns, ros_interval)
    except ValueError as error:
        raise ValueError(f"invalid measured navigation pose or ROS capture interval: {error}") from None
    _require(0 < start < end and start <= stamp <= end, "measured navigation pose is outside its ROS capture interval")
    if aligned:
        _aligned_pose_time(capture, correlation, alignment, clock_id, start, stamp, end)
    _check_metadata((request, goal, accepted, acknowledgement, response, data, result), correlation)
    _check_metadata((stamped, header, stamped["pose"]), dict(correlation, frame_id=ros_frame, map_version=ros_map))
    measured = dict(zip(("x", "y", "yaw"), coords))
    if ros_conversion:
        measured, pose_bounds = _transform_pose(measured, source_frame=ros_frame, source_map=ros_map,
                                                target=station, interval=interval, alignment=alignment, source_ref=ref)
        _check_station_bounds(navigation, measured, pose_bounds, "aligned measured pose")
    else:
        pose_errors(navigation["goal"], measured)
    return dict(scope, kind="arrived", **station, source_ref=ref, interval_s=interval,
                status="completed", verified=True, measured=True, final_pose=measured)
