"""Offline navigation packets shaped like the 619 TCP bridge capture."""
from copy import deepcopy
from math import cos, sin

import pytest

from scene_memory.v6_navigation import arrival


def capture_case(scope=None):
    if scope is None:
        scope = dict(run_id="offline-run", task_id="task", call_id="skill-7", skill="move_box",
                     subgoal_id="box", scene_version=1, target="box-3")
    station = dict(station_id="workstation", frame_id="site-map", map_version="m7", unit="m", angle_unit="rad")
    nav = dict(station, goal=dict(x=1., y=2., yaw=.2), position_tolerance_m=.05, yaw_tolerance_rad=.05)
    ids = dict(request_id="tcp-req-1", client_connection_id="conn-17")
    common = dict(ids, protocol="nebula.navigation.tcp.v1", coordinate_frame=station["frame_id"])
    correlation = dict(station, **ids, source_ref="host/capture-1", navigation_call_id="nav-7",
                       source_action_id="dispatch-7", ros_frame_id=station["frame_id"],
                       ros_interval=[dict(sec=100, nanosec=100), dict(sec=102, nanosec=100)])
    goal = dict(g_x=1., g_y=2., g_yaw=.2, g_z=0., g_roll=0., g_pitch=0., pos_tol=10.)
    request = dict(common, type="navigate", source_action_id=correlation["source_action_id"], goal=goal)
    accepted = dict(common, type="goal_accepted", utc="2026-12-11T08:09:39.881838+00:00", data={})
    stamped = dict(header=dict(frame_id=station["frame_id"], stamp=dict(sec=101, nanosec=100)),
                   pose=dict(position=dict(x=1.01, y=2.02, z=0.),
                             orientation=dict(x=0., y=0., z=sin(.11), w=cos(.11))))
    result = dict(success=True, reason="arrived", final_pose=stamped)
    response = dict(common, type="result", utc="2026-12-11T08:09:42.048453+00:00",
                    data=dict(ros_goal_status=4, server_reported_arrival=True, result=result))
    capture = dict(scope=dict(scope), clock_id="run-clock", interval_s=[2., 3.], correlation=correlation,
                   request=request, accepted=accepted, response=response)
    return scope, capture, nav


def test_pose_decodes_to_feedback_row_without_mutating_capture():
    scope, capture, nav = capture_case()
    original = deepcopy(capture)
    row = arrival(scope, capture, nav, clock_id="run-clock")
    assert all(row[key] == value for key, value in scope.items())
    assert row["final_pose"] == pytest.approx(dict(x=1.01, y=2.02, yaw=.22))
    assert row["source_ref"] == "host/capture-1" and row["measured"] is True
    assert capture == original


def test_original_send_log_and_return_to_desk_scope():
    scope, capture, nav = capture_case(dict(run_id="run", task_id="task", box_call_id="box-1", desk_id="desk-4"))
    request = capture["request"]
    request.update(type="agent_call", transport="tcp", goal16=request.pop("goal"),
                   reference_point="MID-360/FAST-LIO IMU; no body-reference conversion")
    del request["protocol"]
    row = arrival(scope, capture, nav, clock_id="run-clock")
    assert (row["box_call_id"], row["desk_id"], row["kind"]) == ("box-1", "desk-4", "arrived")


def test_measured_outside_tolerance_goes_to_feedback_as_a_failure():
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory.v6_feedback import _review, _validate

    scope, capture, nav = capture_case()
    capture["response"]["data"]["result"]["final_pose"]["pose"]["position"]["x"] = 2.
    row = arrival(scope, capture, nav, clock_id="run-clock")
    _validate(row, scope, ["arrived"], nav)
    result = _review(dict(records=[row], navigation=nav), ["arrived"])
    assert result["failures"] == [dict(kind="arrived", source_ref="host/capture-1", reason="outside_station_tolerance")]


@pytest.mark.parametrize(("path", "value", "error"), [
    (("scope", "scene_version"), True, "scope"),
    (("scope", "other"), "extra", "scope"),
    (("clock_id",), "stale-clock", "clock"),
    (("interval_s",), [2, 1], "interval"),
    (("request", "source_action_id"), "dispatch-8", "captured action"),
    (("request", "goal", "g_x"), 2., "registered station"),
    (("request", "goal", "g_yaw"), True, "registered station"),
    (("response", "request_id"), "other", "connection"),
    (("response", "client_connection_id"), "other", "connection"),
    (("response", "coordinate_frame"), "other", "connection"),
    (("accepted", "type"), "rejected", "connection"),
    (("accepted", "data", "accepted"), False, "rejection"),
    (("accepted", "utc"), "2026-12-11T08:09:43Z", "follows"),
    (("response", "data", "ros_goal_status"), 4., "confirm arrival"),
    (("response", "data", "result", "reason"), "aborted", "confirm arrival"),
    (("response", "data", "result", "final_pose"), [1., 2.], "PoseStamped"),
    (("response", "data", "result", "final_pose", "header", "frame_id"), "scene", "unbound ROS frame"),
    (("response", "data", "result", "final_pose", "header", "stamp"), dict(sec=99, nanosec=0), "outside"),
    (("response", "data", "result", "final_pose", "pose", "orientation"), {}, "invalid measured"),
    (("response", "data", "result", "final_pose", "pose", "position", "x"), float("inf"), "invalid measured"),
    (("response", "data", "result", "position_unit"), "cm", "position_unit"),
    (("response", "data", "result", "frame_id"), "odom", "frame_id"),
    (("response", "data", "result", "source_action_id"), "dispatch-8", "source_action_id"),
    (("correlation", "source_ref"), "", "incomplete"),
    (("correlation", "map_version"), "old-map", "map"),
    (("correlation", "station_id"), "other", "station"),
    (("correlation", "ros_frame_id"), "scene", "registered station frame"),
])
def test_foreign_or_incomplete_capture_is_refused(path, value, error):
    scope, capture, nav = capture_case()
    part = capture
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        arrival(scope, capture, nav, clock_id="run-clock")
