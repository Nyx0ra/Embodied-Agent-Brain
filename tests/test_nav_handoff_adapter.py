"""Synthetic host captures of the bridge envelope; no site tolerance or hardware claims."""
import asyncio
from copy import deepcopy
from dataclasses import asdict, replace
from math import pi, sqrt
from types import SimpleNamespace

import pytest
from primitive_vla.contracts import Domain, Record
from primitive_vla.memory import Memory
from primitive_vla.tools.contracts import CallContext

from scene_memory.brain_skills import ReviewHandoffTool
from scene_memory.handoff_review import HandoffProfile, HandoffScope
from scene_memory.nav_handoff_adapter import (
    NavigationCorrelation, write_handoff_confirmation, write_navigation_snapshot,
)


@pytest.fixture
def host(tmp_path):
    memory = Memory(tmp_path)
    session_id = "session"
    scope = HandoffScope("task", "navigation", "92a27b1c-d693-483d-b5bc-a92fbfd225dc",
                         "table-profile", "s1")
    profile = HandoffProfile(scope.profile_id, "map", "map-v", "radar_imu", 0.1, 0.1,
                             "example-hand", "standing", "empty")
    agent = SimpleNamespace(memory=memory, sessions={session_id: SimpleNamespace(task_id="task")})
    gate = ReviewHandoffTool(agent, profiles={profile.profile_id: profile})
    ctx = CallContext("review", session_id, "task", "g1", asyncio.Event(), None)
    for kind, status, stamp in (("tool_started", "running", 1.), ("tool_finished", "completed", 2.)):
        memory.write(Record(session_id, "task", "execution.g1.navigate_to_station", Domain.EXECUTION,
                            kind, status, {}, call_id=scope.navigation_call_id, timestamp=stamp))
    correlation = NavigationCorrelation(scope.navigation_call_id, "task-action", "request",
                                        scope.navigation_goal_id, "capture/action-mapping")
    request = dict(type="navigate", request_id="request", source_action_id="task-action",
                   coordinate_frame="map", goal=dict(g_x=-2.60, g_y=0.20, g_yaw=pi/2,
                                                     pos_tol=99, yaw_tol=3))
    result = dict(success=True, reason="arrived", elapsed=45.2,
                  final_pose=dict(header=dict(frame_id="map", stamp=dict(sec=30, nanosec=7)),
                                  pose=dict(position=dict(x=-2.680, y=.239, z=0),
                                            orientation=dict(x=0, y=0, z=sqrt(.5), w=sqrt(.5)))))
    response = dict(type="result", request_id="request", data=dict(ros_goal_status=4, result=result))
    args = dict(session_id=session_id, scope=scope, map_version="map-v", correlation=correlation,
                request=request, response=response)
    return SimpleNamespace(memory=memory, session_id=session_id, scope=scope, profile=profile,
                           gate=gate, ctx=ctx, args=args, result=result)


def review(host, scope=None, purpose="current_release"):
    chosen = scope or host.scope
    args = asdict(chosen)
    del args["task_id"]
    args.update(mode="navigation_handoff", purpose=purpose)
    return asyncio.run(host.gate.execute(args, host.ctx)).payload


def confirm(host, *, scope=None, origin="human", aligned=False, alignment_ros_stamp=None):
    for check, value in dict(standstill=True, control_released=True, handoff_accepted=True,
                             manually_aligned=aligned, end_effector="example-hand", posture="standing",
                             load="empty").items():
        write_handoff_confirmation(
            host.memory, session_id=host.session_id, scope=scope or host.scope, check=check, value=value,
            origin=origin if check in ("standstill", "handoff_accepted") else "system",
            source_ref="signoff/" + check,
            alignment_ros_stamp=alignment_ros_stamp if check == "manually_aligned" else None,
        )


@pytest.mark.parametrize(("origin", "aligned", "assistance"), [
    ("human", False, "human_confirmed"), ("system", False, "autonomous"), ("human", True, "manual_align"),
])
def test_arrival_requires_independent_receipts(host, origin, aligned, assistance):
    assert write_navigation_snapshot(host.memory, **host.args) == 1
    assert review(host)["status"] == "unknown"
    confirm(host, origin=origin, aligned=aligned, alignment_ros_stamp={"sec": 29, "nanosec": 8} if aligned else None)
    r = review(host)
    assert (r["status"], r["assistance"], r["current_release_eligible"]) == ("supported", assistance, True)
    assert r["position_error_m"] == pytest.approx(.089, abs=.0001)
    assert r["yaw_error_rad"] == pytest.approx(0)
    (declaration,) = host.memory.search(filters={"event_type": "handoff_snapshot"})
    trace = declaration.payload["capture"]
    assert trace["response"] == host.args["response"] and trace["request"] == host.args["request"]
    assert trace["response"]["data"]["result"]["final_pose"]["header"]["stamp"] == {"sec": 30, "nanosec": 7}
    assert trace["correlation"] == asdict(host.args["correlation"])


@pytest.mark.parametrize("change", ["missing_orientation", "short_xy", "zero_norm", "unknown_frame",
                                    "missing_stamp", "bool_coordinate", "failed_result", "aborted_ros"])
def test_incomplete_pose_or_failed_navigation_never_releases(host, change):
    stamped = host.result["final_pose"]
    if change == "missing_orientation":
        del stamped["pose"]["orientation"]
    elif change == "short_xy":
        host.result["final_pose"] = [-2.680, .239]  # 11/26 simplified form; no terminal yaw
    elif change == "zero_norm":
        stamped["pose"]["orientation"] = dict(x=0, y=0, z=0, w=0)
    elif change == "unknown_frame":
        stamped["header"]["frame_id"] = "odom"
    elif change == "missing_stamp":
        del stamped["header"]["stamp"]
    elif change == "bool_coordinate":
        stamped["pose"]["position"]["x"] = True
    elif change == "failed_result":
        host.result["success"] = False
    else:
        host.args["response"]["data"]["ros_goal_status"] = 6
    write_navigation_snapshot(host.memory, **host.args)
    confirm(host)
    assert review(host)["status"] == "unknown"


@pytest.mark.parametrize("field", ["xy", "yaw"])
def test_operator_tolerances_are_independent_of_navigation_request(host, field):
    pose = host.result["final_pose"]["pose"]
    if field == "xy":
        pose["position"]["x"] = -2.9
    else:
        pose["orientation"] = dict(x=0, y=0, z=0, w=2)
    write_navigation_snapshot(host.memory, **host.args)
    confirm(host)
    r = review(host)
    assert (r["status"], r["current_release_eligible"]) == ("not_met", False)


def test_late_snapshot_retry_and_partial_publication(host, monkeypatch):
    write_navigation_snapshot(host.memory, **host.args)
    scope2 = replace(host.scope, snapshot_id="s2")
    args2 = host.args | {"scope": scope2}
    original_write = host.memory.write

    def interrupt_after_declaration(record):
        if record.event_type == "handoff_evidence":
            raise OSError("interrupted write")
        return original_write(record)

    with monkeypatch.context() as m:
        m.setattr(host.memory, "write", interrupt_after_declaration)
        with pytest.raises(OSError):
            write_navigation_snapshot(host.memory, **args2)
    assert not review(host, scope2)["current_release_eligible"]
    assert write_navigation_snapshot(host.memory, **args2) == 2
    confirm(host, scope=scope2)
    assert review(host, scope2)["current_release_eligible"]
    assert write_navigation_snapshot(host.memory, **host.args) == 1
    confirm(host)
    assert not review(host)["current_release_eligible"]
    assert review(host, purpose="historical_audit")["status"] == "supported"
    assert review(host, scope2)["current_release_eligible"]
    assert len(host.memory.search(filters={"event_type": "handoff_snapshot"})) == 2


def test_conflicting_terminal_revokes_previously_supported_snapshot(host):
    write_navigation_snapshot(host.memory, **host.args)
    confirm(host)
    assert review(host)["current_release_eligible"]
    changed = deepcopy(host.args["response"])
    changed["data"]["result"]["success"] = False
    with pytest.raises(ValueError, match="conflicting packet"):
        write_navigation_snapshot(host.memory, **(host.args | {"response": changed}))
    assert review(host)["status"] == "unknown"
    write_navigation_snapshot(host.memory, **host.args)
    assert not review(host)["current_release_eligible"]
    with pytest.raises(ValueError, match="invalidated"):
        write_navigation_snapshot(host.memory, **(host.args | {"scope": replace(host.scope, snapshot_id="renewed")}))


def test_mismatched_identity_rejected_and_subsequent_execution_invalidates_receipts(host):
    changed = deepcopy(host.args["response"])
    changed["request_id"] = "other"
    with pytest.raises(ValueError, match="identities"):
        write_navigation_snapshot(host.memory, **(host.args | {"response": changed}))
    assert not host.memory.search(filters={"event_type": "handoff_snapshot"})
    write_navigation_snapshot(host.memory, **host.args)
    host.memory.write(Record(host.session_id, host.scope.task_id, "exec", Domain.EXECUTION, "tool_started",
                             "running", {}, call_id="next"))
    with pytest.raises(ValueError, match="superseded"):
        confirm(host)
    assert not review(host)["current_release_eligible"]


@pytest.mark.parametrize("alignment_ros_stamp", [None, {"sec": 30, "nanosec": 7}, {"sec": 31, "nanosec": 0}])
def test_movement_requires_a_newer_source_pose_across_snapshots(host, alignment_ros_stamp):
    write_navigation_snapshot(host.memory, **host.args)
    second = replace(host.scope, snapshot_id="next")
    write_navigation_snapshot(host.memory, **(host.args | {"scope": second}))
    confirm(host, scope=second)
    assert review(host, second)["current_release_eligible"]
    # Delayed human receipt references the older snapshot of this same navigation call.
    confirm(host, aligned=True, alignment_ros_stamp=alignment_ros_stamp)
    assert not review(host, second)["current_release_eligible"]
    with pytest.raises(ValueError, match="invalidated"):
        write_navigation_snapshot(host.memory, **(host.args | {"scope": replace(host.scope, snapshot_id="third")}))


@pytest.mark.parametrize("alter", ["request", "response"])
def test_cannot_replace_same_id_packets_already_captured_by_native_tool(host, alter):
    scope = replace(host.scope, navigation_call_id="captured")
    args = host.args | {"scope": scope, "correlation": replace(host.args["correlation"], navigation_call_id="captured")}
    native = "execution.g1.navigate_to_station"
    host.memory.write(Record(host.session_id, scope.task_id, native, Domain.EXECUTION, "tool_started", "running",
                             {"arguments": args["request"]}, call_id="captured", timestamp=3))
    host.memory.write(Record(host.session_id, scope.task_id, native, Domain.EXECUTION, "tool_finished", "completed",
                             {"result": {"payload": args["response"]}}, call_id="captured", timestamp=4))
    substituted = deepcopy(args)
    if alter == "request":
        substituted["request"]["goal"]["g_x"] = 0
    else:
        substituted["response"]["data"]["result"]["final_pose"]["pose"]["position"]["x"] = 0
    with pytest.raises(ValueError, match="differs from native"):
        write_navigation_snapshot(host.memory, **substituted)
    assert not host.memory.search(filters={"event_type": "handoff_snapshot"})
    assert write_navigation_snapshot(host.memory, **args) == 1


@pytest.mark.parametrize(("path", "key", "bad", "agreed"), [
    (("request",), "position_unit", "cm", "m"),
    (("request", "goal"), "angle_unit", "deg", "rad"),
    (("response", "data", "result"), "reference_point", "base_link", "radar_imu"),
    (("response", "data", "result", "final_pose"), "map_version", "another-map", "map-v"),
])
def test_explicit_navigation_metadata_must_match_host_contract(host, path, key, bad, agreed):
    node = host.args
    for name in path:
        node = node[name]
    node[key] = bad
    with pytest.raises(ValueError, match=key):
        write_navigation_snapshot(host.memory, **host.args)
    assert not host.memory.search(filters={"event_type": "handoff_snapshot"})
    node[key] = agreed
    assert write_navigation_snapshot(host.memory, **host.args) == 1
    confirm(host)
    assert review(host)["current_release_eligible"]
