"""Synthetic V4 receipts plus the optional, unchanged 619 historical package."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scene_memory.open_arrival import assess_arrival


def bind_observation(evidence):
    raw = (json.dumps(evidence["observation"], ensure_ascii=False, indent=2) + "\n").encode()
    evidence["verdict"]["evidence"][0]["metadata"]["sha256"] = sha256(raw).hexdigest()


def arrival_fixture():
    scope = dict(anchor_id=271, region="region_declared_scope", request_id="request-1",
                 command_id="session-1:node_001", v4_session="session-1", scene_sha256="a" * 64,
                 coordinate_frame="d3_619_slam_world_x_forward_y_left_z_up_m",
                 graph_hash="b" * 64, map_version="c" * 64)
    common = dict(command_id=scope["command_id"], node_id="node_001",
                  task_id=scope["v4_session"], scene_sha256=scope["scene_sha256"])
    receipt = dict(common, request_id=scope["request_id"])
    frame = dict(request_id=scope["request_id"], coordinate_frame=scope["coordinate_frame"])
    task = dict(frame, type="dispatch_reserved", data=dict(
        target_element_id=271, source_action_id=scope["command_id"],
        goal=dict(g_x=1., g_y=2., g_yaw=0., g_z=0., g_roll=0., g_pitch=0., pos_tol=.05, yaw_tol=.17)))
    sent = dict(receipt, approved_pose_xy_yaw=[1., 2., 0.])
    pose = dict(header=dict(stamp=dict(sec=102, nanosec=123), frame_id="scene"),
                pose=dict(position=dict(x=1.02, y=2., z=0.), orientation=dict(x=0., y=0., z=0., w=1.)))
    result = dict(success=True, final_pose=pose, reason="arrived", internal_error=.02)
    feedback = dict(frame, protocol="nebula.navigation.tcp.v1", type="result",
                    data=dict(ros_goal_status=4, server_reported_arrival=True, result=result))
    terminal = dict(receipt, status="succeeded", transport_feedback=feedback, g1_classification=dict(
        event="result", request_id=scope["request_id"], terminal=True, success=True, ros_goal_status=4,
        reason="arrived", code="arrived"))
    dispatch = dict(command_id=scope["command_id"], feedback=[deepcopy(terminal)], status="succeeded",
                    source="synthetic_executor", mode="simulated", submit_invoked=True,
                    action_started_at=100., action_finished_at=103., physical_stop_confirmed=True)
    observation = dict(receipt, source="operator_post_action_observation", observation_id="obs-1",
                       synthetic=True, independent_of_executor=True, observed_at=104.,
                       robot_region_id=scope["region"], near_object_ids=[271], standstill=True,
                       stop_move_confirmed=True, balance_stand_confirmed=True, pose_frame_id="scene",
                       **{key: scope[key] for key in ("coordinate_frame", "graph_hash", "map_version")})
    ref = dict(uri="nodes/node_001/observation.json", media_type="application/json",
               metadata=dict(command_id=scope["command_id"]))
    verdict = dict(subject="node_001", related_call_id=scope["command_id"], conclusion="success",
                   reason="post-action region/object observation matches", failure_type=None, evidence=[ref])
    evidence = dict(task=task, sent=sent, terminal=terminal, dispatch=dispatch,
                    observation=observation, verdict=verdict)
    bind_observation(evidence)
    return scope, evidence


def test_confirm_only_observed_arrival():
    scope, evidence = arrival_fixture()
    original = deepcopy(evidence)
    outcome = assess_arrival(dict(scope, extra_key="allowed"), evidence)
    assert outcome["status"] == "confirmed" and outcome["issues"] == []
    assert outcome["position_error_m"] == pytest.approx(.02)
    assert outcome["synthetic"] is True and outcome["allows_motion"] is False
    assert original == evidence


@pytest.mark.parametrize("field,value", [
    ("robot_region_id", None), ("robot_region_id", "other"), ("near_object_ids", [270]),
    ("near_object_ids", [271, True]), ("independent_of_executor", 1), ("source", "synthetic_executor"),
    ("standstill", None), ("stop_move_confirmed", 1), ("balance_stand_confirmed", False),
    ("observed_at", 102.), ("observed_at", 403.01), ("pose_frame_id", "base"),
])
def test_verdict_success_does_not_replace_independent_observation(field, value):
    scope, evidence = arrival_fixture()
    evidence["observation"][field] = value
    bind_observation(evidence)
    assert assess_arrival(scope, evidence)["status"] == "uncertain"


def test_digest_binds_all_observation_fields():
    scope, evidence = arrival_fixture()
    evidence["observation"]["observation_id"] = "replaced"
    assert "observation_digest_mismatch" in assess_arrival(scope, evidence)["issues"]


@pytest.mark.parametrize("key,value", [
    ("pos_tol", 0), ("yaw_tol", True), ("yaw_tol", 360), ("g_x", 1.02), ("g_yaw", False), ("g_pitch", .1),
])
def test_original_plan_must_match_approved_target_and_valid_tolerances(key, value):
    scope, evidence = arrival_fixture()
    evidence["task"]["data"]["goal"][key] = value
    assert assess_arrival(scope, evidence)["status"] == "uncertain"


@pytest.mark.parametrize("field", ["position_unit", "angle_unit", "request_id", "map_version", "reference_point"])
def test_disallow_nested_metadata_conflicts(field):
    scope, evidence = arrival_fixture()
    evidence["terminal"]["transport_feedback"]["data"]["result"]["final_pose"][field] = "conflict"
    evidence["dispatch"]["feedback"] = [deepcopy(evidence["terminal"])]
    with pytest.raises(ValueError, match=field):
        assess_arrival(scope, evidence)


@pytest.mark.parametrize("change,problem", [
    ("stamp", "final_pose_time_unbound"), ("quaternion", "measured_final_pose_invalid"),
    ("position", "position_out_of_tolerance"), ("yaw", "yaw_out_of_tolerance"),
    ("dispatch", "controller_terminal_unconfirmed"), ("stop", "physical_stop_unconfirmed"),
])
def test_terminal_confirmation_requirements(change, problem):
    scope, evidence = arrival_fixture()
    stamped = evidence["terminal"]["transport_feedback"]["data"]["result"]["final_pose"]
    if change == "stamp":
        stamped["header"]["stamp"]["sec"] = 95
    elif change == "quaternion":
        stamped["pose"]["orientation"]["w"] = 0
    elif change == "position":
        stamped["pose"]["position"]["x"] = 1.1
    elif change == "yaw":
        stamped["pose"]["orientation"].update(z=.6, w=.8)
    elif change == "stop":
        evidence["dispatch"]["physical_stop_confirmed"] = False
    evidence["dispatch"]["feedback"] = [] if change == "dispatch" else [deepcopy(evidence["terminal"])]
    assert problem in assess_arrival(scope, evidence)["issues"]


def test_nonfinite_measurement_is_invalid():
    scope, evidence = arrival_fixture()
    evidence["task"]["data"]["goal"]["pos_tol"] = float("inf")
    with pytest.raises(ValueError):
        assess_arrival(scope, evidence)


@pytest.mark.parametrize("field", ["task", "sent", "terminal", "dispatch", "observation", "verdict"])
def test_missing_record_remains_uncertain(field):
    scope, evidence = arrival_fixture()
    del evidence[field]
    assert assess_arrival(scope, evidence)["status"] == "uncertain"


@pytest.mark.parametrize("key", ["request_id", "command_id", "scene_sha256", "v4_session",
                                  "graph_hash", "coordinate_frame", "map_version", "anchor_id"])
def test_reject_other_scope(key):
    scope, evidence = arrival_fixture()
    scope[key] = 272 if key == "anchor_id" else "different"
    with pytest.raises(ValueError):
        assess_arrival(scope, evidence)


def test_received_271():
    from scripts.audit_619_hume_271 import NAV, NODE, PACKAGE, UI, digest, load

    archive = Path(__file__).resolve().parents[1] / "artifacts/2026-12-12_619_v5/received" / (PACKAGE + ".zip")
    if not archive.exists():
        pytest.skip("historical 619 package unavailable")
    files, _ = load(archive)
    evidence = {key: json.loads(files[NODE + key + ".json"])
                for key in ("sent", "terminal", "dispatch_record", "observation", "verdict")}
    evidence["dispatch"] = evidence.pop("dispatch_record")
    evidence["task"] = json.loads(files[NAV + "task.json"])
    sent = evidence["sent"]
    scope = dict(anchor_id=271, region="region_declared_scope", request_id=sent["request_id"],
                 command_id=sent["command_id"], v4_session=sent["task_id"], scene_sha256=sent["scene_sha256"],
                 coordinate_frame=evidence["task"]["coordinate_frame"],
                 graph_hash=digest(files[UI + "scene/scene_graph.json"]),
                 map_version=digest(files["03_navigation/map.npz"]))
    outcome = assess_arrival(scope, evidence)
    assert outcome["status"] == "uncertain" and outcome["reason"] == "observed_region_missing"
    assert {"observed_near_object_ids_missing", "position_out_of_tolerance",
            "physical_stop_unconfirmed"} <= set(outcome["issues"])
    assert "observation_digest_mismatch" not in outcome["issues"]
    assert outcome["position_error_m"] == pytest.approx(.088207148)
    assert outcome["yaw_error_rad"] == pytest.approx(.099117657)
