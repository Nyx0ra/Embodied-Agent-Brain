"""Analytic pinhole fixture, no field calibration or robot."""
import json
from math import pi, sin

import numpy as np
import pytest

from scene_memory.v6_desk_geometry import measure_desk
from scene_memory.v6_stage_guard import fields
from scripts.fixture_619_joint import placement_policy


@pytest.fixture
def inputs():
    policy = placement_policy()
    req = dict(task_id="t", call_id="t.007", scene_version=2, after_call="t.005")
    packet = dict(run_id="r", request=dict(req, kind="observe", subgoal_id="stage", execution_authorized=False,
                                         fields=[*fields("stage", "observe"), "blue_bound", "white_bound",
                                                 "current_id", "center", "white_unchanged"]))
    cal = dict(id="cal", camera_id="cam", frame_id=policy["frame_id"], verified=True, rectified=True,
               unit="m", angle_unit="rad", direction="camera_to_desk", shape=[32, 40],
               intrinsics=[100., 100., 0., 0.], rotation=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
               translation_m=[0., .30, 1.1], translation_error_m=.001, rotation_error_rad=0.,
               depth_error_m=.001, ray_error=.001, min_samples=1, max_skew_s=.01)
    survey = dict(source_ref="survey", frame_id=policy["frame_id"], frame_ref="img", unit="m",
                  calibration_id="cal", bounds_m=[-.5, -.5, .5, .5], distance_error_m=.001,
                  target_error_m=.001, full_zone_visible=True, complete_height_coverage=True,
                  obstacles_m=[[.18, -.01, .2, .01]])
    view = dict(req, run_id="r", camera_id="cam", clock_id="clock", frame_ref="img", calibration_id="cal",
                registration_ref="registration", registered=True, depth_ref="d",
                depth_kind="optical_axis_z_mm", settle=dict(upper_s=2., clock_id="clock", source_ref="stop",
                                                          verified=True, run_id="r", task_id="t", box_call_id="t.005"),
                depth_s=[3., 3.001], rgb_s=[3.002, 3.003], survey=survey,
                depth_mm=np.full((32, 40), 1000, np.uint16), source=np.ones((32, 40), np.uint8),
                excluded=np.zeros((32, 40), bool), instances=[])
    for color, x, y in (("blue", 23, 18), ("white", 35, 10)):
        mask = np.zeros((32, 40), bool)
        mask[y, x] = True
        view["instances"].append(dict(color=color, id=color+"-1", identity_ref=color+"-identity",
                                      identity_confirmed=True, occluded=False, frame_ref="img", mask_ref=color+"-mask",
                                      anchor_ref=color+"-axis", anchor_mask=mask, axis_offset_bound_m=.001,
                                      anchor_kind="instance_axis", unit="m", angle_unit="rad",
                                      yaw_frame_id=policy["frame_id"],
                                      yaw_rad=0., yaw_error_rad=.01, exterior_radius_m=.04))
    return packet, view, cal, policy


def test_stage_measurements_and_schema(inputs):
    result = measure_desk(*inputs)
    assert result["status"] == "ready"
    facts = result["facts"]
    blue, white = facts["cups"]
    assert blue["xy_m"] == pytest.approx([.23, .12])
    assert white["xy_m"] == pytest.approx([.35, .20])
    assert facts["clearance_m"] == pytest.approx(.14)
    assert not {"receiver_accepted", "returned_to_desk", "settled_at_desk", "center",
                "white_unchanged", "cable_in_zone"} & set(facts)
    json.dumps(result, allow_nan=False)


def test_recover_after_missing_007_with_new_geometry_and_three_records(inputs):
    pytest.importorskip("sgtp.v6.long_task.host")
    from pathlib import Path
    from scene_memory.v6_desk_return import bind_return
    from scene_memory.v6_exchange import V6Exchange
    from scene_memory.v6_joint import EvidenceTaskRun
    from scene_memory.v6_observation import observation_needs
    from scripts.fixture_619_joint import reply_for, desk_measurement
    from scripts.review_619_v6_restore import inputs as read_bundle, _pairs, checkout

    root = Path(__file__).resolve().parents[1] / "data"
    bundle = root / "restore.zip"
    archive = root / "rehearsal.zip"
    if not bundle.exists() or not archive.exists():
        pytest.skip("optional original and restore packages unavailable")
    checkout()
    plan, box, post, _ = read_bundle(bundle.read_bytes(), archive.read_bytes())
    _, view, cal, policy = inputs
    port = V6Exchange(EvidenceTaskRun.from_native(plan, box, placement_policy=policy))

    def accept(packet, response):
        port.accept(dict(protocol=packet["protocol"], run_id=packet["run_id"], reply=response))

    original = port.next()
    accept(original, list(_pairs(post["state"]["log"]))[-1][1])
    retry = port.next()
    req = retry["request"]
    assert req["kind"] == "observe" and req["attempt"] == 2
    view.update(run_id=port.run_id, **{k: req[k] for k in ("task_id", "call_id", "scene_version", "after_call")})
    scope = dict(task_id=req["task_id"], run_id=port.run_id, box_call_id=req["after_call"], clock_id="clock")
    view["settle"].update(scope)
    records = {key: dict(scope, kind=key, value=True, verified=True, source_ref=ref,
                         desk_id="desk", interval_s=[end-.1, end])
               for key, ref, end in (("receiver_accepted", "control", 1.),
                                     ("returned_to_desk", "nav", 1.5), ("settled_at_desk", "stop", 2.))}
    geometry = measure_desk(retry, view, cal, policy)
    receipts = bind_return(retry, view, records, desk_id="desk")
    assert geometry["status"] == receipts["status"] == "ready"
    facts = dict(**geometry["facts"], **receipts["facts"], center="free", cable_in_zone=False,
                 white_unchanged=True)
    assert set(facts) == set(req["fields"])
    response = reply_for(req, facts, observation_needs(port)["minimum_frame_seq"])
    response["frame_id"] = view["frame_ref"]
    saved = port.checkpoint()
    port = V6Exchange.resume(plan, saved, run_id=port.run_id, latest_sha256=saved["sha256"])
    accept(retry, response)
    preview = port.next()
    assert preview["request"]["call_id"].endswith(".009") and preview["request"]["skill"] == "stage_blue"
    assert observation_needs(port) is None
    accept(preview, reply_for(preview["request"], dict(status="completed", stopped=True, returned=True), 7))
    verify = port.next()
    assert verify["request"]["after_call"] == preview["request"]["call_id"]
    assert observation_needs(port)["request"]["kind"] == "verify_effect"
    terminal = dict(desk_measurement(placed=True), blue_centered=True, orientation_ok=True,
                    grip_space=True, white_unchanged=True, current_id="white-1", moved_object_ids=["blue-1"])
    accept(verify, reply_for(verify["request"], terminal, 7))
    assert port.next()["request"]["kind"] == "simulation_complete"
    assert port.run.state["actions_verified"] == [*box["state"]["actions_verified"], preview["request"]["call_id"]]


def test_wire(inputs):
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory.v6_exchange import _FACTS, _check
    for key, value in measure_desk(*inputs)["facts"].items():
        _check(_FACTS[key], value)


def test_error_budget(inputs):
    inputs[2]["rotation_error_rad"] = .002
    white = measure_desk(*inputs)["facts"]["cups"][1]
    norm = (1 + .35**2 + .10**2)**.5
    assert white["xy_error_m"] == pytest.approx(.002 + .001 * norm + .001001 + 2*norm*sin(.001))


@pytest.mark.parametrize("owner,key,value", [
    ("view", "run_id", "another"), ("view", "after_call", "t.004"), ("view", "registered", False),
    ("settle", "upper_s", 3.), ("view", "rgb_s", [4., 4.02]), ("view", "frame_ref", "sim-001"),
    ("settle", "box_call_id", "t.004"), ("settle", "clock_id", "other"), ("settle", "run_id", "other"),
    ("white", "anchor_kind", "bbox"), ("white", "mask_ref", "blue-mask"),
    ("cal", "rotation", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]), ("cal", "direction", "desk_to_camera"),
    ("cal", "depth_error_m", float("nan")), ("cal", "angle_unit", "degrees"),
    ("cal", "rotation_error_rad", pi+1), ("survey", "frame_ref", "another"),
    ("survey", "obstacles_m", [[.05, -.02, .15, .10]]), ("white", "id", "replacement"),
    ("white", "frame_ref", "another"), ("white", "anchor_mask", [35, 10, 36, 11])])
def test_conflict(inputs, owner, key, value):
    _, view, cal, _ = inputs
    dict(view=view, cal=cal, survey=view["survey"], white=view["instances"][1],
         settle=view["settle"])[owner][key] = value
    result = measure_desk(*inputs)
    assert result["status"] == "conflict" and not result["facts"]


@pytest.mark.parametrize("change", ["source", "excluded", "far", "coverage", "occlusion", "zone",
                                     "overlap_bound", "identity", "sample", "bounds"])
def test_no_positive_geometry_without_evidence(inputs, change):
    _, view, cal, _ = inputs
    survey = view["survey"]
    if change == "source":
        view["source"][10, 35] = 2
    elif change == "excluded":
        view["excluded"][10, 35] = True
    elif change == "far":
        view["depth_mm"][10, 35] = 3300
    elif change == "coverage":
        del survey["complete_height_coverage"]
    elif change == "occlusion":
        view["instances"][0]["occluded"] = True
    elif change == "zone":
        survey["full_zone_visible"] = False
    elif change == "overlap_bound":
        survey["obstacles_m"][0][0] = .10
    elif change == "identity":
        del view["instances"][1]["identity_ref"]
    elif change == "sample":
        cal["min_samples"] = 2
    elif change == "bounds":
        survey["bounds_m"][0] = -.09
    result = measure_desk(*inputs)
    assert result["status"] == "unknown" and not result["facts"]


def test_overlapping_anchors(inputs):
    first, second = inputs[1]["instances"]
    second["anchor_mask"] |= first["anchor_mask"]
    assert measure_desk(*inputs)["conflicts"] == ["ambiguous_instance_binding"]


def test_unobserved_surround_is_not_a_known_obstacle(inputs):
    inputs[1]["survey"]["bounds_m"] = [-.13, -.13, .13, .13]
    inputs[3]["grasp_clearance_m"] = .12
    result = measure_desk(*inputs)
    assert result["missing"] == ["target_clearance"] and result["status"] == "unknown"
