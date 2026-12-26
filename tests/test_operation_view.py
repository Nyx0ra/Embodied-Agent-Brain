"""Protocol checks with explicit example limits, never real 619 skill tolerances."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scene_memory.field_rack_review import review_rack_frame
from scene_memory.operation_view import review_operation_view, review_stationary_view
from scene_memory.topagent_skills import SHELF
from test_field_rack_review import camera_pair, fake, host_case, view
from test_topagent_observation_needs import frame, item, shelf_frame


BOWL = {"target_label": "bowl", "attributes": {"color": "pink"}}
CUP = {"target_label": "cup", "attributes": {"color": "blue"}}


def navigation(data):
    return dict(status="confirmed", arrival_verified=True, stop_verified=True,
                control_returned=True, execution_authorized=False, fresh_frame=True, request_id="nav-2",
                **{k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256")})


def limits(data, oid="cup", skill="retrieve_cup"):
    link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256",
                                  "evidence_ref", "receipt_sha256")}
    reading = dict(link, source_kind="rgbd", synthetic=False, object_id=oid, measurement_ref="review-3",
                   calibration_ref="cal-3", depth_m=.8, depth_error_m=.01, center_error_px=2.)
    return dict(skill=skill, target_label=data["objects"][oid]["noun"], source_id=data["source_id"],
                profile_ref="example-skill-v3", calibration_ref="cal-3", image_size=[640, 480],
                center_xyxy_px=[260, 180, 380, 300], depth_range_m=[.6, 1.], measurement=reading)


@pytest.fixture
def cup():
    return dict(frame(item("cup", "cup", color="blue", bbox_xyxy=[290, 200, 350, 280])),
                image_size=[640, 480])


def check(data, **options):
    args = dict(skill="retrieve_cup", target=CUP, navigation=navigation(data), envelope=limits(data))
    args.update(options)
    original = deepcopy((data, args))
    result = review_operation_view(data, **args)
    assert (data, args) == original
    assert all(result[k] is False for k in ("execution_authorized", "sent", "physical_result_verified",
                                            "allows_motion"))
    json.dumps(result, allow_nan=False)
    return result


def test_current_target_only_goes_to_host(cup):
    result = check(cup)
    assert result["status"] == "host_review" and result["visible"] is True
    assert result["within_envelope"] is True and result["target_id"] == "cup"
    assert result["center_offset_px"] == [0, 0]
    assert check(cup, envelope=None)["status"] == "needs_skill_evidence"


@pytest.mark.parametrize("skill,noun", [("move_slot", "cup"), ("move_box", "box"), ("stage_blue", "cup")])
def test_fixed_opening_checks_range_without_a_navigation_claim(cup, skill, noun):
    cup.update(robot_station="desk", timestamp_source="exposure", exposure_ns=180, clock_id="steady",
               after_call_id=None)
    cup["objects"]["cup"]["noun"] = noun
    profile = limits(cup, skill=skill)
    args = dict(skill=skill, object_id="cup", envelope=profile)
    result = review_stationary_view(cup, **args)
    assert result["status"] == "host_review" and result["station_id"] == "desk"
    assert "request_id" not in result and "navigation" not in result
    assert not result["allows_motion"] and not result["execution_authorized"]
    profile["measurement"]["estimated_depth"] = True
    assert review_stationary_view(cup, **args)["status"] == "needs_skill_evidence"
    del profile["measurement"]["estimated_depth"]
    profile["measurement"]["depth_m"] = 2.
    result = review_stationary_view(cup, **args)
    assert result["status"] == "reselect_station" and result["reason"] == "depth_outside_profile"
    assert review_stationary_view(cup, **args, attempts=1)["reason"] == "budget_exhausted"
    profile["measurement"]["observation_call_id"] = "stale"
    assert review_stationary_view(cup, **args)["status"] == "needs_skill_evidence"
    cup["timestamp_source"] = "received"
    assert review_stationary_view(cup, **args)["reason"] == "current_station_exposure_required"


def test_fixed_station_cannot_choose_another_cup_or_claim_a_shelf_layer(cup):
    cup.update(robot_station="desk", timestamp_source="exposure", exposure_ns=180, clock_id="steady",
               after_call_id=None)
    args = dict(skill="retrieve_cup", object_id="other", envelope=limits(cup))
    assert review_stationary_view(cup, **args)["reason"] == "bound_target_not_observed"
    shelf = dict(shelf_frame(), robot_station="shelf", timestamp_source="exposure", clock_id="steady",
                 exposure_ns=300, after_call_id=None, image_size=[640, 480])
    shelf["objects"]["bowl"]["bbox_xyxy"] = [280, 220, 320, 280]
    args = dict(skill="shelve_bowl", object_id="bowl", envelope=limits(shelf, "bowl", "shelve_bowl"))
    assert review_stationary_view(shelf, **args)["status"] == "host_review"
    shelf["relation_evidence"].pop("layers")
    assert review_stationary_view(shelf, **args)["status"] == "needs_observation"


@pytest.mark.parametrize("change", [
    dict(status="completed"), dict(arrival_verified=False), dict(stop_verified=1),
    dict(control_returned=False), dict(execution_authorized=True), dict(request_id=""),
    dict(image_sha256="b" * 64), dict(task_id="next"), dict(run_id="other"),
    dict(observation_call_id="old"), dict(simulated=True), dict(frame_id=3),
])
def test_motion_proof_and_same_capture_required_even_when_visible(cup, change):
    cup["objects"]["cup"]["bbox_xyxy"] = [5, 120, 35, 155]
    result = check(cup, navigation=dict(navigation(cup), **change))
    assert result["status"] == "paused" and result["visible"] is True
    assert result["within_envelope"] is None


def test_freshness_identity_and_budget(cup):
    nav = navigation(cup)
    assert check(cup, navigation=dict(nav, fresh_frame=False))["status"] == "needs_observation"
    assert review_operation_view(None, target=CUP, skill="retrieve_cup", navigation=nav)["status"] == "needs_observation"
    target = dict(CUP, instance_id="borrowed")
    candidate = cup["objects"]["cup"]
    candidate.update(instance_id="borrowed", identity_method="tracker", identity_verified=True,
                     identity_ref="marker-review")
    assert check(cup, target=target)["status"] == "needs_observation"
    candidate["identity_method"] = "physical_marker"
    assert check(cup, target=target)["status"] == "host_review"
    candidate.update(occluded=True)
    assert check(cup)["visible"] is False
    assert check(cup, attempts=1)["status"] == "paused"
    with pytest.raises(ValueError):
        check(cup, attempts=False)


def test_ambiguous_or_unverified_candidate(cup):
    cup["objects"]["other"] = item("other", "cup")
    assert check(cup)["visible"] is None
    cup["objects"]["other"]["color"] = "blue"
    assert check(cup)["target_id"] is None
    cup["objects"]["other"]["color"] = "white"
    assert check(cup)["status"] == "host_review"
    cup["objects"]["cup"]["image_sha256"] = "c" * 64
    assert check(cup)["visible"] is None
    assert check(dict(cup, source_kind="map"))["visible"] is None


def test_unlinked_camera_or_action_record_cannot_trigger_reposition(cup):
    cup["objects"]["cup"]["bbox_xyxy"] = [5, 120, 35, 155]
    assert check(dict(cup, after_call_id="old-action"))["status"] == "paused"
    cup["objects"]["cup"]["camera_session"] = "previous"
    assert check(cup)["visible"] is None
    cup["objects"]["cup"].pop("camera_session")
    cup["objects"]["cup"]["archived"] = True
    assert check(cup)["visible"] is None
    cup["objects"]["cup"].pop("archived")
    cup["objects"]["cup"]["visible"] = None
    assert check(cup)["visible"] is None


@pytest.mark.parametrize("depth, status, within", [
    (.5, "reselect_station", False), (.599, "needs_skill_evidence", None),
    (.8, "host_review", True), (1., "needs_skill_evidence", None),
    (1.3, "reselect_station", False),
])
def test_depth_interval_and_recheck_limit(cup, depth, status, within):
    profile = limits(cup)
    profile["measurement"]["depth_m"] = depth
    result = check(cup, envelope=profile)
    assert result["status"] == status and result["within_envelope"] is within
    if within is False:
        assert check(cup, envelope=profile, budget=0)["status"] == "paused"


def test_viewpoint_and_partial_detection(cup):
    target = cup["objects"]["cup"]
    target["bbox_xyxy"] = [80, 200, 140, 280]
    assert check(cup)["status"] == "reselect_station"
    target["bbox_xyxy"] = [230, 200, 290, 280]
    assert check(cup)["status"] == "needs_skill_evidence"
    target["bbox_xyxy"] = [0, 200, 140, 280]
    assert check(cup)["status"] == "needs_observation"


@pytest.mark.parametrize("change, measured", [
    (dict(skill="other"), False), (dict(target_label="box"), False),
    (dict(source_id="other-camera"), False), (dict(image_size=[320, 180]), False),
    (dict(depth_range_m=[1, .6]), False), (dict(center_xyxy_px=[0, 0, 640, 500]), False),
    (dict(depth_m=float("nan")), True), (dict(depth_error_m=-1), True),
    (dict(center_error_px=True), True), (dict(source_kind="visual_review"), True),
    (dict(calibration_ref="other"), True), (dict(object_id="other"), True),
    (dict(image_sha256="f" * 64), True), (dict(receipt_sha256="d" * 64), True),
    (dict(depth_unit="cm"), True), (dict(camera_session="old"), True),
    (dict(map_version="prior-map"), True), (dict(clock_id="another-device"), True),
])
def test_only_calibrated_current_measurements(cup, change, measured):
    profile = limits(cup)
    (profile["measurement"] if measured else profile).update(change)
    result = check(cup, envelope=profile)
    assert result["status"] == "needs_skill_evidence" and result["within_envelope"] is None


def test_b_needs_direct_support_and_layer_vacancy():
    data = dict(shelf_frame(), image_size=[640, 480])
    data["objects"]["bowl"]["bbox_xyxy"] = [290, 200, 350, 280]
    params = dict(skill=SHELF, target=BOWL, navigation=navigation(data), envelope=limits(data, "bowl", SHELF))
    assert review_operation_view(data, **params)["status"] == "host_review"
    data["relation_evidence"]["support"].clear()
    assert review_operation_view(data, **params)["status"] == "needs_observation"
    data["relation_evidence"]["layers"][0]["occupancy"] = "occupied"
    assert review_operation_view(data, **params)["status"] == "paused"


def test_manual_points_locate_the_bowl_without_establishing_range(view):
    folder, review = view
    data = review_rack_frame(folder, operator=review)
    assert data["status"] == "facts_established"
    result = review_operation_view(data, skill=SHELF, target=BOWL, navigation=navigation(data["inventory"]))
    assert result["visible"] is True and result["target_source"] == "manual"
    assert result["within_envelope"] is None and result["status"] == "needs_skill_evidence"


def test_real_619_a_is_no_detection_not_absence():
    root = Path("data/619-a")
    path = root / "same_frame_cpu.json"
    if not path.exists():
        pytest.skip("optional local A receipt")
    review = review_rack_frame(root / "observe-A-sample",
                               json.loads(path.read_bytes())["inventory"])
    result = review_operation_view(review, skill=SHELF, target=BOWL)
    assert result["status"] == "paused" and result["visible"] is None
    assert result["visual_reason"] == "no_matching_detection" and result["within_envelope"] is None
    # Appending an object to the receipt's projection must not create visibility.
    review["inventory"]["objects"]["b"] = item("b", "bowl", color="pink")
    assert review_operation_view(review, skill=SHELF, target=BOWL)["visible"] is None
