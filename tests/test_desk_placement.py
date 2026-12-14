"""Synthetic measurements only. No on-site tolerances or physical trial."""
from copy import deepcopy
from math import pi

import pytest

from scene_memory.desk_placement import review_placement
from scripts.fixture_619_effects import desk_attempt


@pytest.fixture
def attempt():
    return desk_attempt()


def test_verifies_only_post_action_effect_and_preserves_inputs(attempt):
    state, views, events = attempt
    before = deepcopy(attempt)
    waiting = review_placement(state, views, events[:1])
    assert waiting["status"] == "needs_observation" and waiting["candidate_id"] is None
    assert waiting["observation_request"]["related_call_id"] == "a4"
    assert waiting["observation_request"]["allows_motion"] is False
    assert waiting["verified_subgoal_ids"] == ["g1", "g2"]
    result = review_placement(*attempt)
    assert result["status"] == "effect_verified" and result["candidate_id"] is None
    assert result["verified_subgoal_ids"] == ["g1", "g2", "g3"]
    assert result["protected_object_ids"] == ["cup-2"]
    assert result["placement_view_refs"] == ["fixture:terminal"]
    assert result["clear_for_placement"] is None
    assert result["physical_result_verified"] is result["real_dispatch_authorized"] is False
    assert result["white_motion"] == "reported_stationary" and result["white_pose_scope"] == "endpoints_only"
    assert all(value is True for value in result["checks"].values())
    assert result["observation_request"] is None and attempt == before


def test_matching_endpoints_without_motion_evidence_leave_final_goal_open(attempt):
    receipt, terminal = attempt[2]
    receipt["protected_stationary"] = True
    del terminal["protected_stationary"]
    result = review_placement(*attempt)
    assert result["checks"]["white_position"] is True and result["white_motion"] == "unknown"
    assert result["status"] == "needs_observation" and result["verified_subgoal_ids"] == ["g1", "g2"]
    assert result["observation_request"]["missing_checks"] == ["white_stationary_during_move"]


@pytest.mark.parametrize("change", [
    dict(item="cup-2"), dict(related_call_id="a2"), dict(zone_id="wrong"), dict(status="timeout"),
    dict(receiver_accepted=False), dict(control_released=1), dict(stopped=False),
    dict(event="placement_view"), dict(subgoal_id="g2"), dict(assistance="manual"),
])
def test_invalid_action_never_reuses_candidate(attempt, change):
    attempt[2][0].update(change)
    result = review_placement(*attempt)
    assert result["status"] in ("paused", "blocked")
    assert result["candidate_id"] is None and result["observation_request"] is None
    assert result["verified_subgoal_ids"] == ["g1", "g2"]


@pytest.mark.parametrize("change", [
    dict(frame_ref="fixture:frame-5"), dict(seq=6), dict(related_call_id="a2"),
    dict(frame_id="map"), dict(independent_of_executor=False), dict(fresh_after_settle=1),
    dict(desk_id="other"), dict(task_id="foreign"), dict(scene_version="other"),
    dict(subgoal_id="g2"), dict(event="place"), dict(unit="cm"), dict(assistance="manual"),
    dict(cups=[]), dict(cups=[None, None]), dict(full_zone_visible=False), dict(cable_in_zone=True),
])
def test_unrelated_or_insufficient_final_view(attempt, change):
    attempt[2][1].update(change)
    result = review_placement(*attempt)
    assert result["status"] != "effect_verified" and result["candidate_id"] is None
    assert result["verified_subgoal_ids"] == ["g1", "g2"]


@pytest.mark.parametrize("change", [dict(cable_in_zone=True), dict(full_zone_visible=False)])
def test_action_after_unsafe_view_never_verifies(attempt, change):
    attempt[1][0].update(change)
    assert review_placement(*attempt)["status"] == "blocked"


@pytest.mark.parametrize("index,change,check,expected", [
    (0, dict(xy_m=[.09, 0.]), "footprint_in_zone", False),
    (0, dict(xy_m=[0., -.08]), "footprint_in_zone", None),
    (0, dict(yaw_rad=.25), "grasp_orientation", False),
    (0, dict(yaw_rad=.2), "grasp_orientation", None),
    (0, dict(clearance_m=.04), "grasp_clearance", False),
    (0, dict(clearance_m=.06), "grasp_clearance", None),
    (0, dict(stable=False), "stable", False),
    (0, dict(gripper_clear=False), "gripper_clear", False),
    (1, dict(xy_m=[.35, .23]), "white_position", False),
    (1, dict(xy_m=[.35, .215]), "white_position", None),
    (1, dict(yaw_rad=.17, yaw_error_rad=.005), "white_orientation", False),
    (1, dict(yaw_rad=.165), "white_orientation", None),
    (1, dict(yaw_rad=None), "white_orientation", None),
])
def test_measurement_intervals(attempt, index, change, check, expected):
    attempt[2][-1]["cups"][index].update(change)
    result = review_placement(*attempt)
    assert result["checks"][check] is expected
    assert result["status"] == ("blocked" if expected is False else "needs_observation")
    assert (result["observation_request"] is None) == (expected is False)


@pytest.mark.parametrize("change", [
    dict(id="cup-2"), dict(confirmed=1), dict(confirmed=False), dict(color="white"),
    dict(xy_m=[0., float("nan")]), dict(yaw_rad=float("inf")), dict(gripper_clear=1),
    dict(clearance_error_m=-.005), dict(xy_error_m=None), dict(yaw_error_rad=False),
    dict(xy_m=[0., 0., 0.]), dict(xy_m=[False, 0.]), dict(occluded=True),
])
def test_missing_invalid_or_ambiguous_cup(attempt, change):
    attempt[2][1]["cups"][0].update(change)
    assert review_placement(*attempt)["status"] != "effect_verified"


@pytest.mark.parametrize("change", [
    dict(blue_radius_m=0), dict(blue_radius_m=-1), dict(zone_bounds_m=[0., 1., 0., 2.]),
    dict(white_start=None), dict(target_yaw_rad=None), dict(grasp_clearance_m=True),
    dict(white_yaw_tolerance_rad=4.), dict(white_translation_tolerance_m=-1.), dict(frame_id=""),
])
def test_cannot_substitute_an_unbound_or_invalid_policy(attempt, change):
    attempt[0]["placement_policy"].update(change)
    assert review_placement(*attempt)["status"] != "effect_verified"


def test_protected_reference_and_periodic_yaw(attempt):
    policy, view = attempt[0]["placement_policy"], attempt[2][1]
    policy["white_start"]["yaw_rad"] = policy["target_yaw_rad"] = pi - .02
    for cup in view["cups"]:
        cup["yaw_rad"] = -pi + .02
    view["cups"].reverse()
    assert review_placement(*attempt)["status"] == "effect_verified"
    policy["white_start"]["frame_ref"] = "newer-reference"
    assert review_placement(*attempt)["status"] != "effect_verified"


def test_only_explicit_unconstrained_symmetric_cup_can_skip_yaw(attempt):
    policy = attempt[0]["placement_policy"]
    del policy["target_yaw_rad"], policy["target_yaw_tolerance_rad"]
    del attempt[2][1]["cups"][0]["yaw_rad"]
    policy.update(axisymmetric=True)
    assert review_placement(*attempt)["status"] != "effect_verified"
    policy.update(orientation_required=False)
    result = review_placement(*attempt)
    assert result["status"] == "effect_verified"
    assert result["checks"]["grasp_orientation"] == "not_applicable"


def test_followup_may_resolve_missing_measurement_but_cannot_erase_displacement(attempt):
    terminal = attempt[2][-1]
    followup = dict(deepcopy(terminal), seq=8, call_id="o3", frame_ref="fixture:fresh")
    attempt[2].append(followup)
    terminal["cups"][1]["xy_m"] = None
    assert review_placement(*attempt)["status"] == "effect_verified"
    terminal["cups"][1]["xy_m"] = [.5, .2]
    assert review_placement(*attempt)["status"] == "blocked"


@pytest.mark.parametrize("source", ["receipt", "view", "cup"])
def test_matching_endpoints_cannot_erase_observed_motion(attempt, source):
    receipt, view = attempt[2]
    if source == "receipt":
        receipt["moved_object_ids"] = ["cup-1", "cup-2"]
    elif source == "view":
        view["protected_stationary"] = False
    else:
        view["cups"][1]["moved_during_action"] = True
    result = review_placement(*attempt)
    assert result["white_motion"] == "movement_observed"
    assert result["status"] == "blocked" and result["reason"] == "protected_cup_moved"


def test_exact_redelivery_is_idempotent_and_second_placement_is_rejected(attempt):
    receipt, terminal = attempt[2]
    expected = review_placement(*attempt)
    attempt[2].extend([deepcopy(receipt), deepcopy(terminal)])
    assert review_placement(*attempt) == expected
    attempt[2].append(dict(receipt, seq=8, call_id="a5"))
    assert review_placement(*attempt)["status"] == "paused"
