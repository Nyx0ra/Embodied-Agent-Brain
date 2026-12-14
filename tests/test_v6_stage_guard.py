"""Task 05 guard regression cases with synthetic V6 history and measurements."""

from copy import deepcopy

import pytest

from scene_memory import v6_stage_guard as guard
from scripts.fixture_619_effects import desk_attempt


def _observation(goal, version, frame, after, observed):
    return dict(event="observation", subgoal=goal, scene_version=version, frame_id=frame,
                after_call=after, observed=deepcopy(observed))


def _preview(goal, version, frame, after, call, skill):
    return dict(event="request", subgoal=goal, input_frame=frame,
                request=dict(kind="skill_preview", scene_version=version, after_call=after,
                             call_id=call, skill=skill))


@pytest.fixture
def attempt():
    checkpoint, _, events = desk_attempt()
    policy = checkpoint["placement_policy"]
    policy["white_start"].update(id="white-1", frame_ref="shelf-frame")
    placement = deepcopy(events[-1])
    placement["cups"][0]["id"] = "blue-1"
    placement["cups"][1]["id"] = "white-1"
    placement.update(current_id="white-1", white_unchanged=True)
    view = deepcopy(placement)
    view.update(box_call_id="move-box", receiver_accepted=True, returned_to_desk=True, settled_at_desk=True,
                clearance_m=.10, clearance_error_m=.005, center="free", blue_bound=True, white_bound=True)
    view["cups"][0]["xy_m"] = [.24, .20]
    state = dict(after_call="move-box", done=["shelf", "box"], actions_verified=["shelve", "move-box"],
                 guard_config=dict(placement_policy=policy), log=[
                     _observation("shelf", 0, "shelf-frame", None, dict(original_id="white-1", white_bound=True)),
                     _preview("shelf", 0, "shelf-frame", None, "shelve", "shelve_bowl"),
                     _preview("box", 1, "box-frame", "shelve", "move-box", "move_box"),
                 ])
    played = deepcopy(state)
    played["after_call"] = "stage-blue"
    played["log"].extend([
        _observation("stage", 2, "desk-frame", "move-box", view),
        _preview("stage", 2, "desk-frame", "move-box", "stage-blue", "stage_blue"),
    ])
    return state, view, played, placement


def test_applies_only_to_stage_observe_and_effect(attempt):
    before = deepcopy(attempt)
    state, view, played, placement = attempt
    assert guard.fields("stage", "observe") != guard.fields("stage", "verify_effect")
    assert guard.fields("shelf", "observe") == guard.fields("stage", "skill_preview") == ()
    assert guard.check("layout", "observe", {}, {})[0] is True
    assert guard.check("stage", "observe", state, view)[0] is True
    assert guard.check("stage", "verify_effect", played, placement)[0] is True
    assert attempt == before


@pytest.mark.parametrize("changes, verdict", [
    (dict(box_call_id="other-call"), False),
    (dict(receiver_accepted=False), False),
    (dict(returned_to_desk=False), False),
    (dict(settled_at_desk=None), None),
    (dict(receiver_accepted=1), None),
    (dict(full_zone_visible=False), None),
    (dict(fresh_after_settle=None), None),
    (dict(cable_in_zone=True, full_zone_visible=False), False),
    (dict(current_id="white-other", full_zone_visible=False), False),
    (dict(center="occupied"), False),
    (dict(center="occluded"), None),
    (dict(frame_id="map"), False),
    (dict(unit="cm"), False),
    (dict(clearance_m=.06), None),
    (dict(clearance_m=.03), False),
    (dict(clearance_m=float("inf")), None),
])
def test_observe_distinguishes_conflicts_from_incomplete_views(attempt, changes, verdict):
    state, view, _, _ = attempt
    view.update(changes)
    assert guard.check("stage", "observe", state, view)[0] is verdict


def test_observe_requires_the_original_completed_box_call(attempt):
    state, view, _, _ = attempt
    state["log"][-1]["request"]["skill"] = "stage_blue"
    assert guard.check("stage", "observe", state, view) == (None, "missing_box_return_evidence")


def test_policy_refers_to_accepted_initial_shelf_frame(attempt):
    state, view, _, _ = attempt
    state["memory"] = dict(protected_id="white-1")
    state["log"][1]["current_facts"] = state["log"][0]["observed"]
    state["log"][0]["event"] = "observation_rejected"
    assert guard.check("stage", "observe", state, view) == (None, "missing_bound_placement_policy")
    state["log"][0]["event"] = "observation"
    state["guard_config"]["placement_policy"]["white_start"]["frame_ref"] = "foreign"
    assert guard.check("stage", "observe", state, view) == (False, "wrong_white_cup_reference")


@pytest.mark.parametrize("index, changes, verdict", [
    (0, dict(id="blue-other"), False),
    (0, dict(occluded=True), None),
    (0, dict(xy_m=[.09, 0.]), False),
    (0, dict(xy_m=[.08, 0.]), None),
    (0, dict(yaw_rad=.25), False),
    (0, dict(clearance_m=.03), False),
    (0, dict(stable=False), False),
    (0, dict(gripper_clear=None), None),
    (1, dict(id="white-other"), False),
    (1, dict(xy_m=[.35, .23]), False),
    (1, dict(yaw_rad=.2), False),
    (1, dict(moved_during_action=True), False),
])
def test_effect_rechecks_the_bound_cup_pair_and_measured_constraints(attempt, index, changes, verdict):
    _, _, state, placement = attempt
    placement["cups"][index].update(changes)
    assert guard.check("stage", "verify_effect", state, placement)[0] is verdict


def test_effect_does_not_replace_original_blue_cup_with_later_evidence(attempt):
    _, view, state, placement = attempt
    state["log"][-1]["current_facts"] = deepcopy(view)
    state["log"][-2]["frame_id"] = "older-frame"
    state["log"].append(_observation("stage", 2, "desk-frame", "move-box", view))
    assert guard.check("stage", "verify_effect", state, placement) == (None, "missing_blue_cup_at_preview")


@pytest.mark.parametrize("changes, verdict", [
    (dict(protected_stationary=None), None),
    (dict(protected_stationary=False), False),
    (dict(independent_of_executor=False), None),
    (dict(moved_object_ids=["blue-1", "white-1"]), False),
    (dict(moved_object_ids=["blue-1", "different-object"]), False),
    (dict(center="occupied"), True),
])
def test_effect_requires_independent_evidence_that_the_white_cup_stayed_put(attempt, changes, verdict):
    _, _, state, placement = attempt
    placement.update(changes)
    assert guard.check("stage", "verify_effect", state, placement)[0] is verdict
