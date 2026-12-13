"""Synthetic local review cases. Values below are not 619 deployment settings."""
from dataclasses import replace
from math import pi

import pytest

from scene_memory.handoff_review import (
    AdapterConfiguration, AdapterEvidence, AdapterSpec, review_adapter,
    FramedPose, HandoffEvidence, HandoffProfile, HandoffScope, review_handoff,
)


@pytest.fixture
def snapshot():
    profile = HandoffProfile("skill:station@1", "frame", "revision", "base", .1, .1,
                             "gripper", "standing", "empty")
    scope = HandoffScope("task", "call", "goal", profile.profile_id, "sample")
    goal = FramedPose("frame", "revision", "base", {"x": 1., "y": 0., "yaw": pi - .01})
    measured = replace(goal, pose={"x": 1.05, "y": 0., "yaw": -pi + .02})
    values = dict(requested_goal=goal, measured_pose=measured, standstill=True,
                  control_released=True, handoff_accepted=True, end_effector="gripper",
                  posture="standing", load="empty", manually_aligned=False)
    facts = {key: HandoffEvidence(scope, key, value, f"record/{key}", "system")
             for key, value in values.items()}
    return profile, scope, facts


def test_angle_wrap_and_assistance(snapshot):
    profile, scope, facts = snapshot
    result = review_handoff(profile, scope, facts.values())
    assert (result.status, result.assistance) == ("supported", "autonomous")
    assert result.yaw_error_rad == pytest.approx(.03)
    assert result.position_error_m == pytest.approx(.05)
    facts["standstill"] = replace(facts["standstill"], origin="retrospective_review")
    assert review_handoff(profile, scope, facts.values()).assistance == "autonomous"
    facts["handoff_accepted"] = replace(facts["handoff_accepted"], origin="human")
    assert review_handoff(profile, scope, facts.values()).assistance == "human_confirmed"
    facts["manually_aligned"] = replace(facts["manually_aligned"], value=True)
    assert review_handoff(profile, scope, facts.values()).assistance == "manual_align"


@pytest.mark.parametrize("key,value,status", [
    ("measured_pose", {"x": 1, "y": 0}, "unknown"),
    ("standstill", 1, "unknown"), ("standstill", False, "not_met"),
    ("control_released", False, "not_met"), ("handoff_accepted", False, "not_met"),
    ("load", "loaded", "not_met"), ("posture", "moving", "not_met"),
    ("end_effector", "other", "not_met"), ("manually_aligned", None, "unknown"),
])
def test_missing_and_unmet_prerequisites(snapshot, key, value, status):
    profile, scope, facts = snapshot
    if key == "measured_pose":
        value = replace(facts[key].value, pose=value)
    facts[key] = replace(facts[key], value=value)
    assert review_handoff(profile, scope, facts.values()).status == status


@pytest.mark.parametrize("change", [
    {"source_ref": " "}, {"source_ref": "record/requested_goal"},
    {"origin": "unknown"}, {"navigation_goal_id": "another goal"},
    {"navigation_call_id": "another call"}, {"snapshot_id": "before realignment"},
    {"frame_id": "odom"}, {"map_version": "old"}, {"reference_point": "camera"},
    {"pose": {"x": 0., "y": 0., "yaw": float("nan")}},
])
def test_pose_provenance_and_identity(snapshot, change):
    profile, scope, facts = snapshot
    measured = facts["measured_pose"]
    key = next(iter(change))
    if key in ("navigation_goal_id", "navigation_call_id", "snapshot_id"):
        measured = replace(measured, scope=replace(scope, **change))
    elif key in ("frame_id", "map_version", "reference_point", "pose"):
        measured = replace(measured, value=replace(measured.value, **change))
    else:
        measured = replace(measured, **change)
    facts["measured_pose"] = measured
    assert review_handoff(profile, scope, facts.values()).status == "unknown"


def test_arrived_and_zero_command_do_not_establish_standstill(snapshot):
    profile, scope, facts = snapshot
    del facts["standstill"]
    for check in ("arrived", "zero_command"):
        facts[check] = HandoffEvidence(scope, check, True, "nav-log", "system")
    assert review_handoff(profile, scope, facts.values()).status == "unknown"


def test_tolerances_are_mandatory_and_bound_to_profile(snapshot):
    profile, scope, facts = snapshot
    for candidate in (None, replace(profile, position_tolerance_m=float("inf")),
                      replace(profile, position_tolerance_m=-1), replace(profile, yaw_tolerance_rad=True),
                      replace(profile, profile_id="other station")):
        assert review_handoff(candidate, scope, facts.values()).status == "unknown"
    for tighter in (replace(profile, position_tolerance_m=.01), replace(profile, yaw_tolerance_rad=.01)):
        assert review_handoff(tighter, scope, facts.values()).status == "not_met"
    duplicate = [*facts.values(), facts["control_released"]]
    assert review_handoff(profile, scope, duplicate).status == "unknown"

@pytest.fixture
def adapter_case():
    config = AdapterConfiguration("synthetic-checkpoint", "training-hand", "gripper", "adapter-v1")
    spec = AdapterSpec(config, 3, ("base", "left", "right"), 2, ("left", "right"), "spec#layout")
    facts = {field: AdapterEvidence(config, field, getattr(spec, field), f"trace#{field}", "system")
             for field in ("state_dim", "state_order", "action_dim", "action_order")}
    return spec, facts


def test_fixed_start_adapter_and_retrospective_sources(adapter_case):
    spec, facts = adapter_case
    facts["state_order"] = replace(facts["state_order"], origin="retrospective_review")
    result = review_adapter(spec, facts.values())
    assert result.status == "supported"
    assert set(result.source_refs) == {spec.source_ref, *(row.source_ref for row in facts.values())}


@pytest.mark.parametrize("check,mismatch", [
    ("state_dim", 5), ("state_order", ("right", "left", "base")),
    ("action_dim", 4), ("action_order", ("right", "left")),
])
def test_each_known_mismatch_outweighs_missing_even_alone(adapter_case, check, mismatch):
    spec, facts = adapter_case
    row = replace(facts[check], observed=mismatch)
    result = review_adapter(spec, (row,))
    assert result.status == "not_met" and check in result.reason


@pytest.mark.parametrize("field", [
    "checkpoint_id", "trained_end_effector", "deployed_end_effector", "adapter_version",
])
def test_partial_evidence_cannot_cross_configurations(adapter_case, field):
    spec, facts = adapter_case
    other = replace(spec.configuration, **{field: "another-value"})
    row = facts["state_dim"]
    facts["state_dim"] = replace(row, configuration=other)
    assert review_adapter(spec, facts.values()).status == "unknown"
    assert review_adapter(spec, [row, *facts.values()]).status == "supported"


@pytest.mark.parametrize("field,replacement", [
    ("state_dim", {"observed": True}), ("action_dim", {"observed": 2.0}),
    ("state_order", {"observed": ("base", "base", "left")}),
    ("action_order", {"observed": "left,right"}), ("state_order", {"observed": ["base", "left", "right"]}),
    ("state_order", {"origin": "human"}), ("state_dim", {"source_ref": "   "}),
    ("action_order", {"source_ref": "spec#layout"}),
])
def test_unsupported_layout_evidence_does_not_complete_check(adapter_case, field, replacement):
    spec, facts = adapter_case
    facts[field] = replace(facts[field], **replacement)
    assert review_adapter(spec, facts.values()).status == "unknown"


def test_adapted_flag_expected_shape_and_conflicts(adapter_case):
    spec, facts = adapter_case
    flag = replace(facts["state_dim"], check="adapted", observed=True)
    assert review_adapter(spec, [flag]).status == "unknown"
    assert review_adapter(replace(spec, state_dim=5), facts.values()).status == "unknown"
    assert review_adapter(replace(spec, configuration=replace(spec.configuration, adapter_version="")),
                          facts.values()).status == "unknown"
    disagreement = replace(facts["state_dim"], observed=9, source_ref="trace2#state_dim")
    known_mismatch = replace(facts["action_order"], observed=("right", "left"))
    assert review_adapter(spec, [facts["state_dim"], disagreement]).status == "unknown"
    partial = [facts["state_dim"], disagreement, known_mismatch]
    for ordered in (partial, reversed(partial)):
        result = review_adapter(spec, ordered)
        assert result.status == "not_met" and "action_order" in result.reason


def test_required_adapter_review_at_navigation_handoff(snapshot, adapter_case):
    profile, scope, handoff = snapshot
    spec, facts = adapter_case
    required = replace(profile, adapter_spec=spec)
    assert review_handoff(required, scope, handoff.values()).status == "unknown"
    assert review_handoff(required, scope, handoff.values(), adapter_evidence=facts.values()).status == "supported"
    mismatch = replace(facts["state_order"], observed=("left", "base", "right"))
    assert review_handoff(required, scope, handoff.values(), adapter_evidence=[mismatch]).status == "not_met"
    wrong_end = replace(required, end_effector="other")
    assert review_handoff(wrong_end, scope, handoff.values(), adapter_evidence=[mismatch]).status == "unknown"
    del handoff["control_released"]
    assert review_handoff(required, scope, handoff.values(), adapter_evidence=facts.values()).status == "unknown"
