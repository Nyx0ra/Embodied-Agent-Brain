from dataclasses import replace

import pytest

from scene_memory.tabletop_outcome import (
    CHECKS, TabletopAttempt, TabletopObservation, summarize_tabletop_outcome,
)


ATTEMPT = TabletopAttempt("session", "task", "pick-2", "bowl", "mark-v1")
RULE = "fixture-rule-v1"


def observations(attempt=ATTEMPT):
    return [
        TabletopObservation(attempt, check, True, "human_review", "reviewer", f"frame-{i}", RULE)
        for i, check in enumerate(CHECKS)
    ]


def test_separate_sources_and_preserve_physical_evidence():
    records = observations()
    records[0] = replace(records[0], source="automatic", verifier="fixture-verifier")
    result = summarize_tabletop_outcome(ATTEMPT, records, rule_ref=RULE)
    assert result.outcome == "success"
    assert [check.observations for check in result.checks] == [(r,) for r in records]


@pytest.mark.parametrize("field", ["session_id", "task_id", "execution_call_id", "object_id", "target_mark"])
def test_observation_from_different_scope_cannot_fill_required_check(field):
    records = observations()
    records[-1] = replace(records[-1], attempt=replace(ATTEMPT, **{field: "other"}))
    result = summarize_tabletop_outcome(ATTEMPT, records, rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[-1].observations == ()


@pytest.mark.parametrize("change", [
    {"source": "provider_completed"}, {"verifier": " "}, {"observation_ref": ""},
    {"rule_ref": "other-rule"}, {"value": 1}, {"value": None},
])
def test_unqualified_evidence_does_not_authorize_completion(change):
    records = observations()
    records[-1] = replace(records[-1], **change)
    result = summarize_tabletop_outcome(ATTEMPT, records, rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[-1].value is None


def test_missing_marker_preserves_lift_but_not_placement():
    attempt = replace(ATTEMPT, target_mark=None)
    result = summarize_tabletop_outcome(attempt, observations(attempt), rule_ref=RULE)
    assert result.outcome == "unknown"
    assert [r.value for r in result.checks] == [True, True, None]
    assert result.checks[-1].reason == "missing_target_mark"


def test_independent_disagreement_is_retained_even_if_one_result_is_repeated():
    records = observations()
    contrary = replace(records[-1], value=False, source="automatic", verifier="another")
    result = summarize_tabletop_outcome(ATTEMPT, records + [contrary, contrary], rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[-1].reason == "conflicting_observations"
    assert contrary in result.checks[-1].observations


def test_definite_failure_is_distinct_from_missing_observation():
    failed_lift = replace(observations()[0], value=False)
    result = summarize_tabletop_outcome(ATTEMPT, [failed_lift], rule_ref=RULE)
    assert result.outcome == "failed"
    assert [check.value for check in result.checks] == [False, None, None]


def test_blank_task_id_is_not_an_identity_even_when_observations_match():
    attempt = replace(ATTEMPT, task_id=" ")
    assert summarize_tabletop_outcome(attempt, observations(attempt), rule_ref=RULE).outcome == "unknown"


def test_missing_marker_does_not_erase_a_verified_dropped_bowl():
    attempt = replace(ATTEMPT, target_mark=None)
    released = replace(observations(attempt)[1], value=False)
    result = summarize_tabletop_outcome(attempt, [released], rule_ref=RULE)
    assert result.outcome == "failed"
    assert result.checks[-1].reason == "missing_target_mark"
