from dataclasses import replace

import pytest

from scene_memory.box_outcome import (
    BOX_CHECKS, BoxAttempt, BoxObservation, summarize_box_outcome,
)
from scene_memory.tabletop_outcome import TabletopAttempt, TabletopObservation


ATTEMPT = BoxAttempt("session", "task", "box-call", "box-id", "hardware-and-skill-v1", "floor-zone-v1")
RULE = "box-rule-v1"


def observations(attempt=ATTEMPT):
    return [
        BoxObservation(attempt, check, True, "human_review", "reviewer", f"clip-{i}", RULE)
        for i, check in enumerate(BOX_CHECKS)
    ]


def test_four_independent_facts_keep_sources_and_references():
    rows = observations()
    rows[1] = replace(rows[1], source="automatic", verifier="release-verifier")
    result = summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE)
    assert result.outcome == "success"
    assert [c.check for c in result.checks] == [
        "off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone",
    ]
    assert [c.observations for c in result.checks] == [(r,) for r in rows]


@pytest.mark.parametrize("field", [
    "session_id", "task_id", "execution_call_id", "object_id", "configuration_ref", "floor_zone",
])
def test_wrong_scope_is_not_admitted(field):
    rows = observations()
    rows[-1] = replace(rows[-1], attempt=replace(ATTEMPT, **{field: "other"}))
    result = summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[-1].observations == ()


@pytest.mark.parametrize("check_index", range(4))
def test_missing_required_fact_is_unknown(check_index):
    rows = observations()
    del rows[check_index]
    assert summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE).outcome == "unknown"


@pytest.mark.parametrize("change", [
    {"source": "completed"}, {"verifier": " "}, {"observation_ref": ""},
    {"rule_ref": "other"}, {"value": 1}, {"value": None}, {"check": "inside_mark"},
])
def test_unqualified_claim_is_unknown(change):
    rows = observations()
    rows[1] = replace(rows[1], **change)
    assert summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE).outcome == "unknown"


@pytest.mark.parametrize("zone", [None, "", " "])
def test_missing_zone_only_blocks_zone_and_preserves_observed_failure(zone):
    attempt = replace(ATTEMPT, floor_zone=zone)
    rows = observations(attempt)
    unknown = summarize_box_outcome(attempt, rows, rule_ref=RULE)
    assert [c.value for c in unknown.checks] == [True, True, True, None]
    assert unknown.outcome == "unknown"
    rows[2] = replace(rows[2], value=False)
    failed = summarize_box_outcome(attempt, rows, rule_ref=RULE)
    assert failed.outcome == "failed"
    assert failed.checks[-1].reason == "missing_floor_zone"


def test_only_zone_predicate_needs_a_zone_on_its_own_evidence():
    rows = observations(replace(ATTEMPT, floor_zone=None))
    assert summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE).outcome == "unknown"
    rows[-1] = observations()[-1]
    assert summarize_box_outcome(ATTEMPT, rows, rule_ref=RULE).outcome == "success"


def test_conflicting_observations_are_not_resolved_by_majority():
    rows = observations()
    contradiction = replace(rows[2], value=False, source="automatic", verifier="second-review")
    result = summarize_box_outcome(ATTEMPT, [*rows, rows[2], contradiction], rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[2].reason == "conflicting_observations"
    assert contradiction in result.checks[2].observations


def test_tabletop_attempt_is_rejected_and_tabletop_observations_cannot_fill_box_checks():
    bowl = TabletopAttempt("session", "task", "box-call", "box-id", "floor-zone-v1")
    bowl_observation = TabletopObservation(bowl, "lifted", True, "human_review", "reviewer", "frame", RULE)
    with pytest.raises(TypeError, match="BoxAttempt"):
        summarize_box_outcome(bowl, observations(), rule_ref=RULE)
    rows = observations()[1:]
    result = summarize_box_outcome(ATTEMPT, [bowl_observation, *rows], rule_ref=RULE)
    assert result.outcome == "unknown"
    assert result.checks[0].observations == ()


def test_blank_configuration_or_rule_cannot_identify_a_run():
    bad = replace(ATTEMPT, configuration_ref="")
    assert summarize_box_outcome(bad, observations(bad), rule_ref=RULE).outcome == "unknown"
    assert summarize_box_outcome(ATTEMPT, observations(), rule_ref=" ").outcome == "unknown"