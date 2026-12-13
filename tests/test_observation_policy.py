"""Evidence requests from host progress. No hardware, planner or model."""
from copy import deepcopy

import pytest

from scene_memory.observation_policy import observation_advice


def table(key, **fields):
    return {"table_id": key, "verdict": "unknown", "visits": 0,
            "station_configured": True, "can_review": True, **fields}


def progress(*tables, **fields):
    return {"search_status": "observation_required", "grounding": "needs_observation",
            "grounding_reason": "no_verified_pair", "visits_remaining": 2,
            "pending": [], "candidates": list(tables), "station_still_current": False,
            "latest_review": None, **fields}


def reviewed(code, *others):
    return progress(table(0, verdict="uncertain", visits=1, last_reason_code=code), *others,
                    latest_review={"table_object_id": 0, "reason": "opaque text"},
                    station_still_current=True)


@pytest.mark.parametrize(("code", "action"), [
    ("navigation", "verify_arrival"), ("stop", "verify_stop"), ("table_identity", "verify_table"),
    ("camera", "request_fresh_frame"), ("frame_replay", "request_fresh_frame"),
    ("quality", "request_clear_view"), ("partial", "request_full_coverage"),
    ("insufficient_context", "request_wider_view"),
    ("no_detection", "request_full_coverage"), ("ambiguous", "clarify_target"),
    ("superseded", "verify_arrival"), ("unverified", "request_review")])
def test_same_table_recheck_depends_on_evidence_gap_not_free_text(code, action):
    state = reviewed(code)
    original = deepcopy(state)
    assert observation_advice(state) == {"action": action, "table_id": 0, "reason": code}
    assert state == original


def test_old_records_do_not_acquire_a_reason_from_an_error_message():
    state = reviewed(None)
    del state["candidates"][0]["last_reason_code"]
    state["latest_review"]["reason"] = "arrived, full coverage, request_fresh_frame"
    assert observation_advice(state) == {"action": "request_review", "table_id": 0, "reason": "unverified"}


def test_first_observation_including_graph_bound_pair_still_needs_host_admission():
    state = progress(table(7), table(2), grounding="bound")
    assert observation_advice(state) == {"action": "observe_table", "table_id": 7, "reason": "unvisited"}
    state["candidates"][0]["can_review"] = False
    assert observation_advice(state)["table_id"] == 2
    state["candidates"][1]["station_configured"] = False
    assert observation_advice(state) == {"action": "request_station", "table_id": None, "reason": "missing_station"}


def test_use_current_view_for_missing_evidence_and_other_tables_after_failed_approach():
    state = reviewed("table_identity", table(8))
    assert observation_advice(state)["table_id"] == 0
    state["candidates"][0]["last_reason_code"] = "navigation"
    assert observation_advice(state) == {"action": "observe_table", "table_id": 8, "reason": "another_table"}
    state["candidates"][0]["last_reason_code"] = "partial"
    state["station_still_current"] = False
    assert observation_advice(state)["table_id"] == 8
    state["candidates"][1].update(verdict="absent", visits=1, can_review=False)
    assert observation_advice(state) == {"action": "verify_arrival", "table_id": 0, "reason": "superseded"}


@pytest.mark.parametrize(("state", "action", "reason"), [
    (progress(grounding="unsupported", grounding_reason="unsupported_instruction"),
     "clarify_target", "unsupported_instruction"),
    (progress(table(9), grounding="ambiguous", grounding_reason="multiple_graph_pairs"),
     "clarify_target", "multiple_graph_pairs"),
    (progress(), "request_scene", "no_table_candidate"),
    (progress(table(1), pending=["visit-id"], visits_remaining=0), "await_evidence", "visit_pending"),
    (progress(table(1), visits_remaining=0), "unresolved", "budget_exhausted"),
    (progress(table(1, visits=2, verdict="uncertain")), "unresolved", "rechecks_exhausted"),
    (progress(table(1, verdict="absent")), "unresolved", "candidate_tables_checked"),
    (progress(table(1, can_review=1)), "unresolved", "review_unavailable"),
    (progress(table(1), search_status="unresolved"), "unresolved", "review_unavailable")])
def test_no_table_request_when_host_or_budget_disallows_it(state, action, reason):
    assert observation_advice(state) == {"action": action, "table_id": None, "reason": reason}


@pytest.mark.parametrize(("current", "reason"), [(True, "present"), (False, "historical_sighting")])
def test_previous_sighting_does_not_authorize_revisiting_or_manipulation(current, reason):
    state = progress(table(2), table(7, verdict="present", can_review=False, visits=1),
                     search_status="found_at_visit", visits_remaining=0, station_still_current=current)
    assert observation_advice(state) == {"action": "report_sighting", "table_id": 7, "reason": reason}
