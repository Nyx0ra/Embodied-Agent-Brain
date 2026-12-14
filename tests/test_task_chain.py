"""Exercise the common 01–03 evidence rules and actual read-only host boundary."""
import asyncio
from copy import deepcopy
import json

import pytest

from scene_memory.task_facts import CHAINS, TOOL
from scripts.replay_619_task_facts import chain_cases, replay_effects


def test_all_chains_link_every_receipt_to_the_last_proposal():
    for kind, case, (checkpoint, _, rows) in chain_cases():
        review = CHAINS[kind]
        before = deepcopy((checkpoint, rows))
        result = review(checkpoint, [])
        assert result["status"] == "needs_observation"
        for i, row in enumerate(rows):
            if row["event"] == "action":
                assert result["status"] == "candidate", (case, row)
                assert result["based_on_call_id"] == row["related_call_id"]
                assert all(result["action"][k] == row[k] for k in ("skill", "item_id", "destination_id"))
            elif result["observation_request"]:
                request = result["observation_request"]
                assert request["related_call_id"] == row["related_call_id"]
                assert request["after_seq"] < row["seq"] and request["allows_motion"] is False
            result = review(checkpoint, rows[:i+1])
            if row["event"] == "action":
                assert result["pending_call_id"] == row["call_id"]
                assert result["status"] == "needs_observation" and result["action"] is None
            assert result["real_dispatch_authorized"] is result["physical_result_verified"] is False
        expected = "blocked" if case in {"entry_blocked", "bypass_blocked", "box_not_empty"} else "effect_verified"
        assert result["status"] == expected, (case, result)
        assert (checkpoint, rows) == before


@pytest.fixture(params=sorted(CHAINS))
def history(request):
    kind = request.param
    _, _, (start, _, rows) = next(case for case in chain_cases() if case[0] == kind)
    i = next(i for i, row in enumerate(rows) if row["event"] == "action")
    return CHAINS[kind], start, rows[:i], rows[i], rows[i+1]


@pytest.mark.parametrize("change", [
    {"skill": "other"}, {"item_id": "other"}, {"destination_id": "other"},
    {"source": "planning"}, {"task_id": "unrelated"}, {"scene_version": "other"}, {"session_id": "x"},
    {"synthetic": 1}, {"real_dispatch_authorized": 0}, {"protected_stationary": False},
    {"seq": True}, {"seq": 1}, {"stale": True}, {"related_call_id": "start"},
    {"assistance": "manual"}, {"call_id": "start"}, {"event": "move"},
])
def test_foreign_or_mismatched_receipts_never_advance(history, change):
    review, cp, prefix, action, after = history
    prior = review(cp, prefix)
    result = review(cp, [*prefix, dict(action, **change), after])
    assert result["status"] in ("blocked", "paused")
    assert result["verified_subgoal_ids"] == prior["verified_subgoal_ids"]
    assert result["action"] is result["observation_request"] is None


@pytest.mark.parametrize("change", [
    {"status": "timeout"}, {"status": "unknown"}, {"control_released": 1},
    {"stopped": False}, {"receiver_accepted": None},
])
def test_unresolved_call_holds_even_if_good_view_arrives(history, change):
    review, cp, prefix, action, after = history
    result = review(cp, [*prefix, dict(action, **change), after])
    assert result["status"] == "paused" and result["reason"] == "check_original_call"
    assert result["pending_call_id"] == action["call_id"]
    assert result["action"] is result["observation_request"] is None


def test_redelivery_conflict_and_second_action(history):
    review, cp, prefix, action, after = history
    receipt = [*prefix, action]
    expected = review(cp, receipt + [after])
    assert review(cp, receipt + [deepcopy(action), after, deepcopy(after)]) == expected
    for extra in (dict(action, stopped=1), dict(action, call_id="again", seq=action["seq"] + 1,
                                               related_call_id=action["call_id"])):
        result = review(cp, receipt + [extra, after])
        assert result["status"] in {"paused", "blocked"} and result["candidate_id"] is None


def test_post_action_views_require_fresh_independent_evidence(history):
    review, cp, prefix, action, after = history
    for change in (dict(frame_ref=prefix[-1]["frame_ref"]), dict(fresh_after_settle=False),
                   dict(independent_of_executor=1), dict(related_call_id=prefix[-1]["call_id"])):
        result = review(cp, [*prefix, action, dict(after, **change)])
        assert result["status"] == "paused" and result["pending_call_id"] == action["call_id"]


def test_restart_at_each_boundary_on_native_service(tmp_path):
    selected = {"water_first", "wait_and_resume", "manual_open"}
    cases = (case for case in chain_cases() if case[1] in selected)
    runs = asyncio.run(replay_effects(tmp_path, cases))
    traces = {case["case"]: case["trace"] for case in runs}
    assert traces.keys() == selected
    for i, case in enumerate(runs):
        rows = [json.loads(file.read_bytes()) for file in (tmp_path / str(i) / "journal").glob("*.json")]
        assert [r["source"] for r in rows if r["event_type"] == "tool_started"] == [TOOL] * len(case["trace"])
        assert case["trace"][-1]["status"] == "effect_verified"
        assert all(not r["real_dispatch_authorized"] and not r["physical_result_verified"] for r in case["trace"])
    actions = [r["action"]["skill"] for r in traces["water_first"] if r["action"]]
    assert actions == ["push_chair"] * 2 + ["place_drink"] * 3 + ["push_chair"]
    waiting = next(r for r in traces["wait_and_resume"] if r["status"] == "waiting")
    assert waiting["action"] is None and waiting["state"]["stored"] == 0
    assert traces["manual_open"][-1]["state"]["assistance"] == "manual_open"
