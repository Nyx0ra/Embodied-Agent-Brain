"""Journal-level contrasts for the 619 action suffix. No execution tools."""

import asyncio
from copy import deepcopy
import json

import pytest

from scene_memory.action_evidence import checked_events
from scene_memory.cup_demo import review_demo
from scene_memory.host_bridge import build_task_service
from scene_memory.task_facts import TOOL, TaskFacts
from scripts.fixture_619_effects import cup_attempt, desk_attempt
from scripts.replay_619_task_facts import replay_effects


def test_effects_reach_the_next_context_after_each_restart(tmp_path):
    runs = asyncio.run(replay_effects(tmp_path))
    traces = {run["case"]: run["trace"] for run in runs}
    assert len(traces) == len(runs) == 12
    for index, run in enumerate(runs):
        for n, result in enumerate(run["trace"], 1):
            assert len(result["fact_record_ids"]) == n
            assert result["real_dispatch_authorized"] is result["physical_result_verified"] is False
        records = [json.loads(p.read_bytes()) for p in (tmp_path / str(index) / "journal").glob("*.json")]
        tools = [r["source"] for r in records if r["event_type"] == "tool_started"]
        assert tools == [TOOL] * len(run["trace"])
    assert [r["status"] for r in traces["placed"]] == [
        "needs_observation", "candidate", "needs_observation", "effect_verified"]
    assert traces["placed"][-1]["verified_subgoal_ids"] == ["g1", "g2", "g3"]
    assert traces["white_moved"][-1]["status"] == "blocked"
    assert traces["unresolved"][-1]["status"] == "paused"
    assert traces["endpoints_only"][-1]["status"] == "needs_observation"
    assert traces["remeasured"][-2]["observation_request"]["related_call_id"] == "a4"
    assert traces["remeasured"][-1]["status"] == "effect_verified"
    for color, target in (("blue", "cup-1"), ("white", "cup-2")):
        for mode in ("retrieved", "manual"):
            trace = traces[f"{mode}_{color}"]
            if mode == "retrieved":
                assert trace[2]["status"] == "retrieval_candidate"
                assert trace[3]["status"] == "needs_observation" and not trace[3].get("location")
                assert not trace[3]["return_verified"]
            ready, pending, done = trace[-3:]
            assert ready["status"] == "pour_candidate" and ready["candidate_id"] == target
            assert pending["status"] == "needs_observation" and not pending.get("location")
            assert done["status"] == "effect_verified" and done["demonstrated_item_id"] == target
            assert done["return_verified"] is (mode == "retrieved")
            assert done["assistance"] == (None if mode == "retrieved" else "manual_return")
            assert done["physical_identity"] == "unknown"
    for name in ("identity_changed", "wrong_cup_tilted"):
        assert traces[name][-1]["status"] == "blocked"
    trace = traces["bowl_centered_later"]
    assert trace[4]["return_verified"] and trace[4]["reason"] == "bowl_not_centered"
    assert trace[4]["candidate_id"] is None and trace[5]["status"] == "pour_candidate"
    assert trace[-1]["status"] == "effect_verified"


@pytest.mark.parametrize("factory", [cup_attempt, desk_attempt])
@pytest.mark.parametrize("change", [
    dict(call_id="o1"), dict(seq=True), dict(seq=1), dict(event=None),
    dict(related_call_id="future"), dict(session_id="foreign"), dict(stale=True),
    dict(source="planner"), dict(synthetic=1), dict(real_dispatch_authorized=0),
    dict(measurement=float("inf")), dict(frame_ref=" "),
])
def test_suffix_scope_and_order(factory, change):
    state, prefix, events = factory()
    events[-1].update(change)
    with pytest.raises(ValueError):
        checked_events(state, prefix, events)


@pytest.mark.parametrize("kind,factory", [("cup", cup_attempt), ("desk", desk_attempt)])
@pytest.mark.parametrize("late", ["conflict", "prefix", "second_action"])
def test_terminal_result_revoked_on_conflicting_new_evidence(tmp_path, kind, factory, late):
    state, prefix, events = factory()
    service = build_task_service(None, tmp_path)
    try:
        session = service.agent.create_session(state["instruction"], "offline", "fixture", (TOOL,))
        facts = TaskFacts(service.agent)
        facts.bind(session, kind, state)
        for row in prefix + events:
            facts.observe(session, row)
        verified = facts.view(session)
        assert verified["status"] == "effect_verified"
        facts.observe(session, deepcopy(events[0]))
        assert facts.view(session) == verified
        row = {"conflict": dict(events[-1], fresh_after_settle=1),
               "prefix": dict(prefix[-1], call_id="late", seq=20),
               "second_action": dict(events[-2], call_id="repeat", seq=20)}[late]
        facts.observe(session, row)
        result = facts.view(session)
        assert result["status"] in {"blocked", "paused"}
        assert result["candidate_id"] is None and result["observation_request"] is None
    finally:
        asyncio.run(service.close())


def test_no_retrieval_without_candidate_or_with_protected_cup_motion():
    state, views, events = cup_attempt()
    assert review_demo(state, views[:1], events)["status"] == "blocked"
    events[0]["moved_object_ids"] = ["cup-1", "cup-2"]
    assert review_demo(state, views, events)["status"] == "blocked"
