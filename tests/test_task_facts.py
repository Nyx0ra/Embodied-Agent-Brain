"""Offline integration at the native planner boundary. No V6 or dispatch provider."""
import asyncio
from types import SimpleNamespace

import pytest

from primitive_vla.contracts import ToolError

from scene_memory.host_bridge import build_task_service
from scene_memory.task_facts import TOOL, TaskFacts
from scripts.fixture_619_objects import cup_history, examples
from scripts.replay_619_task_facts import read_once, replay, replay_desk


def test_native_planning_receives_distinct_results_after_restart(tmp_path):
    cases = asyncio.run(replay(tmp_path))
    assert len({case["session_id"] for case in cases}) == 6
    for case in cases:
        initial, restored = case["initial"], case["restored"]
        assert initial["candidate_id"] is None
        assert restored["fact_record_ids"][:-1] == initial["fact_record_ids"]
        assert len(restored["fact_record_ids"]) == 2
        assert initial["real_dispatch_authorized"] is restored["real_dispatch_authorized"] is False
    for case in cases[:3]:
        assert case["initial"]["observation_request"]["related_call_id"] == "a2"
        assert case["restored"]["verified_subgoal_ids"] == ["g1", "g2"]
    assert [(c["restored"]["status"], c["restored"]["candidate_id"]) for c in cases] == [
        ("candidate", "cup-1"), ("blocked", None), ("needs_observation", None),
        ("candidate", "cup-1"), ("candidate", "cup-2"), ("needs_clarification", None)]
    for case in cases[3:]:
        assert case["restored"]["receiver_id"] == "bowl-1"
        assert case["restored"]["assistance"] == "manual_return"


@pytest.mark.parametrize("clear_next", [True, False])
def test_request_survives_two_restarts_without_replaying_actions(tmp_path, clear_next):
    state, (clear, _, partial) = examples("restore the desk")
    state["facts"]["clear_for_placement"] = True
    del state["facts"]["invalidated_by"]
    sid, first = asyncio.run(read_once(tmp_path, kind="desk", checkpoint=state))
    assert first["clear_for_placement"] is None and first["invalidated_by"] == "a2"
    _, second = asyncio.run(read_once(tmp_path, sid=sid, observation=partial))
    assert second["remaining_observations"] == 1
    _, duplicate = asyncio.run(read_once(tmp_path, sid=sid, observation=partial))
    assert second == duplicate
    request = second["observation_request"]
    fresh = dict(clear if clear_next else partial, seq=request["after_seq"] + 1,
                 frame_ref="fixture:new", call_id="o2")
    _, final = asyncio.run(read_once(tmp_path, sid=sid, observation=fresh))
    assert final["remaining_observations"] == 0 and final["observation_request"] is None
    assert final["verified_subgoal_ids"] == ["g1", "g2"]
    assert final["candidate_id"] == ("cup-1" if clear_next else None)
    assert final["status"] == ("candidate" if clear_next else "paused")


def test_conflicting_receipt_revokes_cached_candidate(tmp_path):
    state, (clear, cable, _) = examples("restore desk")
    sid, _ = asyncio.run(read_once(tmp_path, kind="desk", checkpoint=state))
    _, result = asyncio.run(read_once(tmp_path, sid=sid, observation=clear))
    assert result["candidate_id"] == "cup-1"
    service = build_task_service(None, tmp_path)
    try:
        facts = TaskFacts(service.agent)
        session = service.agent.load_session(sid)
        facts.observe(session, cable)
        assert not session.last_result and session.last_result_record_id is None
        assert facts.view(session)["candidate_id"] is None
        assert facts.view(session)["status"] == "paused"
    finally:
        asyncio.run(service.close())


@pytest.mark.parametrize("scenario,count", [("handoff", 0), ("cable", 1), ("occlusion", 2)])
def test_follow_up_source_only_called_for_outstanding_requests(tmp_path, scenario, count):
    state, (clear, cable, partial) = examples("desk")
    if scenario == "handoff":
        state["progress"][2]["control_released"] = False
    calls = []

    def respond(request):
        assert request["related_call_id"] == "a2" and request["after_station_call_id"] == "a3"
        assert request["after_seq"] == 4 + len(calls)
        assert request["allows_motion"] is False
        calls.append(request)
        if len(calls) == 1:
            return cable if scenario == "cable" else partial
        return dict(clear, call_id="o2", frame_ref="fixture:new", seq=6)

    _, readings = asyncio.run(replay_desk(tmp_path, state, respond))
    assert len(calls) == count
    assert readings[-1]["candidate_id"] == ("cup-1" if scenario == "occlusion" else None)


def test_small_desk_id_persists_through_multiple_service_restarts(tmp_path):
    history, current = cup_history("return cup")
    start = dict(history[0], search_desks={"long": "L", "small": "S"})
    long = dict(current, desk_id="L", subgoal_id="search", observed=[])
    del long["assistance"]
    small = dict(long, desk_id="S", seq=3, call_id="o3", observed=[current["observed"][0]])
    sid, initial = asyncio.run(read_once(tmp_path, kind="cup", checkpoint=start))
    assert initial["observation_request"]["desk_id"] == "L"
    _, after = asyncio.run(read_once(tmp_path, sid=sid, observation=long))
    assert after["observation_request"]["desk_id"] == "S"
    _, found = asyncio.run(read_once(tmp_path, sid=sid, observation=small))
    assert found["status"] == "retrieval_candidate" and found["candidate_id"] == "cup-1"
    current["observed"][0]["id"] = "different-blue"
    _, result = asyncio.run(read_once(tmp_path, sid=sid, observation=dict(current, seq=4, call_id="o4")))
    assert result["candidate_id"] is None and result["reason"] == "object_identity_conflict"


def test_sessions_with_identical_external_ids_remain_independent(tmp_path):
    history, current = cup_history("return cup")
    service = build_task_service(None, tmp_path)
    try:
        agent = service.agent
        facts = TaskFacts(agent)
        sessions = [agent.create_session("return cup", "offline", "fixture", (TOOL,)) for _ in history]
        for session, past in zip(sessions, history):
            facts.bind(session, "cup", past)
            facts.observe(session, current)
        history[0]["visible_cups"].clear()
        current["observed"].clear()
        assert [facts.view(s)["candidate_id"] for s in sessions] == ["cup-1", "cup-2", None]
        with pytest.raises(ValueError):
            facts.bind(sessions[0], "cup", history[1])
        sessions[0].goal = "changed"
        with pytest.raises(ValueError):
            facts.view(sessions[0])
    finally:
        asyncio.run(service.close())


def test_scope_and_tool_write_boundary(tmp_path):
    state, rows = examples("desk")
    service = build_task_service(None, tmp_path)
    try:
        agent = service.agent
        facts = TaskFacts(agent)
        session = agent.create_session("desk", "offline", "fixture", (TOOL,))
        with pytest.raises(ValueError):
            facts.observe(session, rows[0])
        for changes in (dict(instruction="other"), dict(synthetic=False), dict(real_dispatch_authorized=True)):
            with pytest.raises(ValueError):
                facts.bind(session, "desk", dict(state, **changes))
        # A native call made before binding can leave a failed snapshot with no result.
        session.last_result = {"name": TOOL, "status": "failed", "result": None}
        facts.bind(session, "desk", state)
        assert session.last_result == {}
        for changes in (dict(source="unknown"), dict(scene_version="old"), dict(task_id="other"),
                        dict(real_dispatch_authorized=True), dict(seq=float("nan"))):
            with pytest.raises(ValueError):
                facts.observe(session, dict(rows[0], **changes))
        context = SimpleNamespace(session_id=session.id, task_id=session.task_id, robot_id=session.robot_id)
        with pytest.raises(ToolError):
            asyncio.run(facts.execute(rows[0], context))
        context.task_id = "foreign"
        with pytest.raises(ToolError):
            asyncio.run(facts.execute({}, context))
        assert facts.view(session)["remaining_observations"] == 2
    finally:
        asyncio.run(service.close())
