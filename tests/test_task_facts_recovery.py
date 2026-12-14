"""Deterministic cold recovery on disposable synthetic journals, with no action retries.

Invariant: loss or mutation of committed evidence must not restore an earlier
candidate, certify an effect, reset an observation budget, or admit a new tail.
Healthy restarts must reconstruct the journal even without working projections.
"""
import asyncio
from contextlib import contextmanager
import json
from shutil import copytree, ignore_patterns

import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.task_facts import TOOL, TaskFacts
from scripts.fixture_619_objects import examples
from scripts.fixture_619_effects import desk_attempt
from scripts.replay_619_task_facts import read_once


@contextmanager
def host(path):
    service = build_task_service(None, path)
    try:
        yield service.agent, TaskFacts(service.agent)
    finally:
        asyncio.run(service.close())


def start(agent, facts, checkpoint):
    session = agent.create_session(checkpoint["instruction"], "offline", "fixture", (TOOL,))
    facts.bind(session, "desk", checkpoint)
    return session


@pytest.fixture
def interrupted(tmp_path):
    root = tmp_path / "original"
    state, [clear], [receipt, _] = desk_attempt()
    with host(root) as (agent, facts):
        session = start(agent, facts, state)
        facts.observe(session, clear)
        assert facts.view(session)["candidate_id"] == "cup-1"
        facts.observe(session, dict(receipt, status="timeout"))
        result = facts.view(session)
        assert result["status"] == "paused" and result["candidate_id"] is None
        return root, session.id, result["fact_record_ids"]


def assert_rejected(path, sid):
    try:
        with host(path) as (agent, facts):
            result = facts.view(agent.load_session(sid))
    except (ValueError, FileNotFoundError):
        return
    assert result["status"] == "paused" and result["candidate_id"] is None
    assert not result.get("action") and not result.get("observation_request")
    assert result["real_dispatch_authorized"] is False


@pytest.mark.parametrize("lost", [(0,), (1,), (2,), (1, 2), (0, 1, 2)])
def test_missing_records_cannot_restore_prior_clearance_or_admit_new_tail(tmp_path, interrupted, lost):
    root, sid, refs = interrupted
    damaged = copytree(root, tmp_path / "partial", ignore=ignore_patterns(*(refs[i] + ".json" for i in lost)))
    assert_rejected(damaged, sid)
    _, _, [_, terminal] = desk_attempt()
    with pytest.raises((ValueError, FileNotFoundError)):
        with host(damaged) as (agent, facts):
            facts.observe(agent.load_session(sid), terminal)


@pytest.mark.parametrize("field", ["task_id", "session_id", "id", "source"])
def test_rebinding_the_timeout_record_cannot_disguise_its_loss(tmp_path, interrupted, field):
    root, sid, refs = interrupted
    damaged = copytree(root, tmp_path / "rebound")
    file = damaged / "journal" / (refs[-1] + ".json")
    row = json.loads(file.read_bytes())
    row[field] = "foreign"
    file.write_text(json.dumps(row), encoding="utf-8")
    assert_rejected(damaged, sid)


@pytest.mark.parametrize("fault", ["invalid_json", "null_payload", "list_payload", "rewritten_outcome"])
def test_altered_content_with_intact_record_ids_never_certifies_success(tmp_path, interrupted, fault):
    root, sid, refs = interrupted
    _, _, [_, terminal] = desk_attempt()
    with host(root) as (agent, facts):
        session = agent.load_session(sid)
        facts.observe(session, terminal)
        assert facts.view(session)["status"] == "paused"
    damaged = copytree(root, tmp_path / "altered")
    file = damaged / "journal" / (refs[-1] + ".json")
    if fault == "invalid_json":
        file.write_text("{", encoding="utf-8")
    else:
        row = json.loads(file.read_bytes())
        if fault == "rewritten_outcome":
            row["payload"]["data"]["status"] = "completed"
        else:
            row["payload"] = None if fault == "null_payload" else []
        file.write_text(json.dumps(row), encoding="utf-8")
    assert_rejected(damaged, sid)


def test_altered_checkpoint_cannot_reset_an_exhausted_budget(tmp_path):
    cp, (_, _, partial) = examples("desk")
    with host(tmp_path) as (agent, facts):
        session = start(agent, facts, cp)
        facts.observe(session, partial)
        facts.observe(session, dict(partial, seq=6, call_id="o2", frame_ref="next"))
        exhausted = facts.view(session)
        assert exhausted["reason"] == "observation_budget_exhausted"
        ref = exhausted["fact_record_ids"][0]
    file = tmp_path / "journal" / (ref + ".json")
    row = json.loads(file.read_bytes())
    row["payload"]["data"]["remaining_observations"] = 3
    file.write_text(json.dumps(row), encoding="utf-8")
    assert_rejected(tmp_path, session.id)


@pytest.mark.parametrize("fault", ["missing", "truncated", "old", "foreign", "future_version"])
def test_damaged_evidence_head_cannot_restore_a_candidate(tmp_path, fault):
    root = tmp_path / "original"
    cp, (clear, _, _) = examples("desk")
    with host(root) as (agent, facts):
        session, other = [start(agent, facts, cp) for _ in range(2)]
        head = root / "task_fact_heads" / (session.id + ".json")
        old = head.read_bytes()
        for target in (session, other):
            facts.observe(target, clear)
            assert facts.view(target)["candidate_id"] == "cup-1"
    target = tmp_path / "damaged"
    if fault == "missing":
        copytree(root, target, ignore=ignore_patterns("task_fact_heads"))
    else:
        copytree(root, target)
        file = target / head.relative_to(root)
        if fault == "truncated":
            file.write_bytes(head.read_bytes()[:12])
        elif fault == "old":
            file.write_bytes(old)
        elif fault == "foreign":
            file.write_bytes((head.parent / (other.id + ".json")).read_bytes())
        else:
            data = json.loads(head.read_bytes())
            data["version"] += 1
            file.write_text(json.dumps(data), encoding="utf-8")
    assert_rejected(target, session.id)


@pytest.mark.parametrize("persisted", [False, True])
def test_interrupted_receipt_append_across_restart(tmp_path, monkeypatch, persisted):
    """A missing receipt requires reconciliation. A durable retry is idempotent."""
    state, [clear], [receipt, _] = desk_attempt()
    with host(tmp_path) as (agent, facts):
        session = start(agent, facts, state)
        facts.observe(session, clear)
        assert facts.view(session)["candidate_id"] == "cup-1"
        write = agent.memory.write

        def interrupted_write(record):
            if persisted:
                write(record)
            raise OSError("injected receipt interruption")

        with monkeypatch.context() as patch:
            patch.setattr(agent.memory, "write", interrupted_write)
            with pytest.raises(OSError, match="injected receipt"):
                facts.observe(session, receipt)
    if not persisted:
        assert_rejected(tmp_path, session.id)
        with pytest.raises((ValueError, FileNotFoundError)):
            with host(tmp_path) as (agent, facts):
                facts.observe(agent.load_session(session.id), receipt)
        return
    with host(tmp_path) as (agent, facts):
        restored = agent.load_session(session.id)
        pending = facts.view(restored)
        assert pending["status"] == "needs_observation" and pending["candidate_id"] is None
        assert pending["observation_request"]["related_call_id"] == receipt["call_id"]
        assert len(pending["fact_record_ids"]) == 3
        assert facts.observe(restored, receipt) == pending["fact_record_ids"][-1]
        assert facts.view(restored) == pending


def test_conflicting_observation_reopens_without_cached_candidate(tmp_path):
    cp, (clear, cable, _) = examples("desk")
    sid, _ = asyncio.run(read_once(tmp_path, kind="desk", checkpoint=cp))
    _, candidate = asyncio.run(read_once(tmp_path, sid=sid, observation=clear))
    assert candidate["candidate_id"] == "cup-1"
    with host(tmp_path) as (agent, facts):
        session = agent.load_session(sid)
        facts.observe(session, cable)
    with host(tmp_path) as (agent, facts):
        session = agent.load_session(sid)
        result = facts.view(session)
        assert result["status"] == "paused" and result["candidate_id"] is None
        assert not session.last_result and session.last_result_record_id is None
        assert len(result["fact_record_ids"]) == 3


def test_stale_session_cache_does_not_override_newer_journal(tmp_path):
    cp, [clear], [receipt, _] = desk_attempt()
    sid, _ = asyncio.run(read_once(tmp_path, kind="desk", checkpoint=cp))
    _, candidate = asyncio.run(read_once(tmp_path, sid=sid, observation=clear))
    assert candidate["candidate_id"] == "cup-1"
    cached = tmp_path / "sessions" / (sid + ".json")
    snapshot = cached.read_bytes()
    with host(tmp_path) as (agent, facts):
        session = agent.load_session(sid)
        facts.observe(session, receipt)
        pending = facts.view(session)
        assert pending["status"] == "needs_observation" and pending["candidate_id"] is None
    cached.write_bytes(snapshot)
    with host(tmp_path) as (agent, facts):
        session = agent.load_session(sid)
        assert not session.last_result and session.last_result_record_id is None
        assert facts.view(session) == pending


def test_two_sessions_keep_separate_budgets_after_loss_of_working_copies(tmp_path):
    cp, (_, _, partial) = examples("desk")
    root = tmp_path / "original"
    with host(root) as (agent, facts):
        first, other = [start(agent, facts, cp) for _ in range(2)]
        facts.observe(first, partial)
        ids = [first.id, other.id]
        before = [facts.view(s) for s in (first, other)]
    restored = copytree(root, tmp_path / "cold", ignore=ignore_patterns("*.md"))
    with host(restored) as (agent, facts):
        sessions = [agent.load_session(sid) for sid in ids]
        assert [facts.view(s) for s in sessions] == before
        facts.observe(sessions[0], partial)
        assert [facts.view(s)["remaining_observations"] for s in sessions] == [1, 2]
        facts.observe(sessions[0], dict(partial, seq=6, call_id="o2", frame_ref="next"))
        assert facts.view(sessions[0])["reason"] == "observation_budget_exhausted"
        assert facts.view(sessions[1]) == before[1]
