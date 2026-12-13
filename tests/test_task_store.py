"""S15 local SQLite tests, with manual_fixture feedback only."""
from dataclasses import asdict, replace
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from scene_memory import Fact, Relation, SceneMemory
from scene_memory.planner_bridge import build_planner_request
from scene_memory.task_lifecycle import start_task, begin_step, apply_feedback, ready_steps, continuation_context

ROOT = Path(__file__).resolve().parents[1]


def store_type():
    from scene_memory.task_store import TaskRunStore
    return TaskRunStore


def initial(task_id="manual-task", plan_id="manual-plan", achievable=True):
    p = ROOT / "tests/fixtures/scene_memory"
    payload, ext = (json.loads((p/name).read_text(encoding="utf-8")) for name in ("snapshot.json", "extensions.json"))
    m = SceneMemory.from_snapshot(payload, facts=[Fact(**f) for f in ext["facts"]], relations=[Relation(**r) for r in ext["relations"]])
    q = m.query_context({"target_id": "fixture/frame-1/2"}, "room-a", 100000)
    request = build_planner_request(q, "观察杯子再描述，保留保护证据。", available_skills=("observe", "describe"))
    raw = json.dumps(dict(schema_version="semantic-plan.v1", achievable=achievable, explanation="人工开发计划",
        steps=[dict(step_id="a", skill="observe", target_id=q.selected_object_id, depends_on=[]),
               dict(step_id="b", skill="describe", target_id=q.selected_object_id, depends_on=["a"])] if achievable else []), ensure_ascii=False)
    return start_task(request, raw, task_id=task_id, plan_id=plan_id)


def event(run, step="a", attempt="attempt-a", sequence=1, status="succeeded", event_id="manual-1"):
    return dict(schema_version="task-feedback.v1", event_id=event_id, task_id=run.task_id, plan_id=run.plan_id,
                step_id=step, attempt_id=attempt, map_version=run.map_version, context_digest=run.context_digest,
                sequence=sequence, status=status, source_kind="manual_fixture", evidence_refs=["manual:s15-feedback"],
                message="人工反馈，不证明物理完成。", observed_at_ns=None)


def first_success(run):
    run = begin_step(run, "a", attempt_id="attempt-a")
    return apply_feedback(run, event(run))


def test_create_reopen_and_continue_preserves_original_context_and_sources(tmp_path):
    cls = store_type(); path = tmp_path/"tasks.sqlite3"; run = initial()
    with cls(path) as store:
        saved = store.create(run)
        assert saved.revision == 0 and saved.run == run
        first = store.save(first_success(run), expected_revision=0)
        assert first.revision == 1
    with cls(path) as store:
        loaded = store.load(run.task_id)
        assert loaded == first and ready_steps(loaded.run) == ("b",)
        next_run = begin_step(loaded.run, "b", attempt_id="attempt-b")
        next_run = apply_feedback(next_run, event(next_run, "b", "attempt-b", 2, event_id="manual-2"))
        final = store.save(next_run, expected_revision=1)
        assert final.revision == 2 and final.run.status == "reported_complete"
        context = continuation_context(final.run)
        assert context["context_json"] == run.context_json and context["raw_plan"] == run.raw_plan
        assert context["feedback_sources"] == ["manual_fixture"] and not context["physical_completion_verified"]
        facts = json.loads(context["context_json"])
        assert facts["relations"] and any(f["kind"] == "protection" for f in facts["facts"])


def test_two_connections_cas_and_current_identical_save_are_idempotent(tmp_path):
    cls = store_type(); path = tmp_path/"tasks.sqlite3"; run = initial()
    with cls(path) as first, cls(path) as second:
        first.create(run)
        a, b = first.load(run.task_id), second.load(run.task_id)
        written = first.save(begin_step(a.run, "a", attempt_id="reader-a"), expected_revision=a.revision)
        assert written.revision == 1
        with pytest.raises(ValueError): second.save(begin_step(b.run, "a", attempt_id="reader-b"), expected_revision=b.revision)
        with pytest.raises(ValueError): second.save(written.run, expected_revision=0)
        assert second.load(run.task_id) == written
        assert second.save(written.run, expected_revision=1) == written


@pytest.mark.parametrize("kind", ["rollback", "branch", "new_plan", "invalid_run", "same_id_other_request"])
def test_invalid_or_forked_write_does_not_damage_current(tmp_path, kind):
    cls = store_type(); run = initial()
    with cls(tmp_path/"tasks.sqlite3") as store:
        store.create(run)
        current = store.save(begin_step(run, "a", attempt_id="original"), expected_revision=0)
        bad = run
        if kind == "branch": bad = begin_step(run, "a", attempt_id="fork")
        if kind == "new_plan": bad = initial(plan_id="new-plan")
        if kind == "invalid_run":
            bad = replace(current.run)
            object.__setattr__(bad, "context_digest", "forged")
        if kind == "same_id_other_request":
            bad = initial(achievable=False)
        with pytest.raises(ValueError): store.save(bad, expected_revision=current.revision)
        assert store.load(run.task_id) == current


@pytest.mark.parametrize("revision", [True, False, -1, 0.0, "0", None])
def test_expected_revision_strict_type(tmp_path, revision):
    cls = store_type(); run = initial()
    with cls(tmp_path/"tasks.sqlite3") as store:
        original = store.create(run)
        with pytest.raises(ValueError): store.save(run, expected_revision=revision)
        assert store.load(run.task_id) == original


def test_create_only_initial_and_never_overwrites_task_id(tmp_path):
    cls = store_type(); run = initial()
    with cls(tmp_path/"tasks.sqlite3") as store:
        with pytest.raises(ValueError): store.create(begin_step(run, "a", attempt_id="attempt-a"))
        with pytest.raises(ValueError): store.load(run.task_id)
        original = store.create(run)
        with pytest.raises(ValueError): store.create(run)
        with pytest.raises(ValueError): store.create(initial(plan_id="other-plan"))
        assert store.load(run.task_id) == original


@pytest.mark.parametrize("status,wanted", [("failed", "needs_attention"), ("blocked", "needs_attention"), ("cancelled", "cancelled")])
def test_stopped_and_duplicate_feedback_remain_unchanged_on_reopen(tmp_path, status, wanted):
    cls = store_type(); path=tmp_path/"tasks.sqlite3"; run=initial()
    with cls(path) as store:
        store.create(run)
        begun=begin_step(run,"a",attempt_id="attempt-a")
        feedback=event(begun,status=status)
        stopped=apply_feedback(begun,feedback)
        saved=store.save(stopped,expected_revision=0)
        assert store.save(apply_feedback(stopped,feedback),expected_revision=1)==saved
    with cls(path) as store:
        loaded=store.load(run.task_id)
        assert loaded.run.status==wanted and ready_steps(loaded.run)==()
        assert loaded.run.last_sequence==1 and loaded.revision==1
        with pytest.raises(ValueError): begin_step(loaded.run,"b",attempt_id="next")


def test_not_achievable_initial_and_hostile_task_id_are_data_only(tmp_path):
    cls=store_type(); path=tmp_path/"only.sqlite3"
    task_id="../outside/'; DROP TABLE task_runs; --"
    run=initial(task_id=task_id,achievable=False)
    with cls(path) as store:
        store.create(run)
        assert store.load(task_id).run.status=="not_achievable"
        assert store.create(initial(task_id="normal")).revision==0
        assert store.load("normal").run.status=="ready"
    assert sorted(p.name for p in tmp_path.iterdir())==["only.sqlite3"]


def test_reject_unknown_existing_database_without_modifying_bytes(tmp_path):
    cls=store_type(); path=tmp_path/"foreign.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE private_data (value TEXT)")
        db.execute("INSERT INTO private_data VALUES ('unrelated')")
    before=path.read_bytes()
    with pytest.raises(ValueError): cls(path)
    assert path.read_bytes()==before
    empty=tmp_path/"preexisting-empty.sqlite3"; empty.write_bytes(b"")
    with pytest.raises(ValueError): cls(empty)
    assert empty.read_bytes()==b""


@pytest.mark.parametrize("corruption", ["bad_json","duplicate_key","nonfinite","wrong_version","extra","bad_run_type","scalar_tuple","bad_journal","wrong_digest"])
def test_tampered_payload_load_and_save_refuse_without_repair(tmp_path,corruption):
    cls=store_type(); path=tmp_path/"own.sqlite3"; run=initial()
    with cls(path) as store: store.create(run)
    with closing(sqlite3.connect(path)) as db, db:
        raw=db.execute("SELECT payload FROM task_runs WHERE task_id=?",(run.task_id,)).fetchone()[0]
        obj=json.loads(raw)
        if corruption=="bad_json": raw="{"
        elif corruption=="duplicate_key": raw=raw.replace('"schema_version":', '"schema_version":"duplicate", "schema_version":',1)
        elif corruption=="nonfinite": raw=raw[:-1]+',"invalid":NaN}'
        else:
            if corruption=="wrong_version": obj["schema_version"]="other.v1"
            if corruption=="extra": obj["extra"]=1
            if corruption=="bad_run_type": obj["run"]["task_id"]=1
            if corruption=="scalar_tuple": obj["run"]["journal"]="not-a-list"
            if corruption=="bad_journal": obj["run"]["journal"]=['{"kind":"feedback","feedback":{}}']
            if corruption=="wrong_digest": obj["run"]["context_digest"]="forged"
            raw=json.dumps(obj)
        db.execute("UPDATE task_runs SET payload=? WHERE task_id=?",(raw,run.task_id))
    with cls(path) as store:
        with pytest.raises(ValueError): store.load(run.task_id)
        with pytest.raises(ValueError): store.save(run,expected_revision=0)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT payload FROM task_runs WHERE task_id=?",(run.task_id,)).fetchone()[0]==raw


def test_failed_sql_update_rolls_back_old_payload_and_revision(tmp_path):
    cls=store_type(); path=tmp_path/"own.sqlite3"; run=initial()
    with cls(path) as store:
        original=store.create(run)
        # Real SQLite authorizer denial occurs at UPDATE, after schema/read/CAS.
        store._connection.set_authorizer(lambda op, table, *args:
            sqlite3.SQLITE_DENY if op==sqlite3.SQLITE_UPDATE and table=="task_runs" else sqlite3.SQLITE_OK)
        with pytest.raises(sqlite3.DatabaseError):
            store.save(begin_step(run,"a",attempt_id="manual"),expected_revision=0)
        store._connection.set_authorizer(None)
        assert not store._connection.in_transaction
        assert store.load(run.task_id)==original


def test_stored_task_and_closed_store_are_explicitly_validated(tmp_path):
    cls=store_type(); store=cls(tmp_path/"own.sqlite3")
    saved=store.create(initial())
    with pytest.raises(ValueError): replace(saved,revision=True)
    with pytest.raises((AttributeError,ValueError,TypeError)): saved.revision=99
    store.close(); store.close()
    with pytest.raises(ValueError): store.load(saved.run.task_id)
