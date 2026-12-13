"""S14 offline lifecycle tests; every new feedback is an explicit manual fixture."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scene_memory import Fact, Relation, SceneMemory
from scene_memory.planner_bridge import build_planner_request

ROOT = Path(__file__).resolve().parents[1]


def api():
    from scene_memory import task_lifecycle
    return task_lifecycle


def inputs(achievable=True):
    path = ROOT / "tests/fixtures/scene_memory"
    snapshot = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
    ext = json.loads((path / "extensions.json").read_text(encoding="utf-8"))
    m = SceneMemory.from_snapshot(snapshot, facts=[Fact(**f) for f in ext["facts"]],
                                  relations=[Relation(**r) for r in ext["relations"]])
    q = m.query_context({"target_id": "fixture/frame-1/2"}, "room-a", 100000)
    req = build_planner_request(q, "观察并描述指定杯子，避开保护物。", available_skills=("observe", "describe"))
    raw = json.dumps({"schema_version": "semantic-plan.v1", "achievable": achievable, "explanation": "人工开发计划。",
        "steps": [{"step_id": "a", "skill": "observe", "target_id": q.selected_object_id, "depends_on": []},
                  {"step_id": "b", "skill": "describe", "target_id": q.selected_object_id, "depends_on": ["a"]}] if achievable else []}, ensure_ascii=False)
    return req, raw


def started(achievable=True):
    req, raw = inputs(achievable)
    return api().start_task(req, raw, task_id="task-A", plan_id="plan-A")


def active():
    return api().begin_step(started(), "a", attempt_id="attempt-a")


def feedback(run, **changes):
    fields = dict(schema_version="task-feedback.v1", event_id="event-1", task_id=run.task_id,
                  plan_id=run.plan_id, step_id="a", attempt_id="attempt-a", map_version=run.map_version,
                  context_digest=run.context_digest, sequence=1, status="succeeded", source_kind="manual_fixture",
                  evidence_refs=["manual:feedback-1"], message="人工开发反馈，不证明物理执行。", observed_at_ns=None)
    fields.update(changes)
    return fields


def test_two_steps_only_reported_complete_and_success_opens_dependency():
    a = api()
    run0 = started()
    assert run0.status == "ready" and a.ready_steps(run0) == ("a",)
    run1 = a.begin_step(run0, "a", attempt_id="attempt-a")
    assert run0.status == "ready" and run1.status == "running"
    assert a.ready_steps(run1) == ()
    run2 = a.apply_feedback(run1, feedback(run1))
    assert a.ready_steps(run2) == ("b",) and run2.status == "ready"
    run3 = a.begin_step(run2, "b", attempt_id="attempt-b")
    run4 = a.apply_feedback(run3, feedback(run3, event_id="event-2", step_id="b", attempt_id="attempt-b", sequence=2))
    assert run4.status == "reported_complete" and run4.last_sequence == 2
    assert a.ready_steps(run4) == () and run4.feedback_sources == ("manual_fixture",)
    assert a.continuation_context(run4)["physical_completion_verified"] is False


def test_running_then_success_and_exact_duplicate_are_idempotent():
    a = api(); run = active()
    event = feedback(run, status="running")
    running = a.apply_feedback(run, event)
    assert running.status == "running" and running.last_sequence == 1
    assert a.apply_feedback(running, event) == running
    done = a.apply_feedback(running, feedback(run, event_id="event-2", sequence=2))
    assert done.last_sequence == 2 and a.ready_steps(done) == ("b",)
    assert a.apply_feedback(done, event) == done  # Old exact event is harmless after later progress.


@pytest.mark.parametrize("status,expected", [("failed", "needs_attention"), ("blocked", "needs_attention"), ("cancelled", "cancelled")])
def test_stop_states_never_continue_or_revive(status, expected):
    a = api(); run = active(); event = feedback(run, status=status)
    stopped = a.apply_feedback(run, event)
    assert stopped.status == expected and a.ready_steps(stopped) == ()
    assert a.apply_feedback(stopped, event) == stopped
    with pytest.raises(ValueError): a.begin_step(stopped, "b", attempt_id="attempt-b")
    with pytest.raises(ValueError): a.begin_step(stopped, "a", attempt_id="retry-a")
    with pytest.raises(ValueError): a.apply_feedback(stopped, feedback(run, event_id="late", sequence=2))


def test_not_achievable_is_never_complete_or_startable():
    a = api(); run = started(False)
    assert run.status == "not_achievable" and a.ready_steps(run) == ()
    assert a.continuation_context(run)["feedback_records"] == []
    with pytest.raises(ValueError): a.begin_step(run, "a", attempt_id="attempt-a")
    with pytest.raises(ValueError): a.apply_feedback(run, feedback(run))


@pytest.mark.parametrize("field,value", [("task_id", "other"), ("plan_id", "other"), ("step_id", "b"),
    ("attempt_id", "old-attempt"), ("map_version", "old-map"), ("context_digest", "other-context"),
    ("sequence", 2), ("sequence", 0), ("sequence", -1), ("sequence", True), ("sequence", 1.0),
    ("status", "arrived"), ("source_kind", "real_robot"), ("evidence_refs", []),
    ("evidence_refs", ["same", "same"]), ("evidence_refs", [1]), ("message", " "),
    ("observed_at_ns", -1), ("observed_at_ns", True), ("observed_at_ns", 1.5), ("event_id", " "),
    ("schema_version", "other.v1"), ("extra", 1)])
def test_strict_feedback_rejects_wrong_binding_order_or_field_types(field, value):
    a = api(); run = active()
    with pytest.raises(ValueError): a.apply_feedback(run, feedback(run, **{field: value}))
    assert run.last_sequence == 0 and run.status == "running"


def test_no_begin_unmet_dependencies_and_one_active_are_rejected():
    a = api(); run = started()
    with pytest.raises(ValueError): a.apply_feedback(run, feedback(run))
    with pytest.raises(ValueError): a.begin_step(run, "b", attempt_id="attempt-b")
    with pytest.raises(ValueError): a.begin_step(run, "outside", attempt_id="attempt-b")
    run = a.begin_step(run, "a", attempt_id="attempt-a")
    with pytest.raises(ValueError): a.begin_step(run, "a", attempt_id="attempt-a")
    with pytest.raises(ValueError): a.begin_step(run, "b", attempt_id="attempt-b")
    with pytest.raises(ValueError): a.begin_step(started(), "a", attempt_id=" ")


def test_conflicting_duplicate_and_sequence_rollback_are_rejected():
    a = api(); run = active(); event = feedback(run, status="running")
    run = a.apply_feedback(run, event)
    with pytest.raises(ValueError): a.apply_feedback(run, {**event, "message": "changed"})
    with pytest.raises(ValueError): a.apply_feedback(run, {**event, "event_id": "new-id"})
    with pytest.raises(ValueError): a.apply_feedback(run, {**event, "event_id": "new-id", "sequence": 3})


def test_continuation_preserves_context_plan_sources_and_has_no_alias():
    a = api(); req, raw = inputs(); run = a.start_task(req, raw, task_id="task-A", plan_id="plan-A")
    assert run.context_json == req.context_json and run.raw_plan == raw
    assert run.context_digest == sha256(req.context_json.encode("utf-8")).hexdigest()
    run = a.begin_step(run, "a", attempt_id="attempt-a")
    event = feedback(run); original_event = deepcopy(event)
    run = a.apply_feedback(run, event)
    event["evidence_refs"].append("manual:mutated")
    event["status"] = "failed"
    context = a.continuation_context(run)
    assert context["context_json"] == req.context_json
    original = json.loads(context["context_json"])
    assert any(f["kind"] == "protection" for f in original["facts"]) and original["relations"]
    assert context["feedback_records"][0] == original_event
    assert context["feedback_records"][0]["observed_at_ns"] is None
    context["plan"]["steps"][0]["skill"] = "grasp"
    context["feedback_records"][0]["evidence_refs"].append("manual:alias")
    assert a.continuation_context(run)["plan"]["steps"][0]["skill"] == "observe"
    assert a.continuation_context(run)["feedback_records"][0] == original_event
    with pytest.raises((AttributeError, ValueError, TypeError)): run.raw_plan = "changed"


@pytest.mark.parametrize("field,value", [("task_id", "other-task"), ("plan_id", "other-plan"),
    ("context_digest", "wrong"), ("map_version", "wrong"), ("raw_plan", "{}"), ("available_skills", ["observe"]),
    ("schema_version", "other.v1"), ("journal", ('{"kind":"feedback","feedback":{}}',))])
def test_public_run_construction_cannot_bypass_binding_or_state(field, value):
    run = active()
    with pytest.raises(ValueError): replace(run, **{field: value})


def test_consumer_revalidates_bypassed_public_constructs():
    a = api(); run = active()
    object.__setattr__(run, "context_digest", "forged")  # Deliberately bypass frozen dataclass.
    for consumer in (a.ready_steps, a.continuation_context):
        with pytest.raises(ValueError): consumer(run)
    with pytest.raises(ValueError): a.begin_step(run, "a", attempt_id="new")
    with pytest.raises(ValueError): a.apply_feedback(run, feedback(run))


def test_feedback_model_revalidated_and_nested_refs_frozen():
    a = api(); run = active(); raw = feedback(run)
    parsed = a.TaskFeedback.model_validate(raw)
    raw["evidence_refs"].append("changed")
    assert parsed.evidence_refs == ("manual:feedback-1",)
    forged = parsed.model_copy(update={"sequence": True})
    with pytest.raises(ValueError): a.apply_feedback(run, forged)


def test_manual_source_is_declared_only_and_no_timestamp_is_invented():
    a = api(); run = active()
    run = a.apply_feedback(run, feedback(run))
    context = a.continuation_context(run)
    assert context["feedback_sources"] == ["manual_fixture"]
    assert context["physical_completion_verified"] is False
    assert context["feedback_records"][0]["observed_at_ns"] is None


@pytest.mark.parametrize("kind", ["blank_task", "blank_plan", "bad_raw", "unknown_skill"])
def test_start_revalidates_plan_and_identifiers(kind):
    a = api(); req, raw = inputs(); task_id, plan_id = "task-A", "plan-A"
    if kind == "blank_task": task_id = " "
    if kind == "blank_plan": plan_id = " "
    if kind == "bad_raw": raw = "{}"
    if kind == "unknown_skill": raw = raw.replace('"observe"', '"grasp"')
    with pytest.raises(ValueError): a.start_task(req, raw, task_id=task_id, plan_id=plan_id)


def test_two_independently_ready_steps_cannot_both_be_active():
    a = api(); req, raw = inputs(); plan = json.loads(raw)
    plan["steps"][1]["depends_on"] = []
    run = a.start_task(req, json.dumps(plan), task_id="task-A", plan_id="plan-A")
    assert a.ready_steps(run) == ("a", "b")
    run = a.begin_step(run, "a", attempt_id="attempt-a")
    with pytest.raises(ValueError): a.begin_step(run, "b", attempt_id="attempt-b")


def test_public_journal_cannot_inject_valid_success_without_begin():
    run = started()
    entry = json.dumps({"kind": "feedback", "feedback": feedback(run)})
    with pytest.raises(ValueError): replace(run, journal=(entry,))


def test_completion_accepts_exact_duplicate_only_and_attempt_ids_cannot_be_reused():
    a = api(); run = active()
    run = a.apply_feedback(run, feedback(run))
    with pytest.raises(ValueError): a.begin_step(run, "b", attempt_id="attempt-a")
    run = a.begin_step(run, "b", attempt_id="attempt-b")
    last = feedback(run, event_id="event-2", step_id="b", attempt_id="attempt-b", sequence=2)
    run = a.apply_feedback(run, last)
    assert run.status == "reported_complete" and a.apply_feedback(run, last) == run
    with pytest.raises(ValueError): a.apply_feedback(run, {**last, "event_id": "late", "sequence": 3})
