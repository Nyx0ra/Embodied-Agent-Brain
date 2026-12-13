"""Pure offline high-level task records; accepted feedback is not physical success.

Original request/plan and journal entries are immutable strings. Every boundary
checks their current values; bounded internal caches reuse validation of identical
values. Cached data are immutable and mutable results are always detached. Digests
do not authenticate a platform or establish a global task-ID registry.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from scene_memory.planner_bridge import PlannerRequest, TaskPlan, parse_task_plan


def _text(value: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonblank original string")
    return value


def _json(raw: str):
    _text(raw)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("non-finite JSON constant")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    json.dumps(value, allow_nan=False)
    return value


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class _StrictFrozen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class TaskFeedback(_StrictFrozen):
    schema_version: Literal["task-feedback.v1"]
    event_id: str
    task_id: str
    plan_id: str
    step_id: str
    attempt_id: str
    map_version: str
    context_digest: str
    sequence: int = Field(gt=0)
    status: Literal["running", "succeeded", "failed", "blocked", "cancelled"]
    source_kind: Literal["manual_fixture", "cached_execution"]
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    message: str
    observed_at_ns: int | None = Field(ge=0)

    _strings = field_validator("event_id", "task_id", "plan_id", "step_id", "attempt_id",
                               "map_version", "context_digest", "message")(_text)

    @field_validator("evidence_refs", mode="before")
    @classmethod
    def freeze_refs(cls, value):
        # List and tuple are explicit accepted containers; scalar values never coerce.
        if type(value) not in (list, tuple):
            raise ValueError("evidence_refs must be a list or tuple of original strings")
        for item in value:
            _text(item)
        if len(value) != len(set(value)):
            raise ValueError("duplicate evidence reference")
        return tuple(value)


class _Begin(_StrictFrozen):
    kind: Literal["begin"]
    step_id: str
    attempt_id: str

    _strings = field_validator("step_id", "attempt_id")(_text)


class ReviewedObservation(_StrictFrozen):
    """Caller-declared review sidecar; no identity or visual-semantic authentication.

    Original context references stay literal, including historical paths. The
    single current image_path must be exactly the feedback's sole evidence ref.
    This sidecar is not part of TaskRun/TaskFeedback or persisted by their store.
    """
    schema_version: Literal["reviewed-observation.v1"]
    event_id: str
    task_id: str
    plan_id: str
    step_id: str
    attempt_id: str
    map_version: str
    context_digest: str
    binding_digest: str
    target_id: str
    context_evidence_refs: tuple[str, ...] = Field(min_length=1)
    image_path: str
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    review_status: Literal["approved", "unknown", "rejected"]
    reviewer: str
    source_refs: tuple[str, ...] = Field(min_length=1)
    review_basis: str

    _strings = field_validator("event_id", "task_id", "plan_id", "step_id", "attempt_id",
        "map_version", "context_digest", "binding_digest", "target_id", "image_path", "reviewer", "review_basis")(_text)

    @field_validator("context_evidence_refs", "source_refs", mode="before")
    @classmethod
    def freeze_refs(cls, value):
        if type(value) not in (list, tuple):
            raise ValueError("review references must be a list or tuple of original strings")
        for item in value:
            _text(item)
        if len(value) != len(set(value)):
            raise ValueError("duplicate review reference")
        return tuple(value)


@dataclass(frozen=True)
class StepProgress:
    step_id: str
    status: str
    attempt_id: str | None


@dataclass(frozen=True)
class TaskRun:
    task_id: str
    plan_id: str
    instruction: str
    context_json: str
    available_skills: tuple[str, ...]
    raw_plan: str
    context_digest: str
    map_version: str
    binding_digest: str
    journal: tuple[str, ...] = ()
    schema_version: str = "task-run.v1"

    def __post_init__(self):
        _checked(self)

    @property
    def status(self) -> str:
        return _checked(self).status

    @property
    def last_sequence(self) -> int:
        return len(_checked(self).feedbacks)

    @property
    def feedback_sources(self) -> tuple[str, ...]:
        return _checked(self).feedback_sources

    @property
    def step_states(self) -> tuple[StepProgress, ...]:
        return tuple(StepProgress(*step) for step in _checked(self).steps)

    @property
    def active_step_id(self) -> str | None:
        return _checked(self).active_step

    @property
    def plan(self) -> TaskPlan:
        return TaskPlan.model_validate_json(_checked(self).plan_json)


@dataclass
class _State:
    plan: TaskPlan
    status: str
    progress: dict[str, str]
    attempts: dict[str, str]
    active_step: str | None
    feedbacks: list[TaskFeedback]


@dataclass(frozen=True)
class _ValidatedState:
    """Only strings, tuples and scalars escape into the private cache."""
    plan_json: str
    status: str
    progress: tuple[tuple[str, str], ...]
    attempts: tuple[tuple[str, str], ...]
    active_step: str | None
    feedbacks: tuple[str, ...]
    feedback_sources: tuple[str, ...]
    steps: tuple[tuple[str, str, str | None], ...]
    ready_steps: tuple[str, ...]

    def mutable_copy(self) -> _State:
        # _apply_begin/_apply_event must never receive a cached mutable state.
        return _State(TaskPlan.model_validate_json(self.plan_json), self.status,
                      dict(self.progress), dict(self.attempts), self.active_step,
                      [_feedback(raw) for raw in self.feedbacks])


_RUN_FIELDS = tuple(field.name for field in fields(TaskRun))


def _run_values(run: TaskRun) -> tuple | None:
    if type(run) is not TaskRun or run.schema_version != "task-run.v1":
        raise ValueError("expected task-run.v1 TaskRun")
    values = tuple(getattr(run, key) for key in _RUN_FIELDS)
    # Check exact immutable types BEFORE hashing. Unusual legacy-accepted types
    # take the original uncached validator, never caller-defined equality/hash.
    for key, value in zip(_RUN_FIELDS, values):
        if key in ("available_skills", "journal"):
            if type(value) is not tuple:
                raise ValueError("skills and journal must be immutable tuples")
            for item in value:
                if type(item) is not str:
                    return None
                _text(item)
        else:
            if type(value) is not str:
                return None
            _text(value)
    return values


def _parse_plan(instruction, context_json, skills, raw_plan):
    request = PlannerRequest(instruction, context_json, skills)
    plan = parse_task_plan(request, raw_plan)
    return plan.model_dump_json(), _json(context_json)["snapshot_metadata"]["map_version"]


@lru_cache(maxsize=8)
def _cached_plan(instruction, context_json, skills, raw_plan):
    return _parse_plan(instruction, context_json, skills, raw_plan)


def _validated_plan(instruction, context_json, skills, raw_plan):
    for value in (instruction, context_json, raw_plan):
        _text(value)
    if type(skills) is not tuple:
        raise ValueError("skills must be an immutable tuple")
    if any(type(skill) is not str for skill in skills):
        return _parse_plan(instruction, context_json, skills, raw_plan)
    return _cached_plan(instruction, context_json, skills, raw_plan)


@lru_cache(maxsize=16)
def _cached_run_state(values):
    # Validate a detached raw snapshot, not a mutable alias to the caller's run.
    snapshot = object.__new__(TaskRun)
    for key, value in zip(_RUN_FIELDS, values):
        object.__setattr__(snapshot, key, value)
    return _freeze_state(_validate_run(snapshot))


def _freeze_state(state: _State) -> _ValidatedState:
    return _ValidatedState(
        state.plan.model_dump_json(), state.status, tuple(state.progress.items()),
        tuple(state.attempts.items()), state.active_step,
        tuple(event.model_dump_json() for event in state.feedbacks),
        tuple(dict.fromkeys(event.source_kind for event in state.feedbacks)),
        tuple((step.step_id, state.progress[step.step_id], state.attempts.get(step.step_id))
              for step in state.plan.steps), _ready(state))


def _checked(run: TaskRun) -> _ValidatedState:
    values = _run_values(run)
    return _freeze_state(_validate_run(run)) if values is None else _cached_run_state(values)


def _check(run: TaskRun) -> _State:
    """Return a mutable detached view for transitions and outward serialization."""
    return _checked(run).mutable_copy()


def _binding(task_id, plan_id, instruction, context_json, skills, raw_plan):
    return sha256(_encode([task_id, plan_id, instruction, context_json, skills, raw_plan]).encode("utf-8")).hexdigest()


def _feedback(value) -> TaskFeedback:
    if isinstance(value, TaskFeedback):
        value = value.model_dump(mode="python")  # Revalidate model_copy/model_construct bypasses.
    elif isinstance(value, str):
        value = _json(value)
    return TaskFeedback.model_validate(value)


def _ready(state: _State) -> tuple[str, ...]:
    if state.status != "ready" or state.active_step is not None:
        return ()
    return tuple(step.step_id for step in state.plan.steps if state.progress[step.step_id] == "pending"
                 and all(state.progress[dependency] == "succeeded" for dependency in step.depends_on))


def _apply_begin(state: _State, step_id: str, attempt_id: str):
    _text(step_id)
    _text(attempt_id)
    if step_id not in _ready(state) or attempt_id in state.attempts.values():
        raise ValueError("step not ready, active/stopped run, or reused attempt ID")
    state.progress[step_id] = "running"
    state.attempts[step_id] = attempt_id
    state.active_step = step_id
    state.status = "running"


def _apply_event(run: TaskRun, state: _State, event: TaskFeedback):
    if event.task_id != run.task_id or event.plan_id != run.plan_id:
        raise ValueError("feedback task/plan mismatch")
    if event.map_version != run.map_version or event.context_digest != run.context_digest:
        raise ValueError("feedback map/context mismatch")
    if state.status != "running" or state.active_step != event.step_id or state.attempts.get(event.step_id) != event.attempt_id:
        raise ValueError("feedback does not match an active begun step/attempt")
    if event.sequence != len(state.feedbacks) + 1:
        raise ValueError("feedback sequence must advance by exactly one")
    if any(old.event_id == event.event_id for old in state.feedbacks):
        raise ValueError("duplicate event stored in journal")
    state.feedbacks.append(event)
    if event.status == "running":
        return
    state.progress[event.step_id] = event.status
    state.active_step = None
    if event.status in ("failed", "blocked"):
        state.status = "needs_attention"
    elif event.status == "cancelled":
        state.status = "cancelled"
    else:
        state.status = "reported_complete" if all(v == "succeeded" for v in state.progress.values()) else "ready"


def _validate_run(run: TaskRun) -> _State:
    if type(run) is not TaskRun or run.schema_version != "task-run.v1":
        raise ValueError("expected task-run.v1 TaskRun")
    for key in ("task_id", "plan_id", "instruction", "context_json", "raw_plan", "context_digest", "map_version", "binding_digest"):
        _text(getattr(run, key))
    if type(run.available_skills) is not tuple or type(run.journal) is not tuple:
        raise ValueError("skills and journal must be immutable tuples")
    plan_json, map_version = _validated_plan(run.instruction, run.context_json, run.available_skills, run.raw_plan)
    plan = TaskPlan.model_validate_json(plan_json)
    if run.context_digest != sha256(run.context_json.encode("utf-8")).hexdigest():
        raise ValueError("original context digest mismatch")
    if run.map_version != map_version:
        raise ValueError("run map version mismatch")
    if run.binding_digest != _binding(run.task_id, run.plan_id, run.instruction, run.context_json, run.available_skills, run.raw_plan):
        raise ValueError("original task/plan/request binding mismatch")
    state = _State(plan, "ready" if plan.achievable else "not_achievable",
                   {s.step_id: "pending" for s in plan.steps}, {}, None, [])
    for raw in run.journal:
        record = _json(raw)
        if not isinstance(record, dict):
            raise ValueError("journal record must be an object")
        if record.get("kind") == "begin":
            begin = _Begin.model_validate(record)
            _apply_begin(state, begin.step_id, begin.attempt_id)
        elif record.get("kind") == "feedback" and set(record) == {"kind", "feedback"}:
            _apply_event(run, state, _feedback(record["feedback"]))
        else:
            raise ValueError("invalid journal record")
    return state


def start_task(request: PlannerRequest, raw_plan: str, *, task_id: str, plan_id: str) -> TaskRun:
    if not isinstance(request, PlannerRequest):
        raise ValueError("request must be a PlannerRequest")
    _text(task_id)
    _text(plan_id)
    _text(raw_plan)
    instruction, context_json, skills = request.instruction, request.context_json, request.available_skills
    _, map_version = _validated_plan(instruction, context_json, skills, raw_plan)
    return TaskRun(task_id, plan_id, instruction, context_json, skills, raw_plan,
                   sha256(context_json.encode("utf-8")).hexdigest(), map_version,
                   _binding(task_id, plan_id, instruction, context_json, skills, raw_plan))


def ready_steps(run: TaskRun) -> tuple[str, ...]:
    return _checked(run).ready_steps


def begin_step(run: TaskRun, step_id: str, *, attempt_id: str) -> TaskRun:
    state = _check(run)
    _apply_begin(state, step_id, attempt_id)
    record = _encode({"kind": "begin", "step_id": step_id, "attempt_id": attempt_id})
    return replace(run, journal=run.journal + (record,))


def apply_feedback(run: TaskRun, feedback: TaskFeedback | dict | str) -> TaskRun:
    state = _check(run)
    event = _feedback(feedback)
    for previous in state.feedbacks:
        if previous.event_id == event.event_id:
            if previous != event:
                raise ValueError("conflicting duplicate event ID")
            return run  # Exact duplicates are harmless even after completion or later events.
    _apply_event(run, state, event)
    record = _encode({"kind": "feedback", "feedback": event.model_dump(mode="json")})
    return replace(run, journal=run.journal + (record,))


def apply_reviewed_observation_feedback(run: TaskRun, feedback: TaskFeedback | dict | str,
                                       *, review: ReviewedObservation | dict) -> TaskRun:
    """Admit only caller-reviewed observe success against current local image bytes.

    Explicit opt-in content checks, not a global gate: apply_feedback remains a
    caller-declared journal API. A valid image, matching IDs and approved claim
    do not prove scene/target semantics, human identity, capture time or physical
    completion. Read/hash/decode use one byte snapshot at this call; subsequent
    file changes are not tracked. Keep the review and admitted bytes separately
    if durable audit is needed; the unchanged TaskRun/store retains neither.

    Even exact duplicate events are rechecked against current bytes/review;
    when still valid they retain apply_feedback's original idempotence.
    """
    state = _check(run)
    event = _feedback(feedback)
    step = next((s for s in state.plan.steps if s.step_id == event.step_id), None)
    if event.status != "succeeded" or step is None or step.skill != "observe":
        raise ValueError("reviewed observation entry accepts only observe succeeded")
    # Reuse every original binding, dependency, stop, sequence and duplicate rule.
    # The candidate is immutable/local and is never returned on admission failure.
    candidate = apply_feedback(run, event)
    if isinstance(review, ReviewedObservation):
        review = review.model_dump(mode="python")
    checked = ReviewedObservation.model_validate(review)
    for field in ("event_id", "task_id", "plan_id", "step_id", "attempt_id", "map_version", "context_digest"):
        if getattr(checked, field) != getattr(event, field):
            raise ValueError("review/feedback binding mismatch: " + field)
    if checked.binding_digest != run.binding_digest or checked.target_id != step.target_id:
        raise ValueError("review original run/step target mismatch")
    original_object = next(o for o in _json(run.context_json)["objects"] if o["object_id"] == step.target_id)
    if checked.context_evidence_refs != tuple(original_object["evidence_refs"]):
        raise ValueError("review original context evidence mismatch")
    if event.evidence_refs != (checked.image_path,):
        raise ValueError("review image must match the sole original feedback evidence reference")
    if checked.review_status != "approved":
        raise ValueError("observation review is not approved")
    path = Path(checked.image_path)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("review image must be an absolute local file path")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError("review image bytes are not readable") from error
    if not data:
        raise ValueError("review image bytes are empty")
    if sha256(data).hexdigest() != checked.image_sha256:
        raise ValueError("review image SHA256 mismatch")
    # Lazy import leaves the original no-IO journal API's dependencies unchanged.
    from PIL import Image
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("review image is not decodable") from error
    return candidate


def continuation_context(run: TaskRun) -> dict:
    state = _check(run)
    return {"schema_version": run.schema_version, "task_id": run.task_id, "plan_id": run.plan_id,
            "instruction": run.instruction, "available_skills": list(run.available_skills),
            "context_json": run.context_json, "context_digest": run.context_digest, "map_version": run.map_version,
            "raw_plan": run.raw_plan, "plan": state.plan.model_dump(mode="json"), "status": state.status,
            "ready_steps": list(_ready(state)), "active_step_id": state.active_step,
            "step_states": [{"step_id": step.step_id, "status": state.progress[step.step_id],
                             "attempt_id": state.attempts.get(step.step_id)} for step in state.plan.steps],
            "last_sequence": len(state.feedbacks), "feedback_sources": list(dict.fromkeys(f.source_kind for f in state.feedbacks)),
            "feedback_records": [f.model_dump(mode="json") for f in state.feedbacks],
            "evidence_scope": "Caller-declared feedback only; no platform authentication or physical verification",
            "physical_completion_verified": False}


__all__ = ["TaskFeedback", "TaskRun", "StepProgress", "ReviewedObservation", "start_task", "ready_steps", "begin_step", "apply_feedback", "apply_reviewed_observation_feedback", "continuation_context"]
