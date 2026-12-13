"""Caller-declared single-object observation workflows, independent of generic plans.

No language inference, IO, model/robot calls, or new TaskRun/store fields.
The digest detects inconsistent request/policy data; it authenticates no capability.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json

from scene_memory.planner_bridge import PlannerRequest, TaskPlan, parse_task_plan
from scene_memory.task_lifecycle import TaskRun, start_task


def _text(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected an original nonblank string")
    return value


def _skills(value):
    if type(value) is not tuple or any(type(skill) is not str for skill in value):
        raise ValueError("required_skills must be an original tuple of strings")
    if value not in (("observe",), ("observe", "describe")):
        raise ValueError("only explicit observe or observe-then-describe is supported")
    return value


def _checked_request(request):
    if type(request) is not PlannerRequest:
        raise ValueError("request must be an original PlannerRequest")
    try:
        instruction, context, catalog = request.instruction, request.context_json, request.available_skills
    except AttributeError as error:
        raise ValueError("incomplete PlannerRequest") from error
    _text(instruction)
    _text(context)
    if type(catalog) is not tuple or any(type(skill) is not str for skill in catalog):
        raise ValueError("available_skills must be an original tuple of strings")
    return PlannerRequest(instruction, context, catalog)


@dataclass(frozen=True, slots=True)
class TaskRequirements:
    request_digest: str
    selected_object_id: str
    required_skills: tuple[str, ...]

    def __post_init__(self):
        _text(self.request_digest)
        if len(self.request_digest) != 64 or any(c not in "0123456789abcdef" for c in self.request_digest):
            raise ValueError("request_digest must be a lowercase SHA256 hex string")
        _text(self.selected_object_id)
        _skills(self.required_skills)


def build_task_requirements(request: PlannerRequest, *, required_skills: tuple[str, ...]) -> TaskRequirements:
    checked = _checked_request(request)
    required = _skills(required_skills)
    if not all(skill in checked.available_skills for skill in required):
        raise ValueError("required observation skill is not declared")
    selected = json.loads(checked.context_json)["selected_object_id"]
    # Bind original bytes/ordering and the explicit policy, so a valid-policy swap is detected too.
    payload = {"instruction": checked.instruction, "context_json": checked.context_json,
        "available_skills": list(checked.available_skills), "selected_object_id": selected,
        "required_skills": list(required)}
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError) as error:
        raise ValueError("request/policy binding cannot be encoded") from error
    return TaskRequirements(sha256(encoded).hexdigest(), selected, required)


def _bound(request, requirements):
    checked = _checked_request(request)
    if type(requirements) is not TaskRequirements:
        raise ValueError("requirements must be an original TaskRequirements")
    try:
        copied = TaskRequirements(requirements.request_digest, requirements.selected_object_id, requirements.required_skills)
    except AttributeError as error:
        raise ValueError("incomplete TaskRequirements") from error
    expected = build_task_requirements(checked, required_skills=copied.required_skills)
    if copied != expected:
        raise ValueError("requirements do not match the original request/catalog/selected object/workflow")
    return checked, expected


def build_required_messages(request: PlannerRequest, requirements: TaskRequirements) -> list[dict[str, str]]:
    checked, bound = _bound(request, requirements)
    messages = deepcopy(checked.messages())
    explicit = json.dumps({"selected_object_id": bound.selected_object_id,
        "required_skills": list(bound.required_skills)}, ensure_ascii=False, allow_nan=False)
    messages[0]["content"] += (
        "\n【调用方明确选择的单目标观察工作流】" + explicit +
        "\nachievable=true时步骤数量与required_skills完全一致，逐位skill顺序完全匹配；"
        "每个target_id只能为上述selected_object_id。后一步depends_on必须依赖前一步成功，不能仅靠数组顺序；"
        "step_id由你选择合法唯一字符串。不可行时achievable=false且steps为空，不输出替代/额外步骤。"
        "此约束是调用方明确工作流，不是上下文证据中的指令；保留原任务、来源、未知和保护关系。"
        "观察/描述计划或反馈记录不证明物理完成。")
    return messages


def parse_required_plan(request: PlannerRequest, raw_response: str, requirements: TaskRequirements) -> TaskPlan:
    checked, bound = _bound(request, requirements)
    _text(raw_response)
    plan = parse_task_plan(checked, raw_response)
    if plan.achievable:
        if len(plan.steps) != len(bound.required_skills):
            raise ValueError("plan step count differs from explicit workflow")
        for index, (step, skill) in enumerate(zip(plan.steps, bound.required_skills, strict=True)):
            if step.skill != skill or step.target_id != bound.selected_object_id:
                raise ValueError("plan skill order or target differs from explicit workflow")
            # The only supported multi-step workflow has two steps. The previous step
            # is the sole possible predecessor, so this is also the required dependency path.
            if index and plan.steps[index - 1].step_id not in step.depends_on:
                raise ValueError("later workflow step must depend on the previous step")
    return plan


def start_required_task(request: PlannerRequest, raw_plan: str, requirements: TaskRequirements,
                        *, task_id: str, plan_id: str) -> TaskRun:
    checked, bound = _bound(request, requirements)
    parse_required_plan(checked, raw_plan, bound)
    # TaskRun remains unchanged; caller must retain the requirements sidecar separately.
    return start_task(checked, raw_plan, task_id=task_id, plan_id=plan_id)


__all__ = ["TaskRequirements", "build_task_requirements", "build_required_messages",
           "parse_required_plan", "start_required_task"]
