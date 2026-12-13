"""SkillHub-compatible Brain Skill ToolHandlers with host-authoritative provenance.

Exposes the Brain Group's verified offline gates as native primitive_vla
ToolHandlers and SkillStore entries without modifying read-only upstream code:
  - brain.long_horizon_orchestration (knowledge/prompt skill.md, read via SkillStore)
  - state.brain.review_handoff (host profiles/specs + explicit snapshot generation + full-journal scan)
  - state.brain.select_attempt_images (complete host journal + host image-role contracts + session aliases)
  - verification.brain.summarize_attempt (host-bound config resolution + full-journal observation scan)

Trust boundary: the Planner may only pass target identifiers (profile_id,
adapter_spec_id, call_id). Inline tolerances, truth values, caller-selected
configs, caller-curated record subsets, caller-swapped image roles, truncated
journals, and planning notes are never accepted as field facts. All tools are
read-only/advisory: none dispatches actuators or writes a second task store.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
import time
from typing import Any

from primitive_vla.contracts import Domain, Record, ResourceRef, new_id
from primitive_vla.tools.contracts import CallContext, ToolResult, ToolSpec, Verification

from scene_memory.attempt_images import AttemptPair, select_attempt_pair
from scene_memory.box_outcome import BoxAttempt, BoxObservation, summarize_box_outcome
from scene_memory.handoff_review import (
    AdapterConfiguration,
    AdapterEvidence,
    AdapterSpec,
    FramedPose,
    HandoffEvidence,
    HandoffProfile,
    HandoffScope,
    review_adapter,
    review_handoff,
)
from scene_memory.tabletop_outcome import (
    TabletopAttempt,
    TabletopObservation,
    summarize_tabletop_outcome,
)

ROOT = Path(__file__).resolve().parents[1]
BRAIN_SKILLS_DIR = ROOT / "skills" / "brain"

ORCHESTRATION_SKILL_ID = "brain.long_horizon_orchestration"
REVIEW_HANDOFF_TOOL = "state.brain.review_handoff"
SELECT_IMAGES_TOOL = "state.brain.select_attempt_images"
SUMMARIZE_ATTEMPT_TOOL = "verification.brain.summarize_attempt"

_OUTCOME_TO_CONCLUSION = {
    "success": "success",
    "failed": "failure",
    "unknown": "uncertain",
}

_IMAGE_MEDIA_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


class ReviewHouseholdStationTool:
    """Expose the fixed station review and its immutable evidence to Planning."""

    def __init__(self, chain, memory, runtime):
        self.chain, self.memory, self.runtime = chain, memory, runtime

    async def execute(self, arguments, context):
        result, refs = self.chain.station_review(self.memory, context.session_id, context.task_id,
                                                 context.robot_id, arguments["navigation_call_id"], self.runtime)
        identifier = new_id()
        result["handoff_record_id"] = identifier
        self.memory.write(Record(context.session_id, context.task_id, self.chain.review_tool, Domain.STATE,
                                 "station_review", "recorded", result, refs, call_id=context.call_id, id=identifier))
        return ToolResult(result, resource_refs=refs)

    async def cancel(self, context):
        return True


@dataclass(frozen=True)
class AttemptImageContract:
    """Host-owned contract binding one execution skill to its image roles and observe source."""

    execution_source: str
    observe_source: str
    before_role: str = "before"
    after_role: str = "after"
    allow_ordered_two_image_fallback: bool = False
    post_observe_role: str | None = None


DEFAULT_ATTEMPT_IMAGE_CONTRACTS: dict[str, AttemptImageContract] = {
    "execution.unitree.pick_bowl": AttemptImageContract(
        execution_source="execution.unitree.pick_bowl",
        observe_source="state.unitree.observe",
        allow_ordered_two_image_fallback=True,
    ),
}


def _named(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _task_journal(memory: Any, session_id: str, task_id: str, *, exclude_call_id: str | None = None) -> list[Record]:
    records: list[Record] = []
    for path in memory.journal.glob("*.json"):
        record = Record.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if (
            record.session_id == session_id
            and record.task_id == task_id
            and (exclude_call_id is None or record.call_id != exclude_call_id)
        ):
            records.append(record)
    records.sort(key=lambda r: (r.timestamp, r.id))
    return records


def _is_valid_host_record(
    memory: Any,
    record: Record,
    context: CallContext,
    *,
    allowed_domains: tuple[Domain, ...],
    allowed_event_types: tuple[str, ...] | None = None,
    require_resources: bool = False,
    as_of: float | None = None,
) -> bool:
    """Verify one journal record is immutable, non-planning, in-scope, unexpired, and resource-backed."""
    if (record.session_id, record.task_id) != (context.session_id, context.task_id):
        return False
    if record.source == "planning" or record.domain not in allowed_domains:
        return False
    if allowed_event_types is not None and record.event_type not in allowed_event_types:
        return False
    if record.expires_at is not None:
        cutoff = time.time() if as_of is None else as_of
        if type(record.expires_at) not in (int, float) or not isfinite(record.expires_at) or record.expires_at <= cutoff:
            return False
    if require_resources:
        if not record.resource_refs:
            return False
        for ref in record.resource_refs:
            if not _named(ref.id) or not _named(ref.uri):
                return False
            try:
                registered = memory.get_resource(ref.id)
            except (KeyError, OSError, TypeError, ValueError):
                return False
            if asdict(registered) != asdict(ref):
                return False
    return True


def _find_execution_indices(journal: list[Record], call_id: str) -> tuple[int | None, int | None]:
    if not _named(call_id):
        return None, None
    start_idx = next(
        (i for i, r in enumerate(journal) if r.domain == Domain.EXECUTION and r.call_id == call_id and r.event_type == "tool_started"),
        None,
    )
    end_indices = [
        i for i, r in enumerate(journal) if r.domain == Domain.EXECUTION and r.call_id == call_id and r.event_type == "tool_finished"
    ]
    end_idx = end_indices[-1] if end_indices else None
    return start_idx, end_idx


def _parse_adapter_config(raw: Any) -> AdapterConfiguration | None:
    data = _dict(raw)
    if data is None:
        return None
    keys = ("checkpoint_id", "trained_end_effector", "deployed_end_effector", "adapter_version")
    if any(not isinstance(data.get(k), str) for k in keys):
        return None
    return AdapterConfiguration(
        checkpoint_id=data["checkpoint_id"],
        trained_end_effector=data["trained_end_effector"],
        deployed_end_effector=data["deployed_end_effector"],
        adapter_version=data["adapter_version"],
    )


def _parse_framed_pose(raw: Any) -> FramedPose | None:
    data = _dict(raw)
    if data is None:
        return None
    pose = _dict(data.get("pose"))
    if (
        pose is None
        or not isinstance(data.get("frame_id"), str)
        or not isinstance(data.get("map_version"), str)
        or not isinstance(data.get("reference_point"), str)
    ):
        return None
    return FramedPose(
        frame_id=data["frame_id"],
        map_version=data["map_version"],
        reference_point=data["reference_point"],
        pose=dict(pose),
    )


def _parse_handoff_scope(raw: Any) -> HandoffScope | None:
    data = _dict(raw)
    if data is None:
        return None
    keys = ("task_id", "navigation_call_id", "navigation_goal_id", "profile_id", "snapshot_id")
    if any(not isinstance(data.get(k), str) for k in keys):
        return None
    return HandoffScope(**{k: data[k] for k in keys})


def _scan_adapter_evidence(
    memory: Any,
    journal: list[Record],
    context: CallContext,
) -> tuple[list[AdapterEvidence], list[str]]:
    """Collect ALL non-planning adapter_evidence records from the immutable task journal."""
    parsed: list[AdapterEvidence] = []
    scanned_ids: list[str] = []
    for record in journal:
        if not _is_valid_host_record(
            memory,
            record,
            context,
            allowed_domains=(Domain.STATE,),
            allowed_event_types=("adapter_evidence", "observation"),
            require_resources=False,
        ):
            continue
        data = _dict(record.payload.get("adapter_evidence"))
        if data is None:
            continue
        config = _parse_adapter_config(data.get("configuration"))
        check = data.get("check")
        observed = data.get("observed")
        origin = data.get("origin")
        if config is None or not isinstance(check, str) or not isinstance(origin, str):
            continue
        if check in ("state_order", "action_order"):
            if isinstance(observed, (list, tuple)):
                observed = tuple(observed)
            else:
                continue
        elif type(observed) is not int:
            continue
        parsed.append(AdapterEvidence(config, check, observed, record.id, origin))
        scanned_ids.append(record.id)
    return parsed, scanned_ids


def _resolve_active_snapshot_id(
    memory: Any,
    journal: list[Record],
    context: CallContext,
    *,
    scope: HandoffScope,
    nav_end_idx: int,
    evidence_scopes: set[HandoffScope],
    provider_active_id: str | None,
) -> tuple[str | None, str | None]:
    """Resolve the single authoritative active snapshot_id for nav_call_id.

    Never infers snapshot freshness from evidence arrival order. Uses host-owned
    active_snapshot_provider and/or explicit Domain.STATE handoff_snapshot
    declarations with unique positive integer generations. Returns
    (active_snapshot_id, error_reason).
    """
    declarations: dict[str, HandoffScope] = {}
    seen_generations: set[int] = set()
    newest_generation = 0
    newest: Record | None = None
    journal_active_id: str | None = None
    for idx, record in enumerate(journal):
        if not _is_valid_host_record(
            memory,
            record,
            context,
            allowed_domains=(Domain.STATE,),
            allowed_event_types=("handoff_snapshot",),
            as_of=record.timestamp,
        ):
            continue
        decl = _dict(record.payload.get("handoff_snapshot"))
        if decl is None:
            return None, f"malformed handoff_snapshot payload: {record.id}"
        rec_scope = _parse_handoff_scope(decl.get("scope"))
        gen = decl.get("generation")
        if rec_scope is None or type(gen) is not int or gen <= 0:
            return None, f"invalid handoff_snapshot scope or generation: {record.id}"
        if rec_scope.navigation_call_id != scope.navigation_call_id:
            if idx > nav_end_idx:
                return None, "stale: superseded by handoff_snapshot for another navigation call"
            continue
        if rec_scope.snapshot_id in declarations or gen in seen_generations:
            return None, "ambiguous duplicate handoff_snapshot id or generation"
        declarations[rec_scope.snapshot_id] = rec_scope
        seen_generations.add(gen)
        if gen > newest_generation:
            newest_generation, newest, journal_active_id = gen, record, rec_scope.snapshot_id

    if any(s.snapshot_id == scope.snapshot_id and s != scope for s in evidence_scopes):
        return None, "snapshot evidence binds this id to a different handoff scope"
    if newest is not None:
        if newest.expires_at is not None and newest.expires_at <= time.time():
            return None, "current snapshot declaration has expired"
        if declarations.get(scope.snapshot_id, scope) != scope or any(
            declarations.get(s.snapshot_id) != s for s in evidence_scopes
        ):
            return None, "snapshot evidence or request disagrees with the declared handoff scope"

    if provider_active_id is not None:
        if not _named(provider_active_id):
            return None, "invalid active snapshot id from host provider"
        if journal_active_id is not None and journal_active_id != provider_active_id:
            return None, "conflicting active snapshot between host provider and journal generation"
        return provider_active_id, None

    if journal_active_id is not None:
        return journal_active_id, None

    return None, "current snapshot requires a host provider or generation declaration"


def _resolve_execution_image_roles(
    exec_end: Record,
    contract: AttemptImageContract,
) -> tuple[str, str] | None:
    """Resolve authoritative (before_resource_id, after_resource_id) strictly from host record + contract."""
    blob_images = [
        ref for ref in exec_end.resource_refs
        if ref.uri.startswith("blob:") and ref.media_type in _IMAGE_MEDIA_TYPES and _named(ref.id)
    ]
    by_id = {ref.id: ref for ref in blob_images}
    result_obj = _dict(exec_end.payload.get("result"))
    result_payload = _dict(result_obj.get("payload")) if result_obj is not None else None

    # Path A: explicit provider-declared resource IDs in execution result payload.
    if result_payload is not None and ("before_resource_id" in result_payload or "after_resource_id" in result_payload):
        b_id = result_payload.get("before_resource_id")
        a_id = result_payload.get("after_resource_id")
        if _named(b_id) and _named(a_id) and b_id != a_id and b_id in by_id and a_id in by_id:
            return b_id, a_id
        return None

    # Path B: explicit per-image metadata["role"] on execution resource_refs.
    if any(isinstance(ref.metadata, Mapping) and "role" in ref.metadata for ref in blob_images):
        before_refs = [ref for ref in blob_images if isinstance(ref.metadata, Mapping) and ref.metadata.get("role") == contract.before_role]
        after_refs = [ref for ref in blob_images if isinstance(ref.metadata, Mapping) and ref.metadata.get("role") == contract.after_role]
        if len(before_refs) == 1 and len(after_refs) == 1 and before_refs[0].id != after_refs[0].id:
            return before_refs[0].id, after_refs[0].id
        return None

    # Path C: strictly verified 2-image legacy provider contract (e.g., 619 pick_bowl before/after pair).
    if contract.allow_ordered_two_image_fallback:
        if (
            len(blob_images) == 2
            and blob_images[0].id != blob_images[1].id
            and result_payload is not None
            and _named(result_payload.get("before"))
            and _named(result_payload.get("after"))
            and result_payload["before"] != result_payload["after"]
        ):
            return blob_images[0].id, blob_images[1].id
    return None


def _execution_config_pin(record: Record) -> str | None:
    """Read host-written fields only. Tool arguments are supplied by the planner."""
    result = _dict(record.payload.get("result")) or {}
    result_payload = _dict(result.get("payload")) or {}
    pins = [data["attempt_config_record_id"] for data in (record.payload, result_payload)
            if "attempt_config_record_id" in data]
    if not pins:
        return None
    if not _named(pins[0]) or any(pin != pins[0] for pin in pins):
        raise ValueError("invalid or conflicting execution config pin")
    return pins[0]


def _resolve_attempt_config(
    memory: Any,
    journal: list[Record],
    context: CallContext,
    *,
    task_kind: str,
    execution_call_id: str,
    exec_start: Record,
    exec_end: Record,
) -> tuple[Record | None, dict[str, Any] | None, str | None]:
    """Resolve the config as of dispatch. A finish record can only corroborate it."""
    try:
        start_pin = _execution_config_pin(exec_start)
        end_pin = _execution_config_pin(exec_end)
    except ValueError as exc:
        return None, None, str(exc)

    candidates = []
    bound = []
    for record in journal:
        if not _is_valid_host_record(
            memory, record, context, allowed_domains=(Domain.STATE,),
            allowed_event_types=("attempt_config",), as_of=exec_start.timestamp,
        ):
            continue
        # At equal clock ticks only the immutable start record establishes ordering.
        timestamp = record.timestamp
        if type(timestamp) not in (int, float) or not isfinite(timestamp):
            return None, None, "attempt_config has no usable timestamp"
        if timestamp > exec_start.timestamp or (timestamp == exec_start.timestamp and record.id != start_pin):
            continue
        cfg = _dict(record.payload.get("attempt_config"))
        if cfg is None:
            continue
        if cfg.get("execution_call_id") == execution_call_id:
            if cfg.get("task_kind") != task_kind:
                return None, None, "task_kind differs from execution-bound configuration"
            bound.append((record, cfg))
        elif cfg.get("execution_call_id") is not None or cfg.get("task_kind") != task_kind:
            continue
        candidates.append((record, cfg))

    if len(bound) > 1:
        return None, None, "ambiguous attempt_config records bound to execution_call_id"
    if start_pin is not None:
        if bound and bound[0][0].id != start_pin:
            return None, None, "start pin conflicts with execution-bound configuration"
        candidates = [item for item in candidates if item[0].id == start_pin]
    elif bound:
        candidates = bound

    if len(candidates) != 1:
        return None, None, "no unique attempt_config established at execution start"
    record, config = candidates[0]
    if end_pin is not None and end_pin != record.id:
        return None, None, "finish pin conflicts with the configuration at execution start"
    return record, config, None


class ReviewHandoffTool:
    """Host-authoritative ToolHandler wrapping review_adapter and review_handoff.

    Profiles and adapter specs come strictly from host-owned registries; all
    evidence is scanned directly from the complete immutable task journal.
    Current-release freshness uses explicit host snapshot generations or
    active_snapshot_provider — never evidence arrival order — and historical_audit
    always yields current_release_eligible=False across all supported modes.
    """

    def __init__(
        self,
        agent: Any = None,
        *,
        profiles: Mapping[str, HandoffProfile] | None = None,
        adapter_specs: Mapping[str, AdapterSpec] | None = None,
        active_snapshot_provider: Callable[[Any, str], str | None] | None = None,
    ):
        self.agent = agent
        self.profiles: dict[str, HandoffProfile] = dict(profiles or {})
        self.adapter_specs: dict[str, AdapterSpec] = dict(adapter_specs or {})
        self.active_snapshot_provider = active_snapshot_provider

    async def execute(self, arguments: dict[str, Any], context: CallContext) -> ToolResult:
        mode = arguments.get("mode")
        purpose = arguments.get("purpose", "current_release")
        if self.agent is None:
            return ToolResult(
                payload={
                    "mode": str(mode),
                    "purpose": str(purpose),
                    "status": "unknown",
                    "reason": "host memory unavailable",
                    "assistance": "unknown",
                    "current_release_eligible": False,
                    "position_error_m": None,
                    "yaw_error_rad": None,
                }
            )
        if purpose not in ("current_release", "historical_audit"):
            return ToolResult(
                payload={
                    "mode": str(mode),
                    "purpose": str(purpose),
                    "status": "unknown",
                    "reason": "unsupported handoff review purpose",
                    "assistance": "unknown",
                    "current_release_eligible": False,
                    "position_error_m": None,
                    "yaw_error_rad": None,
                }
            )

        memory = self.agent.memory
        journal = _task_journal(memory, context.session_id, context.task_id)

        if mode == "fixed_start_adapter":
            spec_id = arguments.get("adapter_spec_id")
            if not _named(spec_id) or spec_id not in self.adapter_specs:
                return ToolResult(
                    payload={
                        "mode": "fixed_start_adapter",
                        "purpose": purpose,
                        "status": "unknown",
                        "reason": "unregistered adapter_spec_id",
                        "current_release_eligible": False,
                        "source_refs": [],
                        "scanned_evidence_record_ids": [],
                    }
                )
            spec = self.adapter_specs[spec_id]
            evidence, scanned_ids = _scan_adapter_evidence(memory, journal, context)
            result = review_adapter(spec, evidence)
            eligible = (purpose == "current_release" and result.status == "supported")
            return ToolResult(
                payload={
                    "mode": "fixed_start_adapter",
                    "purpose": purpose,
                    "status": result.status,
                    "reason": result.reason,
                    "current_release_eligible": eligible,
                    "source_refs": list(result.source_refs),
                    "scanned_evidence_record_ids": scanned_ids,
                }
            )

        if mode == "navigation_handoff":
            def _nav_result(
                status: str,
                reason: str,
                *,
                assistance: str = "unknown",
                pos_err: float | None = None,
                yaw_err: float | None = None,
                scanned_ids: list[str] | None = None,
            ) -> ToolResult:
                eligible = (purpose == "current_release" and status == "supported")
                return ToolResult(
                    payload={
                        "mode": "navigation_handoff",
                        "purpose": purpose,
                        "current_release_eligible": eligible,
                        "status": status,
                        "reason": reason,
                        "assistance": assistance,
                        "position_error_m": pos_err,
                        "yaw_error_rad": yaw_err,
                        "scanned_evidence_record_ids": list(scanned_ids or ()),
                    }
                )

            profile_id = arguments.get("profile_id")
            nav_call_id = arguments.get("navigation_call_id")
            nav_goal_id = arguments.get("navigation_goal_id")
            snapshot_id = arguments.get("snapshot_id")
            if not _named(profile_id) or profile_id not in self.profiles:
                return _nav_result("unknown", "unregistered handoff profile_id")
            if not all(_named(v) for v in (nav_call_id, nav_goal_id, snapshot_id)):
                return _nav_result("unknown", "missing navigation handoff scope fields")

            nav_start_idx, nav_end_idx = _find_execution_indices(journal, nav_call_id)
            if nav_end_idx is None:
                return _nav_result("unknown", "finished navigation_call_id not found in current task journal")
            anchor_idx = nav_start_idx if nav_start_idx is not None else nav_end_idx

            profile = self.profiles[profile_id]
            scope = HandoffScope(
                task_id=context.task_id,
                navigation_call_id=nav_call_id,
                navigation_goal_id=nav_goal_id,
                profile_id=profile.profile_id,
                snapshot_id=snapshot_id,
            )

            # Enforce execution/intervention freshness on the complete immutable task journal.
            if purpose == "current_release":
                pending_before: set[str] = set()
                for item in journal[:anchor_idx]:
                    if item.domain == Domain.EXECUTION and item.call_id:
                        if item.event_type == "tool_started":
                            pending_before.add(item.call_id)
                        elif item.event_type == "tool_finished":
                            pending_before.discard(item.call_id)
                if pending_before:
                    return _nav_result("not_met", "stale handoff snapshot: overlapping execution active")
                if any(
                    item.domain == Domain.EXECUTION
                    and item.call_id != nav_call_id
                    and item.event_type in ("tool_started", "tool_finished")
                    for item in journal[anchor_idx + 1:]
                ):
                    return _nav_result("not_met", "stale handoff snapshot: superseded by subsequent execution")
                if any(
                    item.event_type in ("user_input", "task_finished")
                    for item in journal[nav_end_idx + 1:]
                ):
                    return _nav_result("not_met", "stale handoff snapshot: superseded by user input or task end")

            resolved_evidence: list[HandoffEvidence] = []
            scanned_ids: list[str] = []
            same_nav_evidence_scopes: set[HandoffScope] = set()
            other_nav_evidence_after = False
            for idx, record in enumerate(journal):
                if not _is_valid_host_record(
                    memory,
                    record,
                    context,
                    allowed_domains=(Domain.STATE, Domain.EXECUTION),
                    allowed_event_types=("observation", "handoff_evidence", "tool_finished"),
                    require_resources=False,
                ):
                    continue
                item = _dict(record.payload.get("handoff_evidence"))
                if item is None:
                    continue
                rec_scope = _parse_handoff_scope(item.get("scope"))
                if rec_scope is None:
                    continue
                if rec_scope.navigation_call_id == nav_call_id:
                    same_nav_evidence_scopes.add(rec_scope)
                elif idx > nav_end_idx:
                    other_nav_evidence_after = True
                if rec_scope != scope:
                    continue
                check = item.get("check")
                origin = item.get("origin")
                if not _named(check) or not _named(origin):
                    return _nav_result("unknown", f"malformed handoff_evidence in record: {record.id}")
                value = item.get("value")
                if check in ("requested_goal", "measured_pose") and isinstance(value, dict):
                    framed = _parse_framed_pose(value)
                    value = framed if framed is not None else value
                resolved_evidence.append(HandoffEvidence(rec_scope, check, value, record.id, origin))
                scanned_ids.append(record.id)

            if purpose == "current_release":
                if other_nav_evidence_after:
                    return _nav_result(
                        "not_met",
                        "stale handoff snapshot: superseded by newer navigation handoff evidence",
                        scanned_ids=scanned_ids,
                    )
                session = self.agent.sessions.get(context.session_id)
                provider_active = (
                    self.active_snapshot_provider(session, nav_call_id)
                    if self.active_snapshot_provider is not None
                    else None
                )
                active_snap_id, snap_err = _resolve_active_snapshot_id(
                    memory,
                    journal,
                    context,
                    scope=scope,
                    nav_end_idx=nav_end_idx,
                    evidence_scopes=same_nav_evidence_scopes,
                    provider_active_id=provider_active,
                )
                if snap_err is not None:
                    status = "not_met" if snap_err.startswith("stale:") else "unknown"
                    return _nav_result(status, snap_err, scanned_ids=scanned_ids)
                if active_snap_id is not None and snapshot_id != active_snap_id:
                    return _nav_result(
                        "not_met",
                        "stale handoff snapshot: superseded by newer host snapshot generation",
                        scanned_ids=scanned_ids,
                    )

            adapter_evidence, adapter_scanned = _scan_adapter_evidence(memory, journal, context)
            result = review_handoff(profile, scope, resolved_evidence, adapter_evidence=adapter_evidence)
            return _nav_result(
                result.status,
                result.reason,
                assistance=result.assistance,
                pos_err=result.position_error_m,
                yaw_err=result.yaw_error_rad,
                scanned_ids=scanned_ids + adapter_scanned,
            )

        return ToolResult(
            payload={
                "mode": str(mode),
                "purpose": purpose,
                "status": "unknown",
                "reason": "unsupported review mode",
                "current_release_eligible": False,
            }
        )

    async def cancel(self, context: CallContext) -> bool:
        return True


class SelectAttemptImagesTool:
    """Host-authoritative ToolHandler anchoring before/terminal images from full host journal.

    Reads the complete immutable task journal, resolves before/after image roles
    and observe_source strictly from host-registered AttemptImageContracts and
    the execution record itself, and pairs against host session image aliases.
    """

    def __init__(
        self,
        agent: Any = None,
        *,
        image_references_provider: Callable[[Any], Mapping[str, Any] | None] | None = None,
        image_contracts: Mapping[str, AttemptImageContract] | None = None,
        appearance_by_tool: Mapping[str, Any] | None = None,
    ):
        self.agent = agent
        self.appearance_by_tool = dict(appearance_by_tool or {})
        self.image_references_provider = image_references_provider
        self.image_contracts: dict[str, AttemptImageContract] = (
            dict(image_contracts) if image_contracts is not None else dict(DEFAULT_ATTEMPT_IMAGE_CONTRACTS)
        )

    def _host_references(self, session: Any) -> Mapping[str, Any] | None:
        if self.image_references_provider is not None:
            refs = self.image_references_provider(session)
            if isinstance(refs, Mapping):
                return refs
        refs = getattr(session, "image_references", None)
        return refs if isinstance(refs, Mapping) else None

    async def execute(self, arguments: dict[str, Any], context: CallContext) -> ToolResult:
        if self.agent is None:
            return ToolResult(payload={"status": "unknown", "reason": "host agent memory unavailable"})
        session = self.agent.sessions.get(context.session_id)
        if session is None or session.task_id != context.task_id:
            return ToolResult(payload={"status": "unknown", "reason": "host session unavailable or task mismatch"})

        references = self._host_references(session)
        if references is None:
            return ToolResult(payload={"status": "unknown", "reason": "host image_references unavailable"})

        call_id = arguments.get("call_id")
        if not _named(call_id):
            return ToolResult(payload={"status": "unknown", "reason": "missing call_id"})

        records = _task_journal(
            self.agent.memory,
            context.session_id,
            context.task_id,
            exclude_call_id=context.call_id,
        )
        _, exec_end_idx = _find_execution_indices(records, call_id)
        if exec_end_idx is None:
            return ToolResult(payload={"status": "unknown", "reason": "finished execution record not found in host journal"})
        exec_end = records[exec_end_idx]

        contract = self.image_contracts.get(exec_end.source)
        if contract is None or not _named(contract.observe_source):
            return ToolResult(payload={"status": "unknown", "reason": f"unregistered execution image contract: {exec_end.source}"})

        roles = _resolve_execution_image_roles(exec_end, contract)
        if roles is None:
            return ToolResult(payload={"status": "unknown", "reason": "execution record lacks host-verifiable before/after image roles"})
        host_before_id, host_after_id = roles
        host_observe_source = contract.observe_source

        # Defense-in-depth for direct execute() calls: reject any caller attempt to swap/override roles or observe_source.
        if (
            ("before_resource_id" in arguments and arguments["before_resource_id"] != host_before_id)
            or ("after_resource_id" in arguments and arguments["after_resource_id"] != host_after_id)
            or ("observe_source" in arguments and arguments["observe_source"] != host_observe_source)
        ):
            return ToolResult(
                payload={
                    "status": "unknown",
                    "reason": "caller-supplied image roles or observe_source conflict with host execution contract",
                }
            )

        lineage_records = [
            rec for rec in records
            if rec.domain == Domain.EXECUTION
            or rec.event_type == "user_input"
            or (rec.domain == Domain.STATE and rec.source == host_observe_source)
        ]
        result = select_attempt_pair(
            lineage_records,
            references,
            call_id=call_id,
            before_resource_id=host_before_id,
            after_resource_id=host_after_id,
            observe_source=host_observe_source,
        )
        if isinstance(result, AttemptPair):
            if contract.post_observe_role is not None and (
                result.terminal.source != host_observe_source
                or result.terminal.resource.metadata.get("role") != contract.post_observe_role
            ):
                return ToolResult(payload={"status": "unknown", "reason": "missing contracted post-attempt observation"})
            extra = {}
            detector = self.appearance_by_tool.get(exec_end.source)
            if detector is not None:
                from .visual_change import review_visual_change

                # Read only the execution's own source images. This observation
                # never supplies a placed/lifted effect to the execution ledger.
                extra["visual_change"] = review_visual_change(result, self.agent.memory.read_resource, detector)
            return ToolResult(
                payload={
                    "status": "paired",
                    **extra,
                    "before": {
                        "alias": result.before.alias,
                        "resource_id": result.before.resource.id,
                        "record_id": result.before.record_id,
                        "call_id": result.before.call_id,
                        "source": result.before.source,
                        "recorded_at": result.before.recorded_at,
                    },
                    "terminal": {
                        "alias": result.terminal.alias,
                        "resource_id": result.terminal.resource.id,
                        "record_id": result.terminal.record_id,
                        "call_id": result.terminal.call_id,
                        "source": result.terminal.source,
                        "recorded_at": result.terminal.recorded_at,
                    },
                },
                resource_refs=(result.before.resource, result.terminal.resource),
            )
        return ToolResult(payload={"status": "unknown", "reason": result.reason})

    async def cancel(self, context: CallContext) -> bool:
        return True


class SummarizeAttemptTool:
    """Host-authoritative Verification ToolHandler scanning the full immutable task journal.

    Deterministically resolves the unique host-bound attempt_config for
    execution_call_id (never letting the Planner pick between configs) and scans
    EVERY non-planning, resource-backed post-execution observation so
    counter-evidence can never be omitted.
    """

    def __init__(self, agent: Any = None):
        self.agent = agent

    async def execute(self, arguments: dict[str, Any], context: CallContext) -> ToolResult:
        return self.evaluate(arguments, context)

    def evaluate(self, arguments: dict[str, Any], context: CallContext | Record) -> ToolResult:
        """Reconstruct the judgement from the host journal, including on ledger admission."""
        task_kind = arguments.get("task_kind")
        execution_call_id = arguments.get("execution_call_id")

        def _uncertain(reason: str, subject: str = "unknown", related_call_id: str | None = None) -> ToolResult:
            return ToolResult(
                payload={
                    "task_kind": str(task_kind),
                    "outcome": "unknown",
                    "conclusion": "uncertain",
                    "reason": reason,
                    "checks": [],
                    "scanned_observation_record_ids": [],
                },
                verification=Verification(
                    subject=subject,
                    conclusion="uncertain",
                    reason=reason,
                    evidence=(),
                    related_call_id=related_call_id,
                    failure_type=None,
                ),
            )

        if self.agent is None:
            return _uncertain("host memory unavailable")
        if task_kind not in ("tabletop_bowl", "box_to_floor"):
            return _uncertain("unsupported task_kind")
        if not _named(execution_call_id):
            return _uncertain("missing execution_call_id")

        memory = self.agent.memory
        journal = _task_journal(memory, context.session_id, context.task_id)
        lifecycle = [r for r in journal if r.call_id == execution_call_id and r.domain == Domain.EXECUTION
                     and r.event_type in ("tool_started", "tool_finished")]
        if [r.event_type for r in lifecycle] != ["tool_started", "tool_finished"]:
            return _uncertain("missing or ambiguous execution interval", related_call_id=execution_call_id)
        exec_start, exec_end = lifecycle
        if (exec_start.source != exec_end.source
                or any(type(r.timestamp) not in (int, float) or not isfinite(r.timestamp) for r in lifecycle)
                or exec_start.timestamp >= exec_end.timestamp):
            return _uncertain("inconsistent execution interval", related_call_id=execution_call_id)

        cfg_rec, cfg, cfg_err = _resolve_attempt_config(
            memory,
            journal,
            context,
            task_kind=task_kind,
            execution_call_id=execution_call_id,
            exec_start=exec_start,
            exec_end=exec_end,
        )
        if cfg_rec is None or cfg is None:
            return _uncertain(cfg_err or "attempt_config unavailable", related_call_id=execution_call_id)

        # Defense-in-depth for direct execute() calls: reject any caller attempt to select another config.
        if "attempt_config_record_id" in arguments and arguments["attempt_config_record_id"] != cfg_rec.id:
            return _uncertain("caller cannot override host-bound attempt_config_record_id", related_call_id=execution_call_id)

        rule_ref = cfg.get("rule_ref")
        object_id = cfg.get("object_id")
        if not _named(rule_ref) or not _named(object_id):
            return _uncertain("attempt_config missing object_id or rule_ref", related_call_id=execution_call_id)

        refs_by_obs_id: dict[str, tuple[ResourceRef, ...]] = {}
        scanned_obs_ids: list[str] = []

        if task_kind == "tabletop_bowl":
            target_mark = cfg.get("target_mark")
            if target_mark is not None and not isinstance(target_mark, str):
                return _uncertain("invalid target_mark in attempt_config", subject=object_id, related_call_id=execution_call_id)
            attempt = TabletopAttempt(
                session_id=context.session_id,
                task_id=context.task_id,
                execution_call_id=execution_call_id,
                object_id=object_id,
                target_mark=target_mark,
            )
            parsed_obs: list[TabletopObservation] = []
            for obs_rec in journal:
                if obs_rec.timestamp < exec_end.timestamp:
                    continue
                if not _is_valid_host_record(
                    memory,
                    obs_rec,
                    context,
                    allowed_domains=(Domain.STATE,),
                    allowed_event_types=("observation",),
                    require_resources=True,
                ):
                    continue
                item = _dict(obs_rec.payload.get("attempt_observation"))
                if item is None or item.get("task_kind") != "tabletop_bowl":
                    continue
                obs_call_id = item.get("execution_call_id")
                obs_obj_id = item.get("object_id")
                obs_mark = item.get("target_mark")
                if (
                    not isinstance(obs_call_id, str)
                    or not isinstance(obs_obj_id, str)
                    or (obs_mark is not None and not isinstance(obs_mark, str))
                    or not all(isinstance(item.get(k), str) for k in ("check", "source", "verifier", "rule_ref"))
                ):
                    continue
                obs_attempt = TabletopAttempt(
                    session_id=obs_rec.session_id,
                    task_id=obs_rec.task_id,
                    execution_call_id=obs_call_id,
                    object_id=obs_obj_id,
                    target_mark=obs_mark,
                )
                parsed_obs.append(
                    TabletopObservation(
                        attempt=obs_attempt,
                        check=item["check"],
                        value=item.get("value"),
                        source=item["source"],
                        verifier=item["verifier"],
                        observation_ref=obs_rec.id,
                        rule_ref=item["rule_ref"],
                    )
                )
                refs_by_obs_id[obs_rec.id] = obs_rec.resource_refs
                if obs_call_id == execution_call_id:
                    scanned_obs_ids.append(obs_rec.id)

            summary = summarize_tabletop_outcome(attempt, parsed_obs, rule_ref=rule_ref)
            admitted_obs_ids = {o.observation_ref for c in summary.checks for o in c.observations}
            checks_out = [
                {
                    "check": c.check,
                    "value": c.value,
                    "reason": c.reason,
                    "observation_refs": [o.observation_ref for o in c.observations],
                    "sources": [o.source for o in c.observations],
                }
                for c in summary.checks
            ]
            outcome = summary.outcome

        else:
            configuration_ref = cfg.get("configuration_ref")
            floor_zone = cfg.get("floor_zone")
            if not _named(configuration_ref) or (floor_zone is not None and not isinstance(floor_zone, str)):
                return _uncertain("invalid box attempt_config", subject=object_id, related_call_id=execution_call_id)
            attempt_box = BoxAttempt(
                session_id=context.session_id,
                task_id=context.task_id,
                execution_call_id=execution_call_id,
                object_id=object_id,
                configuration_ref=configuration_ref,
                floor_zone=floor_zone,
            )
            parsed_box_obs: list[BoxObservation] = []
            for obs_rec in journal:
                if obs_rec.timestamp < exec_end.timestamp:
                    continue
                if not _is_valid_host_record(
                    memory,
                    obs_rec,
                    context,
                    allowed_domains=(Domain.STATE,),
                    allowed_event_types=("observation",),
                    require_resources=True,
                ):
                    continue
                item = _dict(obs_rec.payload.get("attempt_observation"))
                if item is None or item.get("task_kind") != "box_to_floor":
                    continue
                obs_call_id = item.get("execution_call_id")
                obs_obj_id = item.get("object_id")
                obs_cfg_ref = item.get("configuration_ref")
                obs_zone = item.get("floor_zone")
                if (
                    not isinstance(obs_call_id, str)
                    or not isinstance(obs_obj_id, str)
                    or not isinstance(obs_cfg_ref, str)
                    or (obs_zone is not None and not isinstance(obs_zone, str))
                    or not all(isinstance(item.get(k), str) for k in ("check", "source", "verifier", "rule_ref"))
                ):
                    continue
                obs_box_attempt = BoxAttempt(
                    session_id=obs_rec.session_id,
                    task_id=obs_rec.task_id,
                    execution_call_id=obs_call_id,
                    object_id=obs_obj_id,
                    configuration_ref=obs_cfg_ref,
                    floor_zone=obs_zone,
                )
                parsed_box_obs.append(
                    BoxObservation(
                        attempt=obs_box_attempt,
                        check=item["check"],
                        value=item.get("value"),
                        source=item["source"],
                        verifier=item["verifier"],
                        observation_ref=obs_rec.id,
                        rule_ref=item["rule_ref"],
                    )
                )
                refs_by_obs_id[obs_rec.id] = obs_rec.resource_refs
                if obs_call_id == execution_call_id:
                    scanned_obs_ids.append(obs_rec.id)

            summary_box = summarize_box_outcome(attempt_box, parsed_box_obs, rule_ref=rule_ref)
            admitted_obs_ids = {o.observation_ref for c in summary_box.checks for o in c.observations}
            checks_out = [
                {
                    "check": c.check,
                    "value": c.value,
                    "reason": c.reason,
                    "observation_refs": [o.observation_ref for o in c.observations],
                    "sources": [o.source for o in c.observations],
                }
                for c in summary_box.checks
            ]
            outcome = summary_box.outcome

        admitted_refs_by_id: dict[str, ResourceRef] = {}
        for oid in sorted(admitted_obs_ids):
            for ref in refs_by_obs_id.get(oid, ()):
                admitted_refs_by_id[ref.id] = ref
        evidence_tuple = tuple(admitted_refs_by_id.values())
        ledger_payload = {}
        inconclusive_reason = None
        if task_kind == "box_to_floor" and _named(cfg.get("scene_version")) and cfg.get("terminal_predicate") == "placed":
            ledger_payload["scene_version"] = cfg["scene_version"]
            # The planner may request an execution id, but cannot choose what
            # proposition that execution proves or change its destination.
            inputs = _dict(exec_start.payload.get("arguments")) or {}
            result = _dict(exec_end.payload.get("result")) or {}
            provider_output = _dict(result.get("payload")) or {}
            exit_status = exec_end.status
            if exit_status == "completed":
                exit_status = provider_output.get("status", "completed")
            if (inputs.get("item_id") != object_id
                    or inputs.get("configuration_ref") != configuration_ref
                    or floor_zone is not None and (inputs.get("receptacle_id") != floor_zone
                        or inputs.get("floor_zone", floor_zone) != floor_zone or cfg.get("receptacle_id") != floor_zone)):
                inconclusive_reason = "whole-box execution differs from the pre-run configuration"
                outcome = "unknown"
            elif exit_status != "completed" and outcome == "success":
                inconclusive_reason = f"whole-box execution ended with status {exit_status}; completion unverified"
                outcome = "unknown"
            elif outcome == "success":
                ledger_payload["effect"] = {
                    "predicate": "placed", "value": True, "subject_id": object_id,
                    "receptacle_id": floor_zone, "observation_record_ids": sorted(admitted_obs_ids),
                }
        conclusion = _OUTCOME_TO_CONCLUSION[outcome]
        if outcome == "success":
            reason = f"all {len(checks_out)} independent physical checks verified from host journal"
            failure_type = None
        elif outcome == "failed":
            failed_names = [c["check"] for c in checks_out if c["value"] is False]
            reason = "failed checks: " + ", ".join(failed_names)
            failure_type = "physical_outcome_failed"
        elif inconclusive_reason:
            reason = inconclusive_reason
            failure_type = None
        else:
            unknown_parts = [f"{c['check']}={c['reason']}" for c in checks_out if c["value"] is None]
            reason = "unverified checks: " + ", ".join(unknown_parts)
            failure_type = None

        return ToolResult(
            payload={
                **ledger_payload,
                "task_kind": task_kind,
                "outcome": outcome,
                "conclusion": conclusion,
                "reason": reason,
                "rule_ref": rule_ref,
                "attempt_config_record_id": cfg_rec.id,
                "scanned_observation_record_ids": scanned_obs_ids,
                "checks": checks_out,
            },
            resource_refs=evidence_tuple,
            verification=Verification(
                subject=object_id,
                conclusion=conclusion,
                reason=reason,
                evidence=evidence_tuple,
                related_call_id=execution_call_id,
                failure_type=failure_type,
            ),
        )

    async def cancel(self, context: CallContext) -> bool:
        return True


# Entrypoints matching HumanoidAgent's factory(context, spec, options) convention.
def create_review_handoff_tool(context: Any = None, spec: Any = None, options: dict[str, Any] | None = None) -> ReviewHandoffTool:
    return ReviewHandoffTool(
        agent=getattr(context, "agent", None),
        profiles=getattr(context, "handoff_profiles", None),
        adapter_specs=getattr(context, "adapter_specs", None),
        active_snapshot_provider=getattr(context, "active_snapshot_provider", None),
    )


def create_select_attempt_images_tool(context: Any = None, spec: Any = None, options: dict[str, Any] | None = None) -> SelectAttemptImagesTool:
    return SelectAttemptImagesTool(
        agent=getattr(context, "agent", None),
        appearance_by_tool=getattr(context, "appearance_by_tool", None),
        image_references_provider=getattr(context, "image_references_provider", None),
        image_contracts=getattr(context, "image_contracts", None),
    )


def create_summarize_attempt_tool(context: Any = None, spec: Any = None, options: dict[str, Any] | None = None) -> SummarizeAttemptTool:
    return SummarizeAttemptTool(agent=getattr(context, "agent", None))


def _build_tool_spec(
    *,
    name: str,
    domain: Domain,
    description: str,
    input_schema: dict[str, Any],
    output_schema: dict[str, Any],
    provider: str = "brain.scene_memory",
    timeout: float = 15.0,
) -> ToolSpec:
    kwargs: dict[str, Any] = {
        "name": name,
        "domain": domain,
        "description": description,
        "input_schema": input_schema,
        "output_schema": output_schema,
        "provider": provider,
        "supported_robots": (),
        "required_resources": (),
        "execution_mode": "sync",
        "timeout": timeout,
    }
    if "skill_ref" in ToolSpec.__dataclass_fields__:
        kwargs["skill_ref"] = name
    return ToolSpec(**kwargs)


def _read_skill_metadata(skill_md: Path) -> dict[str, Any]:
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"skill.md missing YAML/JSON frontmatter: {skill_md}")
    header, _ = text[4:].split("\n---\n", 1)
    return json.loads(header)


def brain_tool_specs(skills_root: Path | str = BRAIN_SKILLS_DIR) -> dict[str, ToolSpec]:
    """Load canonical ToolSpecs directly from skills/brain/**/skill.md (single source of truth)."""
    root = Path(skills_root).resolve()
    specs: dict[str, ToolSpec] = {}
    for path in sorted(root.rglob("skill.md")):
        meta = _read_skill_metadata(path)
        tool = meta.get("tool")
        if tool is None:
            continue
        name = meta["id"]
        specs[name] = _build_tool_spec(
            name=name,
            domain=Domain(tool["domain"]),
            description=meta["description"],
            input_schema=tool["input_schema"],
            output_schema=tool["output_schema"],
            provider=tool["provider"],
            timeout=float(tool.get("timeout", 15.0)),
        )
    return specs


def register_brain_skills(
    agent: Any,
    *,
    skills_root: Path | str = BRAIN_SKILLS_DIR,
    profiles: Mapping[str, HandoffProfile] | None = None,
    adapter_specs: Mapping[str, AdapterSpec] | None = None,
    active_snapshot_provider: Callable[[Any, str], str | None] | None = None,
    image_references_provider: Callable[[Any], Mapping[str, Any] | None] | None = None,
    image_contracts: Mapping[str, AttemptImageContract] | None = None,
    appearance_by_tool: Mapping[str, Any] | None = None,
    box_execution_tools: Iterable[str] = (),
) -> dict[str, Any]:
    """Load Brain SkillHub docs into agent.skills and register the three host-authoritative tools."""
    root = Path(skills_root).resolve()
    box_names = tuple(box_execution_tools)
    if box_names:
        agent.add_box_execution_tools(box_names)
    agent.skills.load(root)
    specs = brain_tool_specs(root)
    handlers = {
        REVIEW_HANDOFF_TOOL: ReviewHandoffTool(
            agent=agent,
            profiles=profiles,
            adapter_specs=adapter_specs,
            active_snapshot_provider=active_snapshot_provider,
        ),
        SELECT_IMAGES_TOOL: SelectAttemptImagesTool(
            agent=agent,
            appearance_by_tool=appearance_by_tool,
            image_references_provider=image_references_provider,
            image_contracts=image_contracts,
        ),
        SUMMARIZE_ATTEMPT_TOOL: SummarizeAttemptTool(agent=agent),
    }
    for name, spec in specs.items():
        agent.registry.register(spec, handlers[name])
    return handlers
