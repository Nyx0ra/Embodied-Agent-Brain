"""Read image lineage from a single task's ordered journal prefix at decision time."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

from primitive_vla.contracts import Domain, Record, ResourceRef


@dataclass(frozen=True)
class JournalImage:
    session_id: str
    task_id: str
    alias: str
    resource: ResourceRef
    record_id: str
    call_id: str
    source: str
    recorded_at: float


@dataclass(frozen=True)
class AttemptPair:
    before: JournalImage
    terminal: JournalImage


@dataclass(frozen=True)
class UnknownPair:
    reason: str


def _image(record, resource_id, references):
    refs = [ref for ref in record.resource_refs if ref.id == resource_id]
    aliases = [alias for alias, binding in references.items()
               if isinstance(binding, Mapping) and binding.get("record_id") == record.id
               and binding.get("resource_id") == resource_id]
    if len(refs) != 1 or len(aliases) != 1 or not aliases[0] or not resource_id:
        return None
    ref = refs[0]
    if not ref.uri or not isinstance(ref.media_type, str) or not ref.media_type.startswith("image/"):
        return None
    return JournalImage(record.session_id, record.task_id, aliases[0], ref, record.id,
                        record.call_id, record.source, record.timestamp)


def _camera(ref):
    meta = ref.metadata
    if not isinstance(meta, Mapping):
        return None
    camera, width, height = (meta.get(k) for k in ("camera", "width", "height"))
    if not isinstance(camera, str) or not camera.strip():
        return None
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        return None
    comparable_meta = {k: v for k, v in meta.items() if k != "role"}
    return comparable_meta, ref.media_type


def select_attempt_pair(records: Sequence[Record], image_references: Mapping, *,
                        call_id: str, before_resource_id: str, after_resource_id: str,
                        observe_source: str) -> AttemptPair | UnknownPair:
    """Select the latest comparable image. The caller supplies both provider-attested roles.

    Pass the complete single-task journal prefix up to the decision, and the native
    alias map. The execution's two role IDs must come from the provider's result.
    Journal times establish event order only. A pair makes no claim about effect.
    """
    if not call_id or not observe_source or before_resource_id == after_resource_id:
        return UnknownPair("invalid call or image roles")
    if not records:
        return UnknownPair("empty history")
    scope = records[0].session_id, records[0].task_id
    if not all(scope) or any((r.session_id, r.task_id) != scope for r in records):
        return UnknownPair("mixed or missing task identity")
    if (len({r.id for r in records}) != len(records)
            or any(type(r.timestamp) not in (float, int) or not isfinite(r.timestamp) for r in records)
            or any(a.timestamp >= b.timestamp for a, b in zip(records, records[1:]))):
        return UnknownPair("ambiguous journal order")

    lifecycle = [(i, r) for i, r in enumerate(records) if r.call_id == call_id
                 and r.event_type in ("tool_started", "tool_finished")]
    if len(lifecycle) != 2:
        return UnknownPair("missing or ambiguous execution lifecycle")
    (start_idx, start), (end_idx, end) = lifecycle
    if (start.event_type != "tool_started" or end.event_type != "tool_finished"
            or start.domain != Domain.EXECUTION or end.domain != Domain.EXECUTION
            or start.source != end.source or end.status != "completed"):
        return UnknownPair("execution did not complete in this window")
    if any(r.event_type == "user_input" or
           (r.domain == Domain.EXECUTION and r.call_id != call_id and
            r.event_type in ("tool_started", "tool_finished"))
           for r in records[start_idx + 1:]):
        return UnknownPair("action or user input intervened")
    # A previously started, still outstanding execution can also move the scene.
    pending = set()
    for record in records[:start_idx]:
        if record.domain == Domain.EXECUTION:
            if record.event_type == "tool_started":
                pending.add(record.call_id)
            elif record.event_type == "tool_finished":
                pending.discard(record.call_id)
    if pending:
        return UnknownPair("overlapping execution")

    before = _image(end, before_resource_id, image_references)
    terminal = _image(end, after_resource_id, image_references)
    if before is None or terminal is None:
        return UnknownPair("execution image roles are not uniquely bound")
    camera = _camera(before.resource)
    if camera is None or _camera(terminal.resource) != camera:
        return UnknownPair("execution images lack comparable camera metadata")

    # A read-only observation retains its own call_id. Never borrow an observation
    # that started before this execution finished, or an image from a later action.
    started = set()
    finished = set()
    for record in records[end_idx + 1:]:
        if record.domain != Domain.STATE or record.source != observe_source or not record.call_id:
            continue
        if record.event_type == "tool_started":
            if record.call_id in started or record.call_id in finished:
                return UnknownPair("ambiguous observation lifecycle")
            started.add(record.call_id)
        elif record.event_type == "tool_finished":
            if record.call_id in finished:
                return UnknownPair("ambiguous observation lifecycle")
            finished.add(record.call_id)
            if record.call_id not in started or record.status != "completed":
                continue
            matches = [ref for ref in record.resource_refs if _camera(ref) == camera]
            if not matches:
                continue
            if len(matches) != 1:
                return UnknownPair("ambiguous terminal observation")
            terminal = _image(record, matches[0].id, image_references)
            if terminal is None:
                return UnknownPair("terminal observation has no unique alias")
    return AttemptPair(before, terminal)
