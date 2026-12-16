"""Replay owner-supplied JSONL against a durable 619 V6 session."""

from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
import sqlite3

from . import v6_runtime as runtime
from .v6_exchange import loads


_INPUTS = {"reply", "view", "clarification", "feedback"}
_ATTACHMENTS = {"config", "regions", "initial_reference", "navigation", "arrival", "tool_events", "return_trip",
                "rgbd", "visual", "process"}
_METADATA = {"run_id", "expect"}
_SCOPE = ("task_id", "call_id", "subgoal_id", "scene_version")
_ERRORS = (OSError, ValueError, sqlite3.Error, RecursionError)


class _FieldError(ValueError):
    def __init__(self, field, reason):
        super().__init__(reason)
        self.field = field


def _file(base, name, field):
    if not isinstance(name, str) or not name.strip():
        raise _FieldError(field, "expected a relative file path")
    parts = PureWindowsPath(name)
    if parts.anchor or ".." in parts.parts or ":" in name or "\x00" in name:
        raise _FieldError(field, "file reference must stay inside the JSONL directory")
    try:
        target = base.joinpath(*parts.parts).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _FieldError(field, "referenced file is unavailable") from exc
    if not target.is_relative_to(base):
        raise _FieldError(field, "file reference must stay inside the JSONL directory")
    if not target.is_file():
        raise _FieldError(field, "referenced path must be a regular file")
    try:
        return target.read_bytes()
    except OSError as exc:
        raise _FieldError(field, "referenced file could not be read") from exc


def _json(raw, field):
    try:
        return loads(raw)
    except (ValueError, RecursionError) as exc:
        raise _FieldError(field, str(exc)) from exc


def _object(value, field):
    if type(value) is not dict:
        raise _FieldError(field, "expected a JSON object")
    return value


def _journal(base, name, field):
    """Resolve a local JSONL stream, retaining the original record objects."""
    for i, line in enumerate(_file(base, name, field).splitlines(), 1):
        if line.strip():
            label = f"{field}[line {i}]"
            yield _object(_json(line, label), label)


def _expand(base, record, field):
    """Select only a unique ordered lifecycle, never infer an ID by proximity."""
    if "journal" not in record:
        return record
    name = field + ".journal"
    source = _journal(base, record["journal"], name)
    if field == "tool_events":
        if set(record) != {"journal", "binding"}:
            raise _FieldError(field, "expected only a tool binding and journal")
        binding = _object(record["binding"], field + ".binding")
        call = binding.get("native_call_id")
        if not isinstance(call, str) or not call.strip():
            raise _FieldError(field + ".binding.native_call_id", "missing native call")
        rows = [r for r in source if r.get("call_id") == call and r.get("event_type") in
                ("tool_started", "stop_unconfirmed", "tool_finished")]
        if [r["event_type"] for r in rows] != ["tool_started", "tool_finished"]:
            raise _FieldError(name, "missing, ambiguous or unresolved tool lifecycle")
        return dict(binding=binding, started=rows[0], finished=rows[1])
    if set(record) != {"journal", "scope", "clock_id", "interval_s", "correlation"}:
        raise _FieldError(field, "expected navigation journal and owner bindings only")
    correlation = _object(record["correlation"], field + ".correlation")
    binding = {k: v for k, v in record.items() if k != "journal"}
    return dict(binding, **navigation_packets(source, correlation, field=field))


def navigation_packets(source, correlation, *, field="arrival"):
    """Extract a single recorded lifecycle, without manufacturing a V6 binding."""
    name = field + ".journal"
    request_id = correlation.get("request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        raise _FieldError(field + ".correlation.request_id", "missing TCP request ID")
    rows = []
    for event in source:
        raw = _object(event.get("raw"), name) if event.get("type") == "navigation_event" else event
        if raw.get("request_id") != request_id:
            continue
        if raw.get("type") in ("agent_call", "navigate", "goal_accepted", "result", "goal_rejected", "cancel_ack"):
            if event.get("ros_action_goal_uuid") and event["ros_action_goal_uuid"] != correlation.get("ros_goal_uuid"):
                raise _FieldError(name, "unmatched ROS goal UUID")
            rows.append(raw)
    if (len(rows) != 3 or rows[0]["type"] not in ("agent_call", "navigate")
            or [r["type"] for r in rows[1:]] != ["goal_accepted", "result"]):
        raise _FieldError(name, "missing, ambiguous or cancelled navigation lifecycle")
    return dict(request=rows[0], accepted=rows[1], response=rows[2])


def visual_files(base, value):
    if "planes" not in value:
        return value
    planes = _object(value["planes"], "visual.planes")
    if not {"depth", "depth_source", "body_mask"} <= planes.keys() <= {"depth", "depth_source", "body_mask", "dynamic"}:
        raise _FieldError("visual.planes", "unexpected set of visual planes")
    return dict(value, planes={k: _file(base, v, "visual.planes." + k) for k, v in planes.items()})


def _input(raw, base):
    row = _object(_json(raw, "$"), "$")
    if "protocol" in row:
        return {"reply": row}, {}
    if "records" in row:
        return {"feedback": row}, {}
    unrecognized = row.keys() - _INPUTS - _ATTACHMENTS - _METADATA
    if unrecognized:
        raise _FieldError(sorted(unrecognized)[0], "unexpected import field")
    if len(row.keys() & _INPUTS) != 1 and row.keys() - _METADATA != {"return_trip"}:
        raise _FieldError("$", "expected exactly one of reply, view, clarification or feedback")
    incoming = {}
    metadata = {}
    for field, value in row.items():
        if field in _METADATA:
            if not isinstance(value, str) or not value.strip():
                raise _FieldError(field, "expected a nonempty string")
            metadata[field] = value
        elif field == "rgbd":
            if type(value) is not list or len(value) != 3:
                raise _FieldError(field, "expected three relative paths for color, depth and camera")
            incoming[field] = [_file(base, name, f"rgbd[{i}]") for i, name in enumerate(value)]
        else:
            if isinstance(value, str):
                value = _json(_file(base, value, field), field)
            value = _object(value, field)
            if field == "visual":
                value = visual_files(base, value)
            elif field in ("tool_events", "arrival"):
                value = _expand(base, value, field)
            elif field == "return_trip" and "arrival" in value:
                nested = "return_trip.arrival"
                value = dict(value, arrival=_expand(base, _object(value["arrival"], nested), nested))
            incoming[field] = value
    return incoming, metadata


def _binding(body, scope, field):
    for name, expected in scope.items():
        if name not in body:
            raise _FieldError(f"{field}.{name}", "missing request binding")
        if type(body[name]) is not type(expected) or body[name] != expected:
            raise _FieldError(f"{field}.{name}", "does not match the pending request")


def _scope(incoming, current):
    packet = current["packet"]
    observation = current["preflight"]["observation"] or {}
    req = observation.get("request", packet["request"])
    kind = req["kind"]
    run = {"run_id": packet["run_id"]}
    if set(incoming) == {"return_trip"}:
        if not packet.get("return_missing"):
            raise _FieldError("return_trip", "no staged return pending")
        return
    if kind == "query_call":
        if "feedback" not in incoming:
            raise _FieldError("feedback", "pending action requires structured feedback for its original call")
        batch = incoming["feedback"]
        if type(batch.get("records")) is not list:
            raise _FieldError("feedback.records", "expected a list of records")
        scope = current["feedback"]["scope"]
        for i, record in enumerate(batch["records"]):
            field = f"feedback.records[{i}]"
            _binding(_object(record, field), scope, field)
    elif kind in ("observe", "verify_effect"):
        scope = {key: req[key] for key in (*_SCOPE, "after_call")}
        if "reply" in incoming:
            _binding(incoming["reply"], run, "reply")
            body = _object(incoming["reply"].get("reply"), "reply.reply")
            _binding(body, scope, "reply.reply")
            field = "reply.reply.frame_seq"
        elif "view" in incoming:
            body = incoming["view"]
            _binding(body, {**run, **scope}, "view")
            field = "view.frame_seq"
        else:
            raise _FieldError("$", "pending observation requires a reply or view")
        sequence = body.get("frame_seq")
        if type(sequence) is not int or sequence < observation["minimum_frame_seq"]:
            raise _FieldError(field, "missing, invalid or stale frame sequence")
    elif kind == "paused" and (packet.get("reply_schema") is not None or "clarification_anchor" in packet):
        if "clarification" in incoming:
            anchor = packet.get("clarification_anchor", {**run, "task_id": req["task_id"]})
            _binding(incoming["clarification"], anchor, "clarification")
        elif "reply" in incoming:
            _binding(incoming["reply"], run, "reply")
        else:
            raise _FieldError("clarification", "paused request requires its original clarification")
    else:
        raise _FieldError("$", "no compatible pending request")


def _pending(current):
    if current is None:
        return None
    packet, preflight, feedback = current["packet"], current["preflight"], current["feedback"]
    observation = preflight["observation"] or {}
    request = observation.get("request", packet["request"])
    return dict(kind=request["kind"], call_id=request.get("call_id"), reason=request.get("reason"),
                fields=request.get("fields", []), previous_unknown=observation.get("previous_unknown", []),
                feedback_missing=feedback["missing"] if feedback is not None else [],
                attachments=packet.get("attachments", []), return_missing=packet.get("return_missing", []),
                prerequisites=preflight["prerequisites"],
                missing_services=preflight["current"]["missing"])


@contextmanager
def _session(folder, dry_run):
    if not dry_run:
        yield (lambda expect=None: runtime.status(folder, expect=expect),
               lambda expect: runtime.history(folder, expect=expect),
               lambda expect, incoming: runtime.submit(folder, expect=expect, **incoming))
        return
    db = sqlite3.connect(":memory:")
    try:
        with runtime._db(folder) as source:
            source.backup(db)

        def submit(expect, incoming):
            with db:
                db.execute("BEGIN IMMEDIATE")
                return runtime._submit(db, expect, None, incoming)

        yield (lambda expect=None: runtime._status(db, expect, None),
               lambda expect: [dict(step=row["step"], head=head, input_sha256=row["input_sha256"])
                               for row, head in runtime._records(db, expect)], submit)
    finally:
        db.close()


def _diagnostic(line, error, incoming):
    if isinstance(error, _FieldError):
        field = error.field
    else:
        reason = str(error)
        if reason.startswith("message."):
            field = reason.partition(":")[0].replace("message.", "reply.", 1)
        elif "stale owner head" in reason:
            field = "expect"
        else:
            field = next(iter(_INPUTS & incoming.keys()), "return_trip" if set(incoming) == {"return_trip"} else "$")
    return dict(line=line, field=field, reason=str(error))


def _check_metadata(metadata, run_id, expect):
    if metadata.get("run_id", run_id) != run_id:
        raise _FieldError("run_id", "does not match this run")
    if metadata.get("expect", expect) != expect:
        raise _FieldError("expect", "does not match the owner head before this line")


def import_log(folder, path, *, expect=None, dry_run=False):
    """Import a valid prefix and locate the first incompatible row.

    An already committed prefix is recognized by the runtime's persisted input
    fingerprints. Later rows are validated through the same transaction used by
    submit. Dry runs execute that transaction against an in-memory snapshot.
    """
    rows, error, current, initial = [], None, None, None
    line, incoming = 0, {}
    try:
        with _session(folder, dry_run) as (status, history, submit):
            current = initial = status()
            head = initial["head"]
            run_id = initial["packet"]["run_id"]
            if expect is not None and expect != head:
                raise _FieldError("expect", "stale owner head")
            prior = history(head)
            stored = {row["input_sha256"]: i for i, row in enumerate(prior) if row["input_sha256"] is not None}
            last_skip = None
            applied = set()
            path = Path(path).resolve(strict=True)
            try:
                with path.open("rb") as stream:
                    for line, raw in enumerate(stream, 1):
                        if line == 1:
                            raw = raw.removeprefix(b"\xef\xbb\xbf")
                        if not raw.strip():
                            continue
                        incoming = {}
                        current = status(head)
                        if current["packet"]["run_id"] != run_id:
                            raise _FieldError("run_id", "owner run changed during import")
                        incoming, metadata = _input(raw, path.parent)
                        fingerprint = runtime._fingerprint(incoming)
                        index = stored.get(fingerprint)
                        if index is not None:
                            if applied or (last_skip is not None and index != last_skip + 1):
                                raise _FieldError("$", "already committed rows must form an ordered prefix")
                            _check_metadata(metadata, run_id, prior[index - 1]["head"])
                            last_skip = index
                            rows.append(dict(line=line, status="skipped", step=prior[index]["step"],
                                             head=prior[index]["head"]))
                            continue
                        if fingerprint in applied:
                            raise _FieldError("$", "input row repeated after the committed prefix")
                        if last_skip is not None and last_skip != len(prior) - 1:
                            raise _FieldError("$", "log diverges before the latest committed row")
                        _check_metadata(metadata, run_id, head)
                        _scope(incoming, current)
                        current = submit(head, incoming)
                        applied.add(fingerprint)
                        head = current["head"]
                        rows.append(dict(line=line, status="validated" if dry_run else "imported",
                                         step=current["step"], head=head, receipt=current["receipt"]))
                current = status(head)
            except _ERRORS as exc:
                error = _diagnostic(line, exc, incoming)
                # A compare-and-swap rejection may indicate another owner
                # committed first. Return its actual pending request if readable.
                try:
                    current = status()
                except _ERRORS:
                    pass
    except _ERRORS as exc:
        error = _diagnostic(line, exc, incoming)

    initial_head = initial["head"] if initial else None
    current_head = current["head"] if current else None
    return dict(status="blocked" if error else "ok", run_id=initial["packet"]["run_id"] if initial else None,
                dry_run=dry_run, initial_head=initial_head, head=initial_head if dry_run else current_head,
                simulated_head=current_head if dry_run else None, step=current["step"] if current else None,
                imported=sum(row["status"] == "imported" for row in rows),
                skipped=sum(row["status"] == "skipped" for row in rows),
                validated=sum(row["status"] in ("imported", "validated") for row in rows),
                rows=rows, error=error, current=current, pending=_pending(current),
                execution_authorized=False, physical_result_verified=False)
