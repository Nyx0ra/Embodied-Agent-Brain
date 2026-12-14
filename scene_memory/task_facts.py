"""Opt-in, read-only planning tool over offline 619 observations in the host journal."""

from hashlib import sha256
import json

from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.memory.files import leaf_id, write_json
from primitive_vla.tools.contracts import ToolResult, ToolSpec

from .brain_skills import _task_journal
from .demo_contract import CHAINS, EFFECTS, REVIEWS, review_history

TOOL = "state.brain.task_facts"
SOURCE = "host.brain.task_facts.v1"


def _record_type(index, data):
    if not index:
        return "checkpoint"
    return "action_evidence" if "event" in data else "observation"


def _encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False)


def _head(records):
    # Independent of the mutable session snapshot. A previous pointer alone
    # cannot distinguish a truncated journal from a shorter valid history.
    payload = _encode([r.to_dict() for r in records]).encode("utf-8")
    return {"version": 1, "count": len(records), "last_id": records[-1].id,
            "sha256": sha256(payload).hexdigest()}


def _check_scope(data, checkpoint):
    if (not isinstance(data, dict) or data.get("source") != "synthetic_fixture"
            or data.get("synthetic", True) is not True
            or data.get("real_dispatch_authorized", False) is not False):
        raise ValueError("offline synthetic evidence required")
    keys = ["task_id", "scene_version"]
    if "session_id" in checkpoint or "session_id" in data:
        keys.append("session_id")
    for key in keys:
        if not isinstance(data.get(key), str) or not data[key].strip() or data[key] != checkpoint.get(key):
            raise ValueError(f"invalid evidence scope: {key}")


class TaskFacts:
    """One host writer, immutable checkpoint and ordered reports. No planner write API."""

    def __init__(self, agent):
        self.agent = agent
        agent.registry.register(ToolSpec(
            TOOL, Domain.STATE,
            "Read current task facts and any requested follow-up observation. "
            "Historical records may be obsolete. Candidates never authorize motion.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            {"type": "object"}, SOURCE), self)

    def _head_path(self, session):
        return self.agent.memory.directory / "task_fact_heads" / f"{leaf_id(session.id)}.json"

    def _history(self, session):
        if self.agent.sessions.get(session.id) is not session or tuple(session.allowed_tools or ()) != (TOOL,):
            raise ValueError("expected a dedicated read-only session")
        rows = _task_journal(self.agent.memory, session.id, session.task_id)
        goals = [r.payload["goal"] for r in rows if r.source == "planning" and r.event_type == "task_created"]
        if goals != [session.goal]:
            raise ValueError("task goal changed or missing")
        records = [r for r in rows if r.source == SOURCE]
        if any(not isinstance(r.payload, dict) or type(r.payload.get("index")) is not int for r in records):
            raise ValueError("invalid evidence index")
        records.sort(key=lambda r: r.payload["index"])
        path = self._head_path(session)
        if records or path.exists():
            if (not records or not path.is_file()
                    or _encode(json.loads(path.read_text(encoding="utf-8"))) != _encode(_head(records))):
                raise ValueError("task evidence missing or changed")
        for i, record in enumerate(records):
            p = record.payload
            if (record.domain != Domain.STATE or record.status != "recorded"
                    or record.event_type != _record_type(i, p["data"])
                    or p["index"] != i or p["robot_id"] != session.robot_id
                    or p["previous"] != (records[i - 1].id if i else None)):
                raise ValueError("inconsistent task evidence")
            _check_scope(p["data"], records[0].payload["data"])
        if records and records[0].payload["data"]["instruction"] != session.goal:
            raise ValueError("checkpoint goal changed")
        return records

    def _append(self, session, records, data, **metadata):
        if session.status not in {"ready", "paused"} or self.agent.router.active(session.id):
            raise ValueError("pause the task before recording evidence")
        payload = dict(index=len(records), previous=records[-1].id if records else None,
                       robot_id=session.robot_id, data=json.loads(_encode(data)), **metadata)
        # A resumed planner must query the new revision before using a cached candidate.
        if session.last_result.get("name") == TOOL:
            session.last_result = {}
            session.last_result_record_id = None
            self.agent.memory.save_session(session.to_dict())
        record = Record(session.id, session.task_id, SOURCE, Domain.STATE,
                        _record_type(len(records), data), "recorded", payload)
        # Publish the expected head first. An interruption between these writes
        # stops recovery for reconciliation rather than re-offering an action.
        path = self._head_path(session)
        path.parent.mkdir(exist_ok=True)
        write_json(path, _head([*records, record]))
        return self.agent.memory.write(record).id

    def bind(self, session, kind, checkpoint):
        records = self._history(session)
        if records or (kind not in REVIEWS and kind not in CHAINS):
            raise ValueError("already bound or unknown review")
        _check_scope(checkpoint, checkpoint)
        if (checkpoint.get("instruction") != session.goal or checkpoint.get("synthetic") is not True
                or checkpoint.get("real_dispatch_authorized") is not False):
            raise ValueError("expected an offline checkpoint for this goal")
        return self._append(session, records, checkpoint, kind=kind)

    def observe(self, session, observation):
        """Append a scoped observation or a typed action receipt/view. Never invoke an action."""
        records = self._history(session)
        if not records:
            raise ValueError("missing checkpoint")
        _check_scope(observation, records[0].payload["data"])
        if not isinstance(observation.get("call_id"), str) or not observation["call_id"].strip():
            raise ValueError("missing observation call_id")
        # Byte-equivalent redelivery costs no budget. Keep conflicting reports
        # visible to the reviewer so an earlier candidate cannot silently survive.
        for record in records[1:]:
            if _encode(record.payload["data"]) == _encode(observation):
                return record.id
        return self._append(session, records, observation)

    def view(self, session):
        records = self._history(session)
        if not records:
            raise ValueError("missing checkpoint")
        first = records[0].payload
        checkpoint = first["data"]
        kind = first["kind"]
        rows = [r.payload["data"] for r in records[1:]]
        result = review_history(kind, checkpoint, rows)
        result["session_id"] = checkpoint.get("session_id", session.id)
        return dict(result, fact_record_ids=[r.id for r in records])

    async def execute(self, arguments, context):
        try:
            session = self.agent.sessions[context.session_id]
            if arguments or (session.task_id, session.robot_id) != (context.task_id, context.robot_id):
                raise ValueError("invalid task or arguments")
            return ToolResult(self.view(session))
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ToolError(Failure.PRECONDITION, str(error)) from error

    async def cancel(self, context):
        return True
