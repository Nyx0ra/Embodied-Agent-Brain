"""Durable owner for one offline V6 run. Never dispatch a skill.

A transaction covers validation, acceptance, the next decision and its
checkpoint. The DB is owner-private. A status read polls an outstanding
call, it does not re-issue the original preview.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .v6_exchange import V6Exchange, loads
from .v6_feedback import feedback_needs
from .v6_intake import ingest
from .v6_joint import EvidenceTaskRun
from .v6_log import MISSING_WATER_REGION, digest
from .v6_modules import accept_return, adapt, configure, process_adapter, return_missing, sensor_required
from .v6_preflight import check_plan, preflight


@contextmanager
def _db(folder, *, create=False, write=False):
    path = Path(folder) / "owner.sqlite3"
    if create:
        path.parent.mkdir(parents=True, exist_ok=False)
    mode = "rwc" if create else "rw" if write else "ro"
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=5)
    try:
        with db:
            if create or write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")
            if create:
                db.execute("CREATE TABLE steps (seq INTEGER PRIMARY KEY, body TEXT NOT NULL, head TEXT UNIQUE NOT NULL)")
            yield db
    finally:
        db.close()


def _records(db, expect):
    previous = None
    for n, (seq, raw, head) in enumerate(db.execute("SELECT seq, body, head FROM steps ORDER BY seq"), 1):
        row = loads(raw)
        if (seq != n or row["step"] != n or row["parent"] != previous or digest(row) != head):
            raise ValueError("damaged run history")
        previous = head
        yield row, head
    if previous is None or (expect is not None and previous != expect):
        raise ValueError("empty run or stale owner head")


def _restore(db, expect):
    first = None
    for row, head in _records(db, expect):
        if first is None:
            first = row
    cp = row["checkpoint"]
    port = V6Exchange.resume(first["plan"], cp, run_id=first["checkpoint"]["run_id"],
                             latest_sha256=cp["sha256"])
    check_plan(port.run.task, first["instruction"], port.run.plan)
    return port, first["instruction"], row, head


def _report(port, instruction, services, *, poll=False):
    registered = dict(services or {})
    registered.update({"memory.save": _append, "memory.load": _restore})
    check = preflight(port, instruction, services=registered)
    if check["request"]["kind"] == "skill_preview" and check["decision"] == "need_reference":
        raise ValueError("bind the pre-action white reference before the first preview")
    if check["request"].get("skill") == "shelve_bowl":
        state = port.run.state
        white = state["guard_config"]["placement_policy"]["white_start"]
        if (white["frame_ref"] != state["frame_id"]
                or white["id"] != state["observations"].get("original_id")):
            raise ValueError("white reference does not belong to this shelf observation")
    packet = port.next()
    if packet["request"] != check["request"]:
        raise ValueError("preflight and host disagree")
    if poll and packet["request"]["kind"] in ("observe", "verify_effect", "skill_preview"):
        raise ValueError("uncommitted decision in stored state")
    feedback = feedback_needs(port)
    modules = "module_profile" in port.run.state["guard_config"]
    if feedback is not None:
        # The legacy bare receipt is internal to the adapter. Never advertise
        # that unsupported input to the provider, including on a restart.
        packet.update(reply_schema=None, feedback_required=feedback["missing"].copy())
        if modules:
            packet["attachments"] = [flag for stage, flag in (
                ("arrived", "arrival"), ("skill_result", "tool-events")) if stage in feedback["missing"]]
    elif modules:
        pending = port.run.state["pending"] or {}
        if port.run.task == "01" and packet["request"].get("reason") == MISSING_WATER_REGION:
            anchor = {k: port.run.state[k] for k in ("task_id", "after_call", "frame_id")}
            packet.update(reply_schema=None, attachments=["clarification"],
                          clarification_anchor=dict(anchor, run_id=port.run_id))
        if pending.get("kind") in ("observe", "verify_effect"):
            packet.update(reply_schema=None, attachments=["view"])
            if packet["request"]["kind"] == "query_call":
                # Recovery exports only the original bindings and requested
                # fields. Do not change the poll into another capture request.
                packet["observation_binding"] = {k: pending[k] for k in
                                                 ("kind", "after_call", "fields")}
        if (port.run.task == "03" and pending.get("subgoal_id") == "box"
                and pending["kind"] == "observe" and "equipment_reference" in pending["fields"]):
            packet["attachments"].append("return-trip")
        settings = port.run.state["guard_config"]
        profile = settings["module_profile"]
        if (profile.get("require_process") and pending.get("subgoal_id") == "shelf"
                and pending["kind"] == "observe" and not settings.get("placement_policy")):
            packet["attachments"].append("view-config")
        if process_adapter(port.run.task, profile, pending):
            packet["attachments"].append("process")
        sensor = sensor_required(port.run.task, profile, pending)
        if sensor:
            packet["attachments"].append("rgbd")
            if profile.get("require_visual"):
                packet["attachments"].append("visual")
        if pending.get("subgoal_id") == "stage":
            if not sensor:
                packet["attachments"].extend(["view-config", "rgbd"])
            if pending["kind"] == "observe":
                missing = return_missing(port.run.task, settings, pending)
                if missing is None:
                    packet["attachments"].append("return-trip")
                elif missing:
                    packet.update(attachments=["return-trip"], return_missing=missing,
                                  return_scope=dict(run_id=port.run_id, task_id=pending["task_id"],
                                                    box_call_id=pending["after_call"], desk_id=profile["desk_id"]))
                else:
                    packet["return_accepted"] = True
    return dict(packet=packet, preflight=check, feedback=feedback,
                completed=list(port.run.state["done"]), verified=list(port.run.state["actions_verified"]),
                execution_authorized=False, physical_result_verified=False)


def _append(db, port, instruction, services, *, step=1, parent=None, receipt=None, input_sha256=None):
    result = _report(port, instruction, services)
    row = dict(step=step, parent=parent, receipt=receipt, input_sha256=input_sha256,
               checkpoint=port.checkpoint(), request=result["packet"]["request"])
    if step == 1:
        row.update(plan=port.run.plan, instruction=instruction)
    head = digest(row)
    db.execute("INSERT INTO steps VALUES (?, ?, ?)",
               (step, json.dumps(row, ensure_ascii=False, allow_nan=False), head))
    return dict(result, step=step, head=head, receipt=receipt)


def start(folder, plan, instruction, *, policy=None, native=None, services=None, module_profile=None):
    """Create a new directory. Optional native handoffs use the existing 01/05 checks."""
    run = (EvidenceTaskRun(plan, plan["task_id"], placement_policy=policy) if native is None else
           EvidenceTaskRun.from_native(plan, native, placement_policy=policy))
    check_plan(run.task, instruction, plan)
    port = V6Exchange(run)
    if module_profile is not None:
        if native is not None:
            raise ValueError("module mode requires execution records from the start")
        configure(port, module_profile)
    with _db(folder, create=True) as db:
        return _append(db, port, instruction, services)


def _fingerprint(incoming):
    # RGB-D callers may supply native grids instead of the CLI's JSON arrays.
    if "save" in incoming:
        raise ValueError("the run owns the checkpoint writer")
    raw = incoming
    if "rgbd" in incoming:
        images = incoming["rgbd"]
        if not isinstance(images, (tuple, list)) or len(images) != 3 or not all(isinstance(b, bytes) for b in images):
            raise ValueError("expected color, depth and camera file bytes")
        raw = dict(incoming, rgbd=[sha256(b).hexdigest() for b in images])
    visual = incoming.get("visual")
    if isinstance(visual, dict) and "planes" in visual:
        planes = visual["planes"]
        if not isinstance(planes, dict) or not all(type(b) is bytes for b in planes.values()):
            raise ValueError("expected visual plane bytes")
        raw = dict(raw, visual=dict(visual, planes={key: sha256(b).hexdigest() for key, b in planes.items()}))
    try:
        fingerprint = digest(raw)
    except TypeError:
        if incoming.get("view") is None:
            raise ValueError("expected JSON input") from None
        import numpy as np

        def pixels(value):
            if not isinstance(value, np.ndarray) or value.dtype.kind not in "bu":
                raise ValueError("expected unsigned or boolean image planes")
            return value.tolist()

        fingerprint = digest(json.loads(json.dumps(raw, default=pixels, allow_nan=False)))
    return fingerprint


def _submit(db, expect, services, incoming, *, require_modules=False):
    fingerprint = _fingerprint(incoming)
    port, instruction, last, parent = _restore(db, expect)
    if require_modules and "module_profile" not in port.run.state["guard_config"]:
        raise ValueError("not a module session")
    if feedback_needs(port) is not None and incoming.get("feedback") is None:
        raise ValueError("this action requires structured feedback")
    if set(incoming) == {"return_trip"}:
        receipt = accept_return(port, incoming["return_trip"])
    else:
        values = dict(incoming)
        adapt(port, values)
        receipt = ingest(port, **values)
    return _append(db, port, instruction, services, step=last["step"] + 1, parent=parent,
                   receipt=receipt, input_sha256=fingerprint)


def submit(folder, *, expect=None, services=None, **incoming):
    """Consume exactly one correlated input. Concurrent writers serialize on the DB."""
    with _db(folder, write=True) as db:
        return _submit(db, expect, services, incoming)


def _status(db, expect, services):
    port, instruction, last, head = _restore(db, expect)
    result = _report(port, instruction, services, poll=True)
    if port.checkpoint() != last["checkpoint"]:
        raise ValueError("poll changed the run")
    return dict(result, step=last["step"], head=head, receipt=last["receipt"])


def status(folder, *, expect=None, services=None):
    """Return a read-only poll. A query is never written back as a fresh preview."""
    with _db(folder) as db:
        return _status(db, expect, services)


def history(folder, *, expect=None):
    """Return owner diagnostics without exporting full checkpoints to a provider."""
    with _db(folder) as db:
        return [dict(step=row["step"], head=head, request=row["request"], receipt=row["receipt"],
                     input_sha256=row["input_sha256"]) for row, head in _records(db, expect)]
