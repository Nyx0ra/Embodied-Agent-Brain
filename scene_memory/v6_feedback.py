"""Adapt independent synthetic execution records to a pending V6 skill preview.

One run-relative clock, immutable source references and per-event time bounds
are supplied by the owner. Navigation targets and tolerances come from a
separate owner configuration, never the reported pose. No device access,
motion dispatch or effect verification occurs here.
"""
from copy import deepcopy

from .action_evidence import _id
from .desk_placement import _vector
from .handoff_review import pose_errors
from .v6_exchange import PROTOCOL
from .v6_log import _matches, _require, digest
from .v6_navigation import _STATION, _navigation


_SCOPE = ("task_id", "subgoal_id", "call_id", "scene_version", "skill", "target")
_CARRY = {"move_box", "retrieve_cup"}
_NON_PICK = {"open_drawer", "close_drawer", "place_seat"}
_STOP = ("StopMove", "BalanceStand")
_RETURN = ("control_released", "receiver_accepted")
_CLOSING = (*_STOP, *_RETURN)


def _pending(port):
    state = port.run.state
    req = state["pending"]
    if (req and req["kind"] == "skill_preview" and req["execution_authorized"] is False
            and not state["terminal"] and state["session"] == "synthetic"):
        return req
    return None


def feedback_started(port):
    """Prevent a partial structured handoff being superseded by a bare status."""
    req = _pending(port)
    history = port.run.state["guard_config"].get("execution_feedback", {})
    return req is not None and req["call_id"] in history


def _required(skill):
    phases = ["control_accepted"]
    if skill not in _NON_PICK:
        phases.append("grasp")
        if skill in _CARRY:
            phases.append("arrived")
        phases.append("release")
    return [*phases, "skill_result", *_CLOSING]


def _validate(row, scope, required, nav):
    _require(isinstance(row, dict) and _matches(row, **scope), "foreign execution record")
    kind = row.get("kind")
    allowed = set(scope) | {"kind", "source_ref", "interval_s", "verified", "status", "reason"}
    if kind == "arrived":
        allowed.update((*_STATION, "measured", "final_pose"))
    _require(kind in required and row.keys() <= allowed and _id(row.get("source_ref"))
             and type(row.get("verified")) is bool and row.get("status") in ("completed", "unknown", "failed")
             and ("reason" not in row or _id(row["reason"]))
             and (row["status"] != "failed" or "reason" in row)
             and _vector(row.get("interval_s"), 2) and 0 <= row["interval_s"][0] <= row["interval_s"][1],
             "invalid execution record")
    if kind == "arrived":
        _require(nav is not None and _matches(row, **{k: nav[k] for k in _STATION}),
                 "unregistered station, frame, map or units")
        _require("measured" not in row or type(row["measured"]) is bool, "invalid measurement flag")
        if "final_pose" in row:
            pose_errors(nav["goal"], row["final_pose"])


def _review(entry, required):
    """Allow delayed delivery. Order states by their measurement intervals."""
    known, failures = {}, []
    position = None
    last_index, last_end = -1, -1
    nav = entry.get("navigation")
    for row in sorted(entry["records"], key=lambda r: r["interval_s"][0]):
        kind = row["kind"]
        if not row["verified"] or row["status"] == "unknown":
            continue
        if kind == "arrived" and row["status"] == "completed":
            if row.get("measured") is not True or "final_pose" not in row:
                continue
            distance, yaw = pose_errors(nav["goal"], row["final_pose"])
            position = dict(position_error_m=distance, yaw_error_rad=yaw)
            if distance > nav["position_tolerance_m"] or yaw > nav["yaw_tolerance_rad"]:
                failures.append(dict(kind=kind, source_ref=row["source_ref"], reason="outside_station_tolerance"))
        sequence = required.index(kind)
        start, end = row["interval_s"]
        _require(start > last_end and sequence >= last_index, "overlapping or reversed execution stages")
        last_index, last_end = sequence, end
        if kind in known:
            # Only a later confirmed stop or handoff can resolve a failed
            # closing event. No retry is requested, and failure stays visible.
            _require(kind in _CLOSING and known[kind]["status"] == "failed", "duplicate execution stage")
        known[kind] = row
        if row["status"] == "failed":
            failures.append({k: row[k] for k in ("kind", "reason", "source_ref")})
    # A failed operation may have aborted before grasp, arrival or release.
    # Always require its explicit terminal result, settled stop and handoff.
    aborted = any(f["kind"] not in _CLOSING for f in failures)
    necessary = ["skill_result", *_CLOSING] if aborted else required
    missing = [k for k in necessary if k not in known or
               (k in _CLOSING and known[k]["status"] != "completed")]
    return dict(status="unknown" if missing else "failed" if failures else "completed",
                missing=missing, failures=failures, unresolved=bool(missing),
                stopped=not set(_STOP).intersection(missing),
                returned=not set(_RETURN).intersection(missing), navigation_error=position,
                execution_authorized=False, physical_result_verified=False)


def feedback_needs(port):
    """Read-only inventory. Remains bound to the original call after query_call."""
    req = _pending(port)
    if not req:
        return None
    scope = dict(run_id=port.run_id, **{k: req[k] for k in _SCOPE})
    required = _required(req["skill"])
    history = port.run.state["guard_config"].get("execution_feedback", {})
    entry = history.get(req["call_id"], dict(records=[]))
    clock = next((saved["clock_id"] for saved in history.values()), None)
    return dict(scope=scope, required=required, clock_id=clock,
                navigation_required="arrived" in required, **_review(entry, required))


def accept_feedback(port, feedback, *, navigation=None):
    """Ingest one non-empty batch for the current action, retaining partial evidence.

    feedback = {session: 'synthetic', clock_id, records}. Each record contains
    the scope from feedback_needs(), kind, unique source_ref, interval_s,
    verified and status. Failures include reason. Arrivals include station_id,
    frame_id, map_version, unit='m', angle_unit='rad', measured and final_pose
    {x,y,yaw}. navigation repeats the station binding and supplies the owner's
    goal {x,y,yaw}, position_tolerance_m and yaw_tolerance_rad.
    """
    needs = feedback_needs(port)
    _require(needs is not None, "no pending offline skill preview")
    scope, required = needs["scope"], needs["required"]
    _require(isinstance(feedback, dict) and set(feedback) == {"session", "clock_id", "records"}
             and feedback["session"] == "synthetic" and _id(feedback["clock_id"])
             and isinstance(feedback["records"], list) and feedback["records"], "invalid feedback batch")
    config = port.run.state["guard_config"]
    history = config.get("execution_feedback", {})
    call = scope["call_id"]
    entry = deepcopy(history.get(call, dict(clock_id=feedback["clock_id"], records=[])))
    _require(entry["clock_id"] == feedback["clock_id"], "changed execution clock")
    if navigation is not None:
        _require(needs["navigation_required"], "unexpected navigation configuration")
        _navigation(navigation)
        _require("navigation" not in entry or digest(navigation) == digest(entry["navigation"]),
                 "changed station configuration")
        entry["navigation"] = deepcopy(navigation)
    sources = set()
    previous = -1
    for key, saved in history.items():
        _require(saved["clock_id"] == feedback["clock_id"], "changed execution clock")
        for row in saved["records"]:
            sources.add(row["source_ref"])
            if key != call:
                previous = max(previous, row["interval_s"][1])
    for row in feedback["records"]:
        _validate(row, scope, required, entry.get("navigation"))
        _require(row["source_ref"] not in sources and row["interval_s"][0] > previous,
                 "repeated source or stale execution interval")
        sources.add(row["source_ref"])
        entry["records"].append(deepcopy(row))
    result = _review(entry, required)
    reply = {k: scope[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version")}
    reply.update({k: result[k] for k in ("status", "stopped", "returned")})
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))
    config.setdefault("execution_feedback", {})[call] = entry
    return dict(call_id=call, skill=scope["skill"], **result)
