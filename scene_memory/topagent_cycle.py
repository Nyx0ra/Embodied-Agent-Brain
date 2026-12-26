"""Correlate native TopAgent receipts and read the resulting action cycle."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

from .action_evidence import _id
from .topagent_effect import _external
from .topagent_native_slot import NATIVE_SLOT_SKILL
from .v6_log import _matches, digest


_TERMINAL = ("ok", "failed", "rejected")
_NATIVE_RECEIPT = "native_return_sha256"
_LIVE_RETURN = ContextVar("topagent_reviewed_return", default=None)


def _receipt_scope(run_id, task_id, action):
    return dict(run_id=run_id, task_id=task_id, call_id=action["call_id"],
                scene_version=action["scene_version"])


def _receipt_digest(envelope, action):
    try:
        return digest(dict(envelope=envelope, step_id=action["step_id"], skill=action["skill"]))
    except (TypeError, ValueError, RecursionError):
        return None


def attach_native_returns(registry, native_registry=None):
    """Preserve the source registry's receipt validation, lease and recovery."""
    if native_registry is None:
        return registry
    recovery = getattr(native_registry, "recovery", None)
    if recovery is not None and getattr(registry, "recovery", None) is None:
        registry.recovery = recovery
    accept = getattr(native_registry, "accept_return", None)
    if not callable(accept):
        return registry

    def accept_return(call, result, run_id, task_id):
        scope = _receipt_scope(run_id, task_id, call)
        fingerprint = _receipt_digest(dict(scope, result=result), call)
        summary = accept(call, result, run_id, task_id)
        # The delegate must accept the original first. Only the digest crosses the
        # host's public result boundary, alongside its existing terminal summary.
        return dict(summary, data=dict(summary["data"], **{_NATIVE_RECEIPT: fingerprint}))

    registry.accept_return = accept_return
    return registry


@contextmanager
def capture_reviewed_return(session, envelope):
    """Keep an ordinary receipt digest available while deliver runs its observers."""
    live = None
    pending = session.state.get("pending") or {}
    if pending.get("kind") in ("external", "unknown_outcome"):
        call = session.state["calls"].get(pending["call_id"])
        if call and call["role"] == "action" and not call.get("native_return"):
            scope = _receipt_scope(session.run_id, session.task_id, call)
            if _matches(envelope, **scope) and set(envelope) == {*scope, "result"}:
                live = (session, session.state["seq"], _receipt_digest(envelope, call))
    token = _LIVE_RETURN.set(live)
    try:
        yield
    finally:
        _LIVE_RETURN.reset(token)


def control_problem(receipt, *, clock_id=None, exposure_ns=None, attempted_failure=False):
    """Check one trusted terminal receipt, optionally against an exposure in its clock.

    This is the timing gate only. The caller must still check the action scope
    and its return fields. Neither a host arrival time nor a raw camera tick
    substitutes for a linked exposure. Release and standstill may come in
    either order; we require both before any terminal image.
    """
    if not _external(receipt):
        return "missing_control_receipt"
    result = receipt.get("result")
    allowed = _TERMINAL if attempted_failure else ("ok",)
    if not _external(result) or result.get("status") not in allowed:
        return "execution_result_required"
    data = result.get("data")
    if not _external(data) or data.get("control_returned") is not True:
        return "control_return_required"
    if data.get("sent") is False:
        return "action_attempt_required"
    if not _id(data.get("clock_id")):
        return "control_clock_required"
    keys = ("operation_start_ns", "execution_ended_ns", "control_release_ns", "standstill_ns")
    for key in keys:
        if type(data.get(key)) is not int or data[key] < 0:
            return key + "_required"
    start, end, release, still = (data[k] for k in keys)
    if not start < end <= release or still <= start:
        return "control_order_conflict"
    if clock_id is not None or exposure_ns is not None:
        if not _matches(data, clock_id=clock_id) or type(exposure_ns) is not int:
            return "linked_exposure_required"
        if exposure_ns <= max(release, still):
            return "post_settle_exposure_required"
    return None


def _timed_record(row, key, scope, refs):
    if (not _external(row) or not _matches(row, kind=key, status="completed", **scope)
            or not _id(row.get("source_ref")) or row["source_ref"] in refs
            or type(row.get("at_ns")) is not int or row["at_ns"] < 0):
        return None
    refs.add(row["source_ref"])
    return row["at_ns"]


def stopped(records, scope, low, high, refs):
    """Match the two distinct controller records that establish physical stop."""
    if not isinstance(records, dict):
        return False
    stop, balance = (_timed_record(records.get(k), k, scope, refs) for k in ("StopMove", "BalanceStand"))
    return stop is not None and balance is not None and low <= stop < balance <= high


def handoff_problem(receipt, *, before_ns=None, clock_id=None, exposure_ns=None):
    """Check independent stop and transfer records even for a failed attempt."""
    if problem := control_problem(receipt, clock_id=clock_id, exposure_ns=exposure_ns,
                                  attempted_failure=True):
        return problem
    data = receipt["result"]["data"]
    events = data.get("control_events")
    if not isinstance(events, dict):
        return "control_records_required"
    scope = dict(clock_id=data["clock_id"], **{key: receipt.get(key) for key in ("run_id", "task_id", "call_id")})
    refs = set()
    accepted = _timed_record(events.get("control_accepted"), "control_accepted", scope, refs)
    if (accepted is None or accepted > data["operation_start_ns"]
            or before_ns is not None and accepted <= before_ns):
        return "control_acceptance_required"
    if not stopped(events, scope, data["execution_ended_ns"], data["standstill_ns"], refs):
        return "stop_move_and_balance_stand_required"
    returned = _timed_record(events.get("receiver_accepted"), "receiver_accepted", scope, refs)
    if returned is None or returned < data["control_release_ns"]:
        return "receiver_acceptance_required"
    if exposure_ns is not None and returned >= exposure_ns:
        return "post_handoff_exposure_required"
    return None


def observation_cutoff(session, invalidated_seq=None):
    """Invalidate the previous view on a native resume or failed refresh.

    Audit and state sequence numbers are different. Match through the
    observation call and return a *state* sequence for downstream checks.
    """
    if invalidated_seq is not None and (type(invalidated_seq) is not int or invalidated_seq < 0):
        raise ValueError("invalid_observation_cutoff")
    limit = max(invalidated_seq or 0, session.state.get("story_restart_seq", 0))
    latest = next((o for o in reversed(session.state["observations"]) if o["subject"] == "world"), None)
    if latest is None:
        return limit
    for event in reversed(session.audit):
        if event["event"] == "resumed":
            return max(limit, latest["seq"])
        if event["event"] == "call_settled":
            if event["call_id"] == latest["after_call"]:
                break
            call = session.state["calls"].get(event["call_id"], {})
            if call.get("role") == "observe":
                return max(limit, latest["seq"])
    return limit


def _receipt_event(session, action):
    return next((e for e in reversed(session.audit) if e["event"] == "receipt"
                 and e["call_id"] == action["call_id"]), None)


def original_receipt(session, action, lookup):
    """Resolve the original envelope only from a matching settled host action."""
    status = action.get("status")
    if not _matches(action, role="action") or status not in _TERMINAL:
        return None
    scope = _receipt_scope(session.run_id, session.task_id, action)
    action_identity = {k: action[k] for k in ("call_id", "step_id", "skill")}
    current = session.state["calls"].get(action["call_id"])
    if (not _matches(current, role="action", status=status, scene_version=scope["scene_version"],
                     settled_seq=action.get("settled_seq"), **action_identity)
            or current.get("native_return") != action.get("native_return")
            or type(current["settled_seq"]) is not int or current["settled_seq"] <= current["seq"]):
        return None
    event = _receipt_event(session, action)
    if event and (not _matches(event, run_id=scope["run_id"], task_id=scope["task_id"])
                  or not _matches(event["result"], status=status, **action_identity)):
        return None
    native = current.get("native_return") is True
    if (not event or native or status != "ok") and current.get("attempted") is not True:
        return None
    live = _LIVE_RETURN.get()
    if not event and not native and not (live and live[0] is session and current["settled_seq"] > live[1]):
        return None
    try:
        envelope = lookup(scope["run_id"], scope["task_id"], scope["call_id"])
        if (not _matches(envelope, **scope) or not _matches(envelope.get("result"), status=status)
                or not isinstance(envelope["result"].get("data"), dict)
                or envelope["result"]["data"].get("sent") is False):
            return None
        if native:
            fingerprint = _receipt_digest(envelope, action)
            if event:
                accepted = event["result"]["data"]
            else:
                # _settle emits this fingerprint from the callback before it
                # calls observe; audit.receipt records it after the observers.
                accepted = next((row["result"]["data"] for row in reversed(session.trace.rows)
                                 if _matches(row, event="skill_output", status=status,
                                             run_id=scope["run_id"], task_id=scope["task_id"],
                                             **action_identity)), {})
            return envelope if fingerprint and _matches(accepted, **{_NATIVE_RECEIPT: fingerprint}) else None
        if event:
            if digest(envelope["result"]["data"]) == digest(event["result"]["data"]):
                return envelope
            return None
        if live[2] and live[2] == _receipt_digest(envelope, action):
            return envelope
    except (LookupError, FileNotFoundError, TypeError, ValueError, RecursionError):
        return None
    return None


def _observation_ref(row):
    if not row:
        return None
    data = row["data"]
    fields = ("observation_call_id", "after_call_id", "image_sha256", "evidence_ref", "map_version",
              "clock_id", "exposure_ns", "receipt_sha256", "relation_evidence_sha256", "relation_source")
    return dict(observation_id=row["observation_id"], scene_version=row["scene_version"],
                **{k: data[k] for k in fields if k in data})


def cycle_advice(session, step_id, *, invalidated_seq=None, receipt_for=None):
    """Read one step without replaying a provider, creating a plan or changing progress."""
    from .topagent_memory import review_action

    state = session.state
    step = next(s for s in state["steps"] if s["id"] == step_id)
    skill = step["skill"]
    invalidated_seq = observation_cutoff(session, invalidated_seq)
    gate = review_action(session, step_id, invalidated_seq=invalidated_seq)
    progress = dict(run_id=session.run_id, task_id=session.task_id, step_id=step_id,
                    skill=skill, call_id=step.get("call_id"), step_state=step["state"],
                    args=deepcopy(step["args"]), verified_calls=gate["verified_calls"],
                    execution_authorized=False)
    pending = session.view()["pending"]
    action = state["calls"].get(step.get("call_id"))
    if pending:
        unknown = pending["kind"] in ("external", "unknown_outcome")
        return dict(progress, decision="query_original_call" if unknown else "wait_for_host",
                    pending=deepcopy(pending), resend=False)
    if not action:
        return dict(progress, **{k: v for k, v in gate.items() if k not in progress})

    worlds = [o for o in state["observations"] if o["subject"] == "world"]
    before = next((o for o in reversed(worlds) if o["seq"] < action["seq"]), None)
    after = [o for o in worlds if o["target_call_id"] == action["call_id"]]
    post = after[-1] if after else None
    event = _receipt_event(session, action)
    settled = event["result"] if event else {}
    original = original_receipt(session, action, receipt_for) if receipt_for is not None else None
    result = original["result"] if original else settled
    control = result.get("data") or {}
    timings = ("clock_id", "operation_start_ns", "execution_ended_ns", "control_release_ns", "standstill_ns")
    check = next((e for e in reversed(session.audit) if e["event"] == "verification"
                  and e["target"] == action["call_id"]), {})
    progress.update(before=_observation_ref(before), after=_observation_ref(post),
                    delivered_status=result.get("status"), control_returned=control.get("control_returned"),
                    reported_control={k: control.get(k) for k in timings}, verification=check.get("verdict"),
                    reason=check.get("reason"), evidence=deepcopy(check.get("evidence", [])))
    events = control.get("control_events", {})
    progress["control_sources"] = {k: dict(source_ref=v.get("source_ref"), at_ns=v.get("at_ns"))
                                    for k, v in events.items() if isinstance(v, dict)} if isinstance(events, dict) else {}
    if step["state"] == "failed":
        return dict(progress, decision="replan_unsent" if step.get("not_sent") else "report_failure")
    if step["state"] == "verified" and action["call_id"] in progress["verified_calls"]:
        # A later inventory can support re-binding but never verify the previous action.
        fresh = (post and worlds[-1]["seq"] > max(post["seq"], invalidated_seq or 0)
                 and worlds[-1]["target_call_id"] is None
                 and worlds[-1]["scene_version"] == state["scene_version"])
        if skill == "shelve_bowl":
            region = "box_interior_and_mat_boundary"
        elif skill in ("move_slot", NATIVE_SLOT_SKILL):
            region = "brown_three_slots_and_both_cups"
            update = next((e for e in reversed(session.audit) if e["event"] == "skill_io"
                           and e["call_id"] == check.get("call_id") and e["stage"] == "confirmed_slots"), {})
            progress["confirmed_slots"] = deepcopy(update.get("slots"))
        else:
            region = "next_step_preconditions"
        return dict(progress, decision="review_new_inventory" if fresh else "observe_next",
                    region=region, next_observation=_observation_ref(worlds[-1]) if fresh else None)
    if result.get("status") not in _TERMINAL:
        return dict(progress, decision="query_original_call", resend=False)
    if (action.get("native_return") or receipt_for is not None) and original is None:
        return dict(progress, decision="check_control_records", missing="original_return_not_matched", resend=False)
    if result["status"] != "ok":
        progress.update(executor_reported_failure=True, resend=False)
    problem = handoff_problem(original or dict(result=result, run_id=session.run_id, task_id=session.task_id,
                                               call_id=action["call_id"]),
                              before_ns=before["data"].get("exposure_ns") if before else None)
    if problem:
        return dict(progress, decision="check_control_records", missing=problem)
    if progress["reason"] in ("original_return_not_matched", "matching_control_return_required",
                              "matching_cup_receipt_required", "matching_native_slot_return_required",
                              "inspect_final_cup_plan"):
        return dict(progress, decision="check_control_records", missing=progress["reason"], resend=False)
    if progress["reason"] in ("trial_lift_failed", "grip_observed_only", "grip_commanded_only",
                              "resolve_original_cup_attempt"):
        return dict(progress, decision="report_partial", confirmed_hold=progress["reason"] == "grip_observed_only")
    region = ("bowl_support_level_two_and_hand_clearance" if skill == "shelve_bowl"
              else "moved_cup_release_and_protected_slot")
    if post and post["seq"] > (invalidated_seq or 0):
        verify_call = state["calls"].get(check.get("call_id"))
        if not verify_call or post["seq"] > verify_call["seq"]:
            return dict(progress, decision="verify_effect", region=region)
    return dict(progress, decision="change_view_or_pause" if len(after) >= 2 else "observe_effect",
                region=region, after_call_id=action["call_id"],
                exposure_after_ns=max(control["standstill_ns"], events["receiver_accepted"]["at_ns"]))
