"""One owner-side input transaction for a synthetic V6 exchange.

The owner serializes calls per run. Incoming data never selects an adapter
or changes trusted configuration. No action, query or retry is issued here.
"""
from copy import deepcopy

from .v6_exchange import V6Exchange
from .v6_log import digest
from .v6_water_clarification import clarify


def _reply(port, message, reference):
    state = port.run.state
    pending = state["pending"]
    body = message.get("reply") if isinstance(message, dict) else None
    if not isinstance(body, dict):
        raise ValueError("missing reply envelope")
    if pending and pending["kind"] == "skill_preview":
        from .v6_feedback import feedback_started
        if feedback_started(port):
            raise ValueError("continue the pending structured feedback")
        # An unresolved receipt leaves the same call pending across a restart.
        for event in reversed(state["log"]):
            if event["event"] == "request":
                break
            if event["event"] == "controller_reply" and digest(event["reply"]) == digest(body):
                raise ValueError("duplicate receipt for pending call")
    elif pending:
        seq = body.get("frame_seq")
        if body.get("frame_id") in state["seen"] or type(seq) is not int or seq <= state["frame_seq"]:
            raise ValueError("stale observation")
    port.accept(message, initial_reference=reference)
    return dict(kind=pending["kind"] if pending else body["kind"], call_id=body.get("call_id"),
                unresolved=state["pending"] is not None)


def _view(port, view, config):
    task = port.run.task
    if task == "01" and config is None:
        from .v6_guest_input import accept_guest_view
        return accept_guest_view(port, view)
    if task in ("02", "04") and isinstance(config, dict):
        from .v6_host_provider import accept_cup_view
        from .v6_table_input import accept_table_view
        adapter = accept_table_view if task == "02" else accept_cup_view
        return adapter(port, view, tables=config)
    if task == "03" and config is None:
        from .v6_cleanup_input import accept_cleanup_view
        return accept_cleanup_view(port, view)
    if task == "05":
        from .v6_stage_input import accept_stage_view
        return accept_stage_view(port, view, config=config)
    raise ValueError("unexpected or missing observation configuration")


def ingest(port, *, reply=None, view=None, clarification=None, feedback=None, config=None,
           regions=None, initial_reference=None, navigation=None, save=None):
    """Consume exactly one input. Reject invalid data without advancing the owner.

    Optional save(checkpoint) must persist synchronously or raise. The caller
    owns the trusted checkpoint head and must not re-enter on the same run.
    """
    if not isinstance(port, V6Exchange) or (save is not None and not callable(save)):
        raise ValueError("invalid exchange or checkpoint writer")
    if (sum(x is not None for x in (reply, view, clarification, feedback)) != 1
            or (navigation is not None and feedback is None)
            or (config is not None and view is None)
            or (regions is None) != (clarification is None)
            or (initial_reference is not None and reply is None)):
        raise ValueError("expected one input and its matching owner configuration")
    candidate = deepcopy(port)
    try:
        if feedback is not None:
            from .v6_feedback import accept_feedback
            result = accept_feedback(candidate, feedback, navigation=navigation)
        elif view is not None:
            result = _view(candidate, view, config)
        elif clarification is not None:
            result = clarify(candidate, clarification, regions)
            if result["status"] != "accepted":
                raise ValueError(result["status"] + ": " + result["reason"])
        else:
            result = _reply(candidate, reply, initial_reference)
        checkpoint = candidate.checkpoint()
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("malformed exchange input") from exc
    if save is not None:
        save(checkpoint)
    port.run.state = candidate.run.state
    return result


def accept_view(session, view, config=None):
    """Compatibility entry point for existing file-based consumers."""
    return ingest(session, view=view, config=config)


def collect_once(port, collect, save, *, config=None):
    """Persist before exposing a new observation. Never re-collect an open call.

    The owner supplies configuration outside the collector. The callback
    receives the public packet only, and returns one view or None on timeout.
    A late view can still be submitted with ingest against the saved call.
    """
    if not callable(collect) or not callable(save):
        raise ValueError("expected a local collector and checkpoint writer")
    candidate = deepcopy(port)
    packet = candidate.next()
    pending = candidate.checkpoint()
    save(deepcopy(pending))
    port.run.state = candidate.run.state
    if packet["request"]["kind"] not in ("observe", "verify_effect"):
        return dict(packet=packet, consumed=False)
    view = collect(deepcopy(packet))
    if port.checkpoint()["sha256"] != pending["sha256"]:
        raise ValueError("pending exchange changed during observation")
    if view is None:
        return dict(packet=port.next(), consumed=False)
    receipt = ingest(port, view=view, config=config, save=save)
    return dict(packet=packet, consumed=True, receipt=receipt)
