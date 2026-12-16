"""Optional local observation adapters for the offline 619 TaskRun host.

The host owns the pending call. An upstream collector receives a public
request, never the state, fixtures, checks or desired outcome. It supplies
measured inputs for that request. No calls to devices or providers here.
"""
from copy import deepcopy

from .action_evidence import _id
from .v6_cup_binding import bind_cups
from .v6_desk_return import bind_return
from .v6_exchange import PROTOCOL
from .v6_joint import provider_request


def _pending(port, task, view, image_key):
    state = port.run.state
    pending = state["pending"]
    if (port.run.task != task or not pending or pending["kind"] not in ("observe", "verify_effect")
            or state["terminal"] or not isinstance(view, dict) or view.get("session") != "synthetic"
            or view.get("usable") is not True or view.get("run_id") != port.run_id
            or not _id(view.get(image_key)) or view[image_key] in state["seen"]
            or type(view.get("frame_seq")) is not int or view["frame_seq"] <= state["frame_seq"]
            or any(k not in view or type(view[k]) is not type(pending[k]) or view[k] != pending[k]
                   for k in ("task_id", "call_id", "subgoal_id", "after_call", "scene_version"))):
        raise ValueError("missing, stale or foreign observation")
    return dict(protocol=PROTOCOL, run_id=port.run_id, request=provider_request(pending))


def _send(port, packet, view, image, *parts, initial_reference=None):
    req = packet["request"]
    facts = {}
    for part in parts:
        if not isinstance(part, dict) or facts.keys() & part.keys():
            raise ValueError("overlapping or invalid evidence")
        facts.update(deepcopy(part))
    reply = {k: req[k] for k in ("task_id", "call_id", "subgoal_id", "after_call", "scene_version")}
    reply.update(session=view["session"], frame_id=image, frame_seq=view["frame_seq"],
                 usable=True, facts=facts)
    port.accept(dict(protocol=PROTOCOL, run_id=packet["run_id"], reply=reply),
                initial_reference=initial_reference)
    state = port.run.state
    if state["frame_seq"] != view["frame_seq"] or state["frame_id"] != image:
        raise ValueError("host rejected the observation")
    return dict(call_id=req["call_id"], frame_id=image, supplied=sorted(facts),
                unknown=[k for k in req["fields"] if facts.get(k) is None])


def accept_cup_view(port, view, *, tables):
    """Bind an 04 view, retaining only accepted identity history in checkpoints."""
    packet = _pending(port, "04", view, "frame_id")
    config = port.run.state["guard_config"]
    req = packet["request"]
    if (req["kind"] == "verify_effect" and req["subgoal_id"] == "demo"
            and req["fields"] == ["bowl_ready"]):
        # Staging the bowl changes the scene. This frame certifies only
        # that effect. The next inventory has to bind both cups again.
        evidence = view.get("bowl")
        facts = {}
        if evidence is not None:
            if (not isinstance(evidence, dict) or evidence.get("call_id") != req["after_call"]
                    or evidence.get("frame_ref") != view["frame_id"] or not _id(evidence.get("source_ref"))):
                raise ValueError("unlinked bowl evidence")
            if evidence.get("verified") is True and evidence.get("independent_of_executor") is True:
                facts["bowl_ready"] = evidence.get("ready")
        receipt = _send(port, packet, view, view["frame_id"], facts)
        return dict(receipt, missing=receipt["unknown"])
    result = bind_cups(packet, view, tables=tables, previous=config.get("cup_binding"))
    if result["status"] == "conflict":
        raise ValueError("cup binding conflict: " + ", ".join(result["conflicts"]))
    if config.get("module_profile", {}).get("require_process") and result["status"] != "ready":
        from .v6_cup_process import requires
        if requires(req):
            raise ValueError("incomplete cup process binding: " + ", ".join(result["missing"]))
    other = view.get("independent", {})
    if not isinstance(other, dict) or other.keys() - {
            "carry_allowed", "other_unchanged", "returned_same_cup", "audience_ready", "bowl_ready",
            "tilted", "returned", "correct_cup"}:
        raise ValueError("unexpected external cup evidence")
    receipt = _send(port, packet, view, view["frame_id"], result["facts"], other)
    if result["binding"] is not None:
        config["cup_binding"] = deepcopy(result["binding"])
    return dict(receipt, missing=result["missing"])


def accept_desk_view(port, view, *, calibration, records, desk_id):
    """Join the three post-box records and this image's geometry before host consumption.

    A conflict in provenance leaves the call outstanding. A verified negative
    observation reaches the host as False. Missing fields are never imputed.
    """
    from .v6_desk_geometry import measure_desk

    packet = _pending(port, "05", view, "frame_ref")
    req = packet["request"]
    if (req["kind"] != "observe" or req["subgoal_id"] != "stage" or not _id(desk_id)
            or view.get("desk_id") != desk_id or not isinstance(calibration, dict)
            or calibration.get("desk_id") != desk_id):
        raise ValueError("wrong desk or phase")
    independent = view.get("independent", {})
    if not isinstance(independent, dict) or independent.keys() - {"center", "cable_in_zone", "white_unchanged"}:
        raise ValueError("unexpected external desk evidence")
    returns = bind_return(packet, view, records, desk_id=desk_id)
    if returns["conflicts"]:
        raise ValueError("invalid return records: " + ", ".join(returns["conflicts"]))
    policy = port.run.state["guard_config"]["placement_policy"]
    evidence = [returns["facts"], independent]
    negative = (any(v is False for v in returns["facts"].values())
                or independent.get("cable_in_zone") is True or independent.get("white_unchanged") is False
                or independent.get("center") in ("cable", "occupied"))
    missing = list(returns["missing"])
    if not negative:
        geometry = measure_desk(packet, view, calibration, policy)
        if geometry["conflicts"]:
            raise ValueError("invalid desk geometry: " + ", ".join(geometry["conflicts"]))
        missing.extend(geometry["missing"])
        evidence.append(geometry["facts"])
    return dict(_send(port, packet, view, view["frame_ref"], *evidence), missing=missing)


def collect_desk(port, collect, save, *, calibration, desk_id):
    """Drive a single local observation, never a skill. Only a new request may call collect.

    Persist the pending checkpoint before calling the collector. On timeout
    the caller must query the original ID and use accept_desk_view for late
    evidence. No automatic retry, preview receipt, or implicit dispatch.
    """
    if port.run.task != "05" or not callable(save) or not callable(collect):
        raise ValueError("expected task 05 and local callbacks")
    packet = port.next()
    req = packet["request"]
    saved = port.checkpoint()
    save(deepcopy(saved))
    if req["kind"] != "observe" or req.get("subgoal_id") != "stage":
        return dict(packet=packet, consumed=False)
    incoming = collect(deepcopy(packet))
    if port.checkpoint()["sha256"] != saved["sha256"]:
        raise ValueError("pending exchange changed during collection")
    if incoming is None:
        return dict(packet=port.next(), consumed=False)
    if not isinstance(incoming, dict) or set(incoming) != {"view", "records"}:
        raise ValueError("expected a desk view and return records")
    receipt = accept_desk_view(port, **incoming, calibration=calibration, desk_id=desk_id)
    save(port.checkpoint())
    return dict(packet=packet, consumed=True, receipt=receipt)
