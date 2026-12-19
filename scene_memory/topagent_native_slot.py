"""Connect the reviewed 619 slot intent to TopAgent's native DexHand skill."""
from hashlib import sha256

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _number
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


NATIVE_SLOT_SKILL = "dexhand_grasp"


def project_slot_args(bindings, offset_m):
    """Project trusted slot geometry onto the existing native parameter schema."""
    _require(_id(bindings.get("cup_id")), "bound_cup_required")
    _require(_number(offset_m) and .06 <= abs(offset_m) <= .16, "measured_offset_required")
    return dict(object_id=bindings["cup_id"], place="left" if offset_m > 0 else "right")


def _slot_proposal(proposal, args, **scope):
    return (isinstance(args, dict)
            and set(args) == {"object_id", "place"} and _id(args["object_id"])
            and args["place"] in ("left", "right")
            and _matches(proposal, skill=NATIVE_SLOT_SKILL, intent="move_slot", decision="review_plan",
                     execution_authorized=False, object_id=args.get("object_id"), place=args.get("place"),
                     args_sha256=digest(args), **scope)
            and all(type(proposal.get(k)) is int and 0 <= proposal[k] <= 2 for k in ("src", "dst"))
            and proposal["src"] != proposal["dst"]
            and _number(proposal.get("distance_cm")) and 6 <= proposal["distance_cm"] <= 16
            and _id(proposal.get("instance_id")) and _id(proposal.get("review_ref")))


def native_slot_placement(session_for):
    """Build the read-only placement_for callback used by external.build_registry.

    Call the upstream registry in preview mode locally. This callback supplies
    reviewed geometry and has no authority to transfer control or send a command.
    """
    def placement_for(request):
        session = session_for()
        call = session.state["calls"].get(request["call_id"], {})
        scope = dict(run_id=session.run_id, task_id=session.task_id, step_id=call.get("step_id"))
        _require(_matches(request, skill=NATIVE_SLOT_SKILL, **scope)
                 and _matches(call, skill=NATIVE_SLOT_SKILL, role="action", native_return=True,
                              status="running", scene_version=request["scene_version"],
                              args=request["args"])
                 and _id(call.get("approved_by")), "approved_native_slot_call_required")
        event = next((row for row in reversed(session.audit)
                      if _matches(row, event="skill_io", stage="review_used", skill=NATIVE_SLOT_SKILL,
                                  call_id=request["call_id"], action_step=request["step_id"])), {})
        proposal = event.get("proposal", {})
        _require(_slot_proposal(proposal, request["args"], **scope,
                               scene_version=request["scene_version"],
                               observation_id=request["observation_id"]), "matching_slot_review_required")
        return dict(**{key: request[key] for key in ("run_id", "task_id", "call_id", "scene_version",
                                                      "observation_id")},
                    **{key: proposal[key] for key in ("object_id", "place", "distance_cm")},
                    evidence_ref=proposal["review_ref"], verified=True, synthetic=False)

    return placement_for


def validate_native_slot_return(call, receipt, proposal, raw, raw_plan):
    """Correlate the existing native handoff with the original receipt and files.

    The caller must get the original envelope from the host's accepted delivery
    and independently verify the physical effect. This check never settles a call.
    """
    from agent_v1.dexhand import read_result

    try:
        result = receipt["result"]
        data = result["data"]
        args = call["args"]
        preview = call["handoff"]["preview"]
        scope = dict(run_id=receipt["run_id"], task_id=receipt["task_id"],
                     call_id=call["call_id"], scene_version=call["scene_version"])
        expected = dict(control_returned=True, proposal_sha256=digest(proposal),
                        result_sha256=sha256(raw).hexdigest(), plan_sha256=sha256(raw_plan).hexdigest())
        recorded_result = strict_json(raw)
        if (not _matches(call, skill=NATIVE_SLOT_SKILL, role="action", status="ok", native_return=True)
                or not _slot_proposal(proposal, args, step_id=call["step_id"],
                                      run_id=scope["run_id"], task_id=scope["task_id"],
                                      scene_version=scope["scene_version"])
                or not _matches(receipt, **scope) or not _matches(result, status="ok")
                or not _matches(preview, **scope, **args, color=proposal["color"], noun="cup",
                                target_text=f"{proposal['color']} cup", preview_only=False)
                or preview.get("distance_cm") != proposal["distance_cm"]
                or not _matches(data, **expected)
                or data.get("sent", True) is not True
                or not all(_external(row) for row in (receipt, result, data, preview, strict_json(raw_plan),
                                                       data["request"], data["result"], recorded_result))
                or digest(recorded_result) != digest(data["result"])):
            return False
        cooked = read_result(preview, data["result"], data["request"])
        return _matches(cooked, status="side_release_commanded", request_correlated=True)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False
