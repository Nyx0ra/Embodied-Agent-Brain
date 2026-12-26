"""Connect the reviewed 619 slot intent to TopAgent's native DexHand skill."""
from hashlib import sha256
from math import dist, isclose

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _number, _vector
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


NATIVE_SLOT_SKILL = "dexhand_grasp"
SLOT_MEASUREMENT = ("axis_in_plan", "axis_frame_id", "slot_axis_m", "measurement_ref")


def estimated_slot_geometry(*records):
    return any(row.get(k, False) is not False for row in records
               for k in ("estimated", "estimated_object", "estimated_depth"))


def source_cup_conflict(*records):
    """Only the selected cup's explicit facts can contradict its empty-cup review."""
    return any(row.get("held_by") is not None or row.get("in_use", False) is not False
               or any(row.get(k, True) is not True for k in ("empty", "interior_visible", "stable"))
               for row in records)


def terminal_cup_conflict(*records):
    return any(row.get(k) is False for row in records
               for k in ("destination_matched", "stable", "upright", "released", "hand_clear"))


def measured_slot_offset(facts, src, dst):
    """Signed landing displacement along the measured B[:, 1] axis in metres.

    The three centre projections are ordered by the reviewed table viewpoint.
    Either axis orientation is legal. No distance limit belongs to the table.
    """
    slots, axis = facts.get("slot_axis_m"), facts.get("axis_in_plan")
    _require(all(type(i) is int and 0 <= i < 3 for i in (src, dst)) and src != dst,
             "distinct_slot_indices_required")
    _require(not estimated_slot_geometry(facts), "measured_slot_geometry_required")
    _require(facts.get("axis_verified") is True and _id(facts.get("measurement_ref"))
             and _id(facts.get("axis_frame_id")) and facts.get("unit", "m") == "m"
             and _vector(axis, 3) and isclose(dist(axis, [0, 0, 0]), 1, abs_tol=1e-6)
             and _vector(slots, 3) and (slots[0] < slots[1] < slots[2] or slots[0] > slots[1] > slots[2]),
             "measured_three_slot_axis_required")
    shift = slots[dst] - slots[src]
    _require(_number(shift) and _number(facts.get("offset_m")) and shift * facts["offset_m"] > 0
             and isclose(facts["offset_m"], shift, abs_tol=1e-6, rel_tol=0), "signed_slot_offset_conflict")
    return facts["offset_m"]


def project_slot_args(bindings, offset_m):
    """Project trusted slot geometry onto the existing native parameter schema."""
    _require(_id(bindings.get("cup_id")), "bound_cup_required")
    _require(_number(offset_m) and .06 <= abs(offset_m) <= .16, "measured_offset_required")
    return dict(object_id=bindings["cup_id"], place="left" if offset_m > 0 else "right")


def project_slot_sequence(report):
    """Keep the original table intact if the remaining native side moves do not fit."""
    from .table_transfer import _SLOTS, _SWAP

    args = report["bindings"]
    src, dst = args["src"], args["dst"]
    signed = measured_slot_offset(report, src, dst)
    remaining = [(_SLOTS.index(a), _SLOTS.index(b)) for a, b, _ in _SWAP]
    _require((src, dst) in remaining, "unexpected_slot_path")
    slots = report["slot_axis_m"]
    for a, b in remaining[remaining.index((src, dst)):]:
        _require(.06 <= round(abs(slots[b] - slots[a]), 9) <= .16,
                 "remaining_moves_outside_side_range")
    return project_slot_args(args, signed)


def _slot_proposal(proposal, args, **scope):
    try:
        offset = measured_slot_offset(proposal, proposal["src"], proposal["dst"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return (isinstance(args, dict)
            and set(args) == {"object_id", "place"} and _id(args["object_id"])
            and args["place"] in ("left", "right")
            and _matches(proposal, skill=NATIVE_SLOT_SKILL, intent="move_slot", decision="review_plan",
                     execution_authorized=False, object_id=args.get("object_id"), place=args.get("place"),
                     args_sha256=digest(args), **scope)
            and all(type(proposal.get(k)) is int and 0 <= proposal[k] <= 2 for k in ("src", "dst"))
            and proposal["src"] != proposal["dst"]
            and _number(proposal.get("distance_cm")) and 6 <= proposal["distance_cm"] <= 16
            and abs(proposal["distance_cm"] / 100 - abs(offset)) <= 1e-6
            and args["place"] == ("left" if offset > 0 else "right")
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
