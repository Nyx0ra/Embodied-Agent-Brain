"""Read-only cup checks for a TopAgent host using the DexHand tabletop conventions.

Only trusted observers may supply the task and instance reviews. No perception,
motion, controller switch or executable command is implemented here.
"""
from hashlib import sha256
from math import dist, isclose

from core.structured_output import strict_json
from .action_evidence import _id
from .cup_memory_trial import choose, remember
from .desk_placement import _number, _vector
from .station_frame import same_camera_service
from .topagent_effect import _coral, _external, _latest_frame
from .topagent_fixed_slot import FIXED_SLOTS, measured_centers
from .topagent_memory import _cups as slot_view, _station_view, _visible, review_action
from .topagent_native_slot import (NATIVE_SLOT_SKILL, estimated_slot_geometry,
                                   project_slot_args, source_cup_conflict, terminal_cup_conflict)
from .v6_chains import _cups, _swap_step
from .v6_log import _matches, _require, digest


_COLORS = {"blue", "white"}


def _review(decision, **data):
    return dict(decision=decision, execution_authorized=False, sent=False,
                physical_result_verified=False, **data)


def borrowed_roles(departure, returned=None):
    """Use the departure memory even if a historical request hard-coded blue."""
    memory = remember(departure)
    if not memory:
        return _review("needs_departure")
    if returned is None:
        return _review("locate_borrowed_cup", **memory)
    choice = choose(memory, returned)
    return _review("check_returned_instance", **choice) if choice else _review("recheck_cups")


def borrowed_overrides(departure):
    """A departure changes both goals together. Never default to the archived target."""
    memory = remember(departure)
    if not memory:
        return None
    return {"04.retrieve": dict(target=memory["target"]),
            "04.demo": dict(target=memory["target"], parameters=dict(protected=memory["protected"]))}


def dexhand_scope(goal):
    """Classify just the portion of a historical request covered by DexHand."""
    skill = goal["skill"]
    if skill == "move_slot":
        src, dst = (goal["parameters"][k] for k in ("src", "dst"))
        if not all(type(i) is int and 0 <= i <= 2 for i in (src, dst)) or src == dst:
            return _review("unsupported_slot_change")
        return _review("check_lateral_placement", requires_bypass=abs(src - dst) == 2,
                       distance_range_m=[.06, .16])
    if skill == "retrieve_cup":
        return _review("grasp_and_hold_only", missing=["carry_to_home", "controlled_release"])
    if skill == "store_old_cup":
        return _review("check_storage_geometry", missing=["same_surface", "storage_slot"])
    if skill == "tilt_empty":
        return _review("tilt_skill_required")
    return _review("unsupported_skill")


def _linked(obs, evidence, run, task):
    data = obs["data"]
    return (_external(evidence) and _coral(data) and _id(data.get("map_version"))
            and _id(obs.get("observation_id")) and _id(obs.get("after_call"))
            and _matches(data, run_id=run, task_id=task, observation_call_id=obs["after_call"],
                         scene_version=obs["scene_version"], synthetic=False)
            and _matches(evidence, run_id=run, task_id=task, observation_id=obs["observation_id"],
                         image_sha256=data["image_sha256"], evidence_ref=data["evidence_ref"],
                         independent_of_executor=True, verified=True))


def _placement(evidence):
    # In DexHand.geometry.landings the signed offset is along B[:, 1].
    # Screen left/right and slot indices do not determine the sign.
    # Here move_slot denotes one DexHand side placement, including the
    # legacy spelling. The generic table story has no 6–16 cm limit.
    if (evidence.get("same_surface") is not True or evidence.get("axis_verified") is not True
            or evidence.get("destination_free") is not True or evidence.get("path_clear") is not True):
        return _review("check_landing_and_path")
    offset = evidence.get("offset_m")
    if not _number(offset) or not .06 <= abs(offset) <= .16:
        return _review("unsupported_or_unknown_distance")
    return _review("review_plan", place="left" if offset > 0 else "right",
                   distance_cm=round(100 * abs(offset), 9))


def review_cup_step(session, step_id, goal, evidence, *, invalidated_seq=None,
                    departure=None, slot_reviews=()):
    """Read the latest accepted binding and a frame-linked, independently reviewed goal.

    evidence.instance_id must refer to the physical cup, never the detector ID.
    The returned proposal cannot be used to send an action or resume a task.
    """
    gate = review_action(session, step_id, invalidated_seq=invalidated_seq)
    if gate["decision"] != "bindings_current":
        return gate
    state = session.state
    step = next(s for s in state["steps"] if s["id"] == step_id)
    skill, args = step["skill"], step["args"]
    native_slot = skill == NATIVE_SLOT_SKILL
    intent = "move_slot" if native_slot else skill
    _require(goal.get("execution_authorized") is False and intent == goal["skill"], "Wrong step")
    scope = dexhand_scope(goal)
    if goal.get("status") in ("incompatible", "catalog_mismatch"):
        return _review("recheck_skill")
    if scope["decision"] not in ("check_lateral_placement", "grasp_and_hold_only", "check_storage_geometry"):
        return scope
    obs = state["observations"][-1]
    data = obs["data"]
    role = "object_id" if native_slot else "cup_id"
    oid = args.get(role)
    if (obs["subject"] != "world" or role not in gate["binding_calls"]
            or not _linked(obs, evidence, state["run_id"], state["task_id"])
            or not _matches(evidence, object_id=oid, step_id=step_id)
            or not _id(evidence.get("instance_id")) or not _visible(data, oid)
            or data.get("after_call_id") != obs.get("target_call_id")):
        return _review("needs_instance_review")
    item = data["objects"][oid]
    table = item.get("on")
    if (not _matches(item, noun="cup", placement_status="direct") or not _visible(data, table)
            or data["objects"][table].get("noun") != "table"
            or args.get("table_id", table) != table
            or data.get("robot_station", evidence.get("station")) != evidence.get("station")
            or not _matches(evidence, table_id=table, empty=True, stable=True, hands_free=True)
            or data.get("held") is not None or not _id(evidence.get("station"))):
        return _review("check_source_and_empty_cup")
    color = item.get("color")
    if color not in _COLORS or any(o.get("station", evidence["station"]) != evidence["station"]
                                  for o in (item, data["objects"][table])):
        return _review("rebind_cup")
    if skill == "retrieve_cup":
        start = next((o for o in state["observations"] if o["observation_id"] == departure), None)
        if (not start or start["seq"] >= obs["seq"] or not _coral(start["data"])
                or not same_camera_service(start["data"], data)
                or not _matches(start["data"], run_id=state["run_id"], task_id=state["task_id"],
                                map_version=data["map_version"], synthetic=False)
                or start["data"]["image_sha256"] == data["image_sha256"]):
            return _review("needs_departure")
        view = _station_view(start, slot_reviews)
        roles = borrowed_roles(slot_view(view))
        if (roles.get("target") != color or goal["target"] != color
                or goal["parameters"]["source"] != evidence["station"]
                or view["station_id"] == evidence["station"]):
            return _review("rebind_borrowed_cup", memory=roles)
        proposal = _review("review_plan", place="hold")
    else:
        if goal["target"] != evidence["station"] + "." + color:
            return _review("rebind_cup")
        if intent == "move_slot":
            src, dst = (goal["parameters"][k] for k in ("src", "dst"))
            surface = data["objects"][table]
            if any(row.get("in_use", False) is not False for row in (surface, evidence)):
                return _review("wait_for_table")
            if source_cup_conflict(item, evidence):
                return _review("check_source_and_empty_cup")
            if estimated_slot_geometry(item, surface, evidence):
                return _review("measured_slot_geometry_required")
            reference = _cups(evidence.get("reference_slots"), slots=True)
            demo = _cups(evidence.get("demo_slots"), slots=True)
            if (not reference or reference[1] is not None or not demo or demo[src] != color
                    or _swap_step(reference, demo) != (src, dst)
                    or (not native_slot and not _matches(args, src=src, dst=dst))
                    or not _matches(evidence, src=src, dst=dst, other_table_unchanged=True)
                    or scope["requires_bypass"] and evidence.get("bypass_clear") is not True):
                return _review("recheck_layout_and_bypass")
        else:
            if evidence.get("in_use") is True:
                return _review("wait_for_table")
            if (not _matches(evidence, in_use=False, other_table_unchanged=True)
                    or not _id(args.get("destination")) or args["destination"] != evidence.get("destination")):
                return _review("recheck_wait_and_storage")
        if intent == "move_slot" and any(k in evidence for k in FIXED_SLOTS):
            if native_slot:
                return _review("fixed_slot_requires_explicit_move")
            if not _matches(evidence, same_surface=True, path_clear=True, destination_free=True):
                return _review("check_landing_and_path")
            centers = measured_centers(evidence, src, dst)
            # Dec 28 picks a support point, not a legacy B[:,1] displacement.
            proposal = _review("review_plan", place="fixed_slot", target_torso_m=list(centers[dst]),
                               slot_centers_torso_m=[list(c) for c in centers],
                               slot_tolerance_m=evidence["slot_tolerance_m"])
        else:
            proposal = _placement(evidence)
        if native_slot and proposal["decision"] == "review_plan":
            if args != project_slot_args({"cup_id": oid}, evidence["offset_m"]):
                return _review("native_slot_arguments_disagree")
            proposal.update(intent=intent, src=src, dst=dst, scene_version=obs["scene_version"],
                            review_ref=evidence.get("review_ref"))
    if proposal["decision"] == "review_plan":
        proposal.update(run_id=state["run_id"], task_id=state["task_id"], step_id=step_id,
                        skill=skill, args_sha256=digest(args), observation_id=obs["observation_id"],
                        object_id=oid, instance_id=evidence["instance_id"], color=color,
                        station=evidence["station"], evidence_sha256=digest(evidence))
    return proposal


def dexhand_result(raw):
    """Read native result.json from DexHand 0c93823. Only the final attempt counts."""
    result = strict_json(raw)
    _require(isinstance(result, dict), "Invalid DexHand result")
    status = result.get("status")
    if status == "preview_only" and "attempts" not in result:
        return _review("preview_only")
    attempts = result.get("attempts")
    if (not _external(result) or not isinstance(attempts, list) or not attempts
            or not _matches(attempts[-1], status=status)
            or any(not _external(a) or not isinstance(a.get("check"), dict)
                   or not _external(a["check"]) for a in attempts)
            or any(a.get("status") != "retry_ready" or a["check"].get("accepted") is not False
                   for a in attempts[:-1])):
        return _review("resolve_original_call")
    accepted = attempts[-1]["check"].get("accepted")
    if accepted is False and status == "returned_release_commanded":
        return _review("inspect_failed_lift")
    if accepted is True and status == "waiting_grip_commanded":
        return _review("inspect_grip", attempts=len(attempts))
    if accepted is True and status == "side_release_commanded":
        final = attempts[-1]
        if (estimated_slot_geometry(result, final, final["check"])
                or "attempt" in final and not _matches(final, attempt=len(attempts))):
            return _review("resolve_original_call")
        return _review("inspect_placement", attempts=len(attempts))
    return _review("resolve_original_call")


def matching_plan(proposal, raw_plan, *, attempt=None, reported=()):
    """Compare final attempt plan.json to a measured offset in the planner's own basis."""
    try:
        plan = strict_json(raw_plan)
        place = proposal["place"]
        shift = plan["shift"]
        if (not _matches(proposal, decision="review_plan") or not _matches(plan, finish=place)
                or attempt is not None and "attempt" in plan and not _matches(plan, attempt=attempt)
                or not _vector(shift, 3)):
            return False
        if place == "hold":
            return shift == [0, 0, 0]
        cm = proposal["distance_cm"]
        basis = plan["object"]["B"]
        if (place not in ("left", "right") or not _number(cm) or not 6 <= cm <= 16
                or not isinstance(basis, list) or len(basis) != 3 or not all(_vector(v, 3) for v in basis)):
            return False
        axis = [v[1] for v in basis]
        signed = cm / 100 if place == "left" else -cm / 100
        return (not estimated_slot_geometry(plan, plan["object"], *reported)
                and all("final_plan_offset_m" not in row or
                        _number(row["final_plan_offset_m"]) and abs(row["final_plan_offset_m"] - signed) <= 1e-6
                        for row in (plan, *reported))
                and isclose(dist(axis, [0, 0, 0]), 1, abs_tol=1e-6)
                and dist(shift, [signed*x for x in axis]) < 1e-6)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False


def _linked_cup_receipt(ctx, proposal, receipt, raw, raw_plan):
    action = ctx.target
    key = dict(run_id=ctx.run_id, task_id=ctx.task_id)
    call = action["call_id"]
    role = "object_id" if action["skill"] == NATIVE_SLOT_SKILL else "cup_id"
    return (ctx.skill == "verify_effect" and _id(call) and _id(ctx.step_id)
            and _matches(proposal, **key, decision="review_plan", step_id=ctx.step_id,
                         skill=action["skill"], args_sha256=digest(action["args"]),
                         object_id=action["args"][role])
            and _matches(action, step_id=ctx.step_id, status="ok", role="action")
            and _matches(receipt, **key, call_id=call, scene_version=action["scene_version"])
            and _matches(receipt["result"], status="ok")
            and _matches(receipt["result"]["data"], control_returned=True,
                         proposal_sha256=digest(proposal), result_sha256=sha256(raw).hexdigest())
            and _matches(action["return_fields"], control_returned=True)
            and _matches(receipt["result"]["data"], **action["return_fields"])
            and _matches(receipt["result"]["data"], plan_sha256=sha256(raw_plan).hexdigest())
            and all(_external(x) for x in (action, receipt, receipt["result"], action["return_fields"]))
            and action["seq"] < action["settled_seq"])


def review_cup_outcome(ctx, proposal, receipt, raw, review, *, raw_plan):
    """Check one movement only. Never complete a swap, cross-table return or tilt."""
    unknown = _review("resolve_original_call")
    try:
        if not _linked_cup_receipt(ctx, proposal, receipt, raw, raw_plan):
            return unknown
        action = ctx.target
        call = action["call_id"]
        signal = dexhand_result(raw)
        hold = proposal["place"] == "hold"
        if signal["decision"] != ("inspect_grip" if hold else "inspect_placement"):
            return signal if signal["decision"] == "inspect_failed_lift" else unknown
        if not matching_plan(proposal, raw_plan, attempt=signal["attempts"],
                             reported=(receipt["result"]["data"], review or {})):
            return _review("inspect_final_plan")
        obs = _latest_frame(ctx)
        before = next(o for o in reversed(ctx.observations)
                      if o["subject"] == "world" and o["seq"] < action["seq"])
        if (not obs or before["observation_id"] != proposal["observation_id"]
                or not _coral(before["data"]) or not _linked(obs, review, ctx.run_id, ctx.task_id)
                or not _matches(review, attempt=signal["attempts"], plan_sha256=sha256(raw_plan).hexdigest())
                or not _matches(review, after_call_id=call, instance_id=proposal["instance_id"],
                                proposal_sha256=digest(proposal), protected_unchanged=True,
                                moved_object_ids=[proposal["instance_id"]])):
            return _review("needs_independent_review")
        if hold:
            return _review("grip_supported_only" if review.get("grip_visible") is True else "inspect_grip")
        if action["skill"] in ("move_slot", NATIVE_SLOT_SKILL):
            source = before["data"]["objects"][proposal["object_id"]]
            placed = obs["data"]["objects"].get(review.get("object_id"), {})
            if (source_cup_conflict(source) or terminal_cup_conflict(review, placed)
                    or estimated_slot_geometry(source, placed)):
                return _review("needs_independent_review")
        if not _matches(review, destination_matched=True, released=True, stable=True, hand_clear=True):
            return _review("inspect_placement")
        return _review("placement_supported", instance_id=proposal["instance_id"], call_id=call)
    except (ValueError, TypeError, KeyError, StopIteration, AttributeError, IndexError, OverflowError):
        return unknown
