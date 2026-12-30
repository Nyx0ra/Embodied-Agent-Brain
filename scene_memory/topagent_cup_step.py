"""Independent verification of one 619 table-slot move in TopAgent."""
from copy import deepcopy
from hashlib import sha256
from math import dist, isclose

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _vector
from .station_frame import exposure_bounds
from .topagent_cups import (_linked, _linked_cup_receipt, _review, dexhand_result,
                            matching_plan, review_cup_outcome, review_cup_step)
from .topagent_cycle import control_problem
from .topagent_effect import _external, _latest_frame
from .topagent_fixed_slot import matching_fixed_slot
from .topagent_memory import _visible, reviewed_identity
from .topagent_native_slot import (NATIVE_SLOT_SKILL, SLOT_MEASUREMENT, estimated_slot_geometry,
                                    measured_slot_offset, source_cup_conflict, terminal_cup_conflict,
                                    validate_native_slot_return)
from .topagent_table_story import slot_conflict
from .v6_chains import _cups
from .v6_log import _matches, _names, digest


def _reviewed_exposure(data, review):
    """Use a common clock only when the review cites a verified exposure."""
    clock = review.get("clock_id")
    exposure = review.get("exposure_ns")
    return (_id(clock) and type(exposure) is int and exposure >= 0
            and ("exposure_error_ns" not in review or exposure_bounds(data) == exposure_bounds(review))
            and all(k not in review or _matches(data, **{k: review[k]}) for k in (
                "observation_call_id", "after_call_id", "scene_version", "map_version", "camera_session",
                "source_id", "frame_id", "web_frame_id", "device_timestamp_ms", "timestamp_source"))
            and _matches(data, clock_id=clock, exposure_ns=exposure, timestamp_source="exposure"))


def _slot_instances(data, review):
    """Validate three visible slots against two directly supported frame objects."""
    slots = _cups(review.get("demo_slots"), slots=True)
    rows = review.get("slot_objects")
    table = review.get("table_id")
    station = review.get("station")
    objects = data["objects"]
    instance = review.get("table_instance_id")
    if (not _id(instance) or instance in objects or instance == station
            or not slots or "blocked" in slots or not isinstance(rows, list) or len(rows) != 3
            or review.get("cup_area_visibility") != "full" or not _id(station)
            or data.get("cup_area_visibility", "full") != "full"
            or data.get("robot_station", station) != station or not _visible(data, table)
            or data.get("held", "unknown") is not None
            or not _matches(objects[table], noun="table") or not _external(objects[table])
            or objects[table].get("visible", True) is not True
            or slot_conflict(data, review, station, dict(zip(("left", "center", "right"), rows)))):
        return None
    object_ids, instances = set(), []
    for color, row in zip(slots, rows):
        if color is None and row is None:
            instances.append(None)
            continue
        if color is None or not reviewed_identity(data, row):
            return None
        oid, instance = row.get("object_id"), row.get("instance_id")
        if (not _id(instance) or instance in instances or instance in (station, review["table_instance_id"])
                or not _visible(data, oid) or oid in object_ids or row.get("clipped") or row.get("occluded")
                or not _matches(objects[oid], noun="cup", color=color, placement_status="direct", on=table)
                or not _external(objects[oid]) or objects[oid].get("visible", True) is not True
                or objects[oid].get("clipped") or objects[oid].get("station", station) != station):
            return None
        object_ids.add(oid)
        instances.append(instance)
    table_cups = {oid for oid, item in objects.items()
                  if _matches(item, noun="cup", on=table)}
    return instances if table_cups == object_ids else None


def _review_source(review):
    return (isinstance(review, dict) and review.get("source_kind") in ("rgbd", "visual_review")
            and _id(review.get("review_ref")))


def review_cup_move(session, step_id, goal, evidence, *, invalidated_seq=None):
    """Pin the verified two-cup baseline to the existing DexHand proposal.

    A trusted independent observer supplies each occupied slot's frame object
    and physical instance IDs, plus the directed unit axis in the plan basis.
    None means a positively observed vacant slot. This function has no I/O.
    """
    try:
        if not _matches(goal, skill="move_slot"):
            return _review("unsupported_skill")
        proposal = review_cup_step(session, step_id, goal, evidence, invalidated_seq=invalidated_seq)
        if proposal["decision"] != "review_plan":
            return proposal
        data = session.state["observations"][-1]["data"]
        axis = evidence.get("axis_in_plan")
        if evidence.get("interior_visible") is not True:
            return _review("visible_cup_interior_required")
        if (not _review_source(evidence) or not _reviewed_exposure(data, evidence)
                or not _vector(axis, 3) or not isclose(dist(axis, [0, 0, 0]), 1, abs_tol=1e-6)):
            return _review("needs_exposure_and_measured_axis")
        instances = _slot_instances(data, evidence)
        src, dst = evidence["src"], evidence["dst"]
        try:
            measured_slot_offset(evidence, src, dst)
        except ValueError as exc:
            return _review(str(exc))
        if (instances is None or instances[dst] is not None
                or not _matches(evidence["slot_objects"][src], object_id=proposal["object_id"],
                                instance_id=proposal["instance_id"])):
            return _review("needs_two_cup_baseline")
        source = evidence["slot_objects"][src]
        if source_cup_conflict(source) or estimated_slot_geometry(source):
            return _review("check_source_and_empty_cup")
        return dict(proposal, **{key: deepcopy(evidence[key]) for key in (
            "table_id", "table_instance_id", "demo_slots", "slot_objects", "cup_area_visibility", *SLOT_MEASUREMENT,
            "axis_verified", "offset_m", "clock_id", "exposure_ns", "image_sha256", "evidence_ref")})
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, StopIteration):
        return _review("invalid_cup_baseline")


def _verdict(reason, conclusion="uncertain", obs=None):
    return dict(status="ok", conclusion=conclusion,
                evidence=[] if obs is None else [obs["observation_id"]], reason=reason)


def cup_verdict(ctx, *, proposal=None, receipt=None, raw=None, review=None, raw_plan=None, fixed_folder=None):
    """Verify one approved move using the original receipts and trusted reviews.

    The provider must obtain the pre-action proposal, receipt, raw files and
    independent process review outside model arguments and executor assertions.
    The post-action review cites coverage through release and hand withdrawal.
    Table and cup detection IDs may change. Both views must identify the
    same physical table_instance_id, target instance and protected instance.
    """
    try:
        action = ctx.target
        if not isinstance(action, dict) or action.get("skill") not in ("move_slot", NATIVE_SLOT_SKILL):
            return _verdict("unsupported_cup_action")
        if (not isinstance(raw, bytes) or not isinstance(raw_plan, bytes)
                or not _linked_cup_receipt(ctx, proposal, receipt, raw, raw_plan)):
            return _verdict("matching_cup_receipt_required")
        plan = strict_json(raw_plan)
        if (not _external(plan) or estimated_slot_geometry(
                receipt["result"]["data"], strict_json(raw), plan, plan.get("object", {}))):
            return _verdict("original_measured_cup_plan_required")
        native_slot = action["skill"] == NATIVE_SLOT_SKILL
        if native_slot and not validate_native_slot_return(action, receipt, proposal, raw, raw_plan):
            return _verdict("matching_native_slot_return_required")
        if problem := control_problem(receipt):
            return _verdict(problem)
        fixed = proposal.get("place") == "fixed_slot"
        if fixed or fixed_folder is not None:
            if (not fixed or native_slot or not matching_fixed_slot(
                    fixed_folder, action, proposal, receipt["result"]["data"], review, raw, raw_plan)):
                return _verdict("matching_fixed_slot_evidence_required")
            holding, attempt = False, 1
        else:
            signal = dexhand_result(raw)
            if signal["decision"] == "inspect_failed_lift":
                return _verdict("trial_lift_failed")
            if signal["decision"] not in ("inspect_grip", "inspect_placement"):
                return _verdict("resolve_original_cup_attempt")
            holding, attempt = signal["decision"] == "inspect_grip", signal["attempts"]
        if holding:
            if not matching_plan(dict(proposal, place="hold"), raw_plan, attempt=attempt):
                return _verdict("inspect_final_cup_plan")
        elif not fixed:
            if not matching_plan(proposal, raw_plan, attempt=attempt,
                                 reported=(receipt["result"]["data"], review or {})):
                return _verdict("inspect_final_cup_plan")
            axis = [row[1] for row in plan["object"]["B"]]
            if (not _vector(proposal.get("axis_in_plan"), 3) or dist(axis, proposal["axis_in_plan"]) >= 1e-6
                    or any(row.get("unit", "m") != "m"
                           or row.get("axis_frame_id", proposal["axis_frame_id"]) != proposal["axis_frame_id"]
                           for row in (plan, plan["object"]))):
                return _verdict("final_plan_axis_disagrees")
        obs = _latest_frame(ctx)
        pending = "grip_commanded_only" if holding else "release_commanded_needs_independent_review"
        if (obs is None or not _review_source(review) or estimated_slot_geometry(review)
                or not _linked(obs, review, ctx.run_id, ctx.task_id)):
            return _verdict(pending)
        data = obs["data"]
        if (not _reviewed_exposure(data, review)
                or not _matches(review, after_call_id=action["call_id"], station=proposal["station"],
                                table_instance_id=proposal["table_instance_id"], instance_id=proposal["instance_id"],
                                proposal_sha256=digest(proposal), attempt=attempt,
                                plan_sha256=sha256(raw_plan).hexdigest(), interrupted=False)):
            return _verdict(pending)
        if problem := control_problem(receipt, clock_id=review["clock_id"], exposure_ns=exposure_bounds(data)[0]):
            return _verdict(problem)
        before = next(o for o in reversed(ctx.observations)
                      if o["subject"] == "world" and o["seq"] < action["seq"])
        before_data = before["data"]
        if (before["observation_id"] != proposal["observation_id"]
                or not _matches(before_data, image_sha256=proposal["image_sha256"],
                                evidence_ref=proposal["evidence_ref"])
                or not _reviewed_exposure(before_data, proposal)
                or not _matches(proposal, clock_id=review["clock_id"])
                or exposure_bounds(before_data)[1] >= receipt["result"]["data"]["operation_start_ns"]):
            return _verdict("matching_pre_action_exposure_required")
        if holding:
            oid = review.get("object_id")
            item = data["objects"].get(oid) if _id(oid) else None
            if (_id(oid) and _matches(data, held=oid) and review.get("grip_visible") is True
                    and reviewed_identity(data, review) and review.get("released") is not True
                    and review.get("hand_clear") is not True
                    and _matches(item, noun="cup", color=proposal["color"]) and _external(item)
                    and item.get("visible", True) is True and item.get("occluded", False) is False
                    and not item.get("inside") and item.get("placement_status") not in ("direct", "conflict")
                    and item.get("on") is None):
                return _verdict("grip_observed_only", obs=obs)
            return _verdict(pending)
        prior = _slot_instances(before_data, proposal)
        final = _slot_instances(data, review)
        slots = proposal if native_slot else action["args"]
        src, dst = slots["src"], slots["dst"]
        if (prior is None or final is None or not all(type(i) is int and 0 <= i <= 2 for i in (src, dst))
                or prior[src] != proposal["instance_id"] or prior[dst] is not None):
            return _verdict("need_both_cups_and_three_slots")
        source = proposal["slot_objects"][src]
        original = before_data["objects"][source["object_id"]]
        if (source_cup_conflict(original, source) or estimated_slot_geometry(original, source, proposal)
                or source["object_id"] != proposal["object_id"]):
            return _verdict("source_cup_evidence_conflict")
        expected = prior.copy()
        expected[src], expected[dst] = None, prior[src]
        protected = next(i for i, instance in enumerate(prior) if instance is not None and i != src)
        moved = review.get("moved_object_ids")
        if (final[protected] != prior[protected] or review["demo_slots"][protected] != proposal["demo_slots"][protected]
                or review.get("protected_unchanged") is False
                or _names(moved) and any(oid != prior[src] for oid in moved)):
            return _verdict("protected_object_changed", "failure", obs)
        if final != expected or review["demo_slots"][dst] != proposal["color"]:
            return _verdict("observed_cup_slot_mismatch", "failure", obs)
        landing = review["slot_objects"][dst]
        placed = data["objects"][landing["object_id"]]
        if (review.get("object_id", landing["object_id"]) != landing["object_id"]
                or estimated_slot_geometry(landing, placed)):
            return _verdict("destination_cup_evidence_conflict")
        if terminal_cup_conflict(review, landing, placed):
            return _verdict("cup_terminal_conditions_failed", "failure", obs)
        if fixed:
            supported = _matches(review, destination_matched=True, released=True, stable=True, hand_clear=True,
                                 protected_unchanged=True, moved_object_ids=[proposal["instance_id"]])
        else:
            supported = review_cup_outcome(ctx, proposal, receipt, raw, review,
                                           raw_plan=raw_plan)["decision"] == "placement_supported"
        if data.get("held") is not None or review.get("upright") is not True or not supported:
            return _verdict(pending)
        return _verdict("single_cup_placement_confirmed", "success", obs)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, StopIteration,
            ImportError, OSError, RuntimeError):
        return _verdict("invalid_cup_evidence")
