"""Read-only link between a 02 slot change and a separately approved fixed transfer.

The local return provider supplies the Path. Never derive it from a model
argument, a receipt or a review. There is no controller or retry entry here.
"""
from hashlib import sha256
from math import dist
from pathlib import Path

from core.structured_output import strict_json
from .desk_placement import _number, _vector
from .field_cup_return import review_web_results
from .topagent_native_slot import estimated_slot_geometry, measured_slot_offset
from .v6_log import _matches, _require, digest


FIXED_SLOTS = ("slot_centers_torso_m", "slot_tolerance_m")


def measured_centers(facts, src, dst):
    """Compare one independently measured, directed table axis with three 3-D centres."""
    measured_slot_offset(facts, src, dst)
    centers, tolerance = (facts.get(k) for k in FIXED_SLOTS)
    axis, positions = facts["axis_in_plan"], facts["slot_axis_m"]
    _require(facts["axis_frame_id"] == "torso" and _number(tolerance) and tolerance > 0
             and isinstance(centers, list) and len(centers) == 3 and all(_vector(c, 3) for c in centers),
             "measured_torso_slot_centers_required")
    for i in (1, 2):
        delta = positions[i] - positions[i-1]
        predicted = [x + delta * a for x, a in zip(centers[i-1], axis)]
        _require(2 * tolerance < abs(delta) and 2 * tolerance < dist(centers[i], centers[i-1])
                 and dist(centers[i], predicted) <= tolerance, "ambiguous_fixed_slot_geometry")
    return centers


def fixed_cup_bundle(folder, *, parent, slot_review=None):
    """Read the fixed host's final checkpoint and original service files. No motion."""
    from . import fixed_trial as fx
    from .topagent_fixed import inspect_fixed_host
    from .topagent_slot_pixel import _view_pixels

    _require(isinstance(folder, Path) and folder.is_absolute() and folder.name == fx.transfer_id(parent)
             and folder.resolve(strict=True) == folder, "local_fixed_transfer_folder_required")
    host = folder.parent / ("host-" + digest([parent["run_id"], parent["task_id"]])[:32])
    _require(host.resolve(strict=True) == host, "local_fixed_host_folder_required")
    checkpoint = fx._load(host, "handback.json")
    report = inspect_fixed_host(checkpoint, folder.parent)
    _require(_matches(report, parent=parent, control_returned=True, receiver_guard="handback_recorded",
                      host_pending=None, host_return_recorded=True, host_call_status="ok")
             and report.get("query") is None and report["status"] in ("needs_independent_review", "manual_consistent")
             and _matches(report["approval"], noun="cup", granted=True, parent=parent),
             "original_fixed_cup_handback_required")
    grasp, place = report["children"]
    lines, replies = [], []
    hand = report["approval"]["hand"]
    for child, action in ((grasp, "grasp"), (place, "place")):
        line = fx._read(folder, action + ".line")
        result = strict_json(line)
        _require(_matches(child, completed=True, action=action, hand=hand, no_send=False,
                          service_line_sha256=sha256(line).hexdigest(), receiver_result_sha256=digest(result))
                 and _matches(result, hand=hand, frame=child["request"]["frame"]),
                 "different_fixed_child_return")
        lines.append(line)
        replies.append(result)
    _require(_matches(review_web_results(replies), native_pair_completed=True,
                      placement_geometry="no_estimate_reported")
             and replies[0].get("holding_arms") is True and replies[1].get("holding_arms") is False
             and not estimated_slot_geometry(*replies), "original_measured_cup_pair_required")
    raw_plan = fx._read(folder, "place-plan.json")
    saved = strict_json(raw_plan)
    plan = saved["plan"]
    returned = fx._load(folder, "place-receiver-return.json")
    link = dict(invocation_ref=place["invocation_ref"], binding_sha256=place["receiver_binding"],
                place_plan_sha256=digest(plan))
    _require(_matches(saved, **link) and _matches(returned, **link)
             and digest(returned["result"]) == digest(replies[1]) and grasp["receiver_binding"] == place["receiver_binding"]
             and _matches(plan, **{k: place["request"][k] for k in ("action", "hand", "frame", "x", "y")}),
             "different_fixed_place_plan")
    steps = plan["steps"]
    labels = [r[0] for r in steps]
    _require(not estimated_slot_geometry(plan, plan["carry"])
             and _vector(plan["carry"]["size"], 3) and min(plan["carry"]["size"]) > 0
             and _vector(plan["target_torso_m"], 3)
             and all(len(r) == 3 and _vector(r[1], 7) and _vector(r[2], 6) for r in steps)
             and labels.count("放置松手") == 1 and labels[-1] == "放置退手"
             and labels.index("放置松手") < labels.index("放置退手"), "incomplete_fixed_place_plan")
    ref = dict(parent=parent, checkpoint_sha256=digest(checkpoint), grasp_call_id=grasp["call_id"],
               clock_id=report["clock_id"], grasp_sent_ns=grasp["sent_ns"], place_sent_ns=place["sent_ns"],
               bridge_return_ns=report["handoff"]["end_ns"],
               place_call_id=place["call_id"], grasp_sha256=sha256(lines[0]).hexdigest(), **link)
    if slot_review is not None:
        _view_pixels(report, **slot_review)
    return dict(raw=lines[1], raw_plan=raw_plan, fixed_folder=folder, fixed_ref=ref)


def matching_fixed_slot(folder, action, proposal, data, review, raw, raw_plan):
    """No legacy attempts synthesized. Exactly one child pair belongs to this handoff."""
    handoff = action["handoff"]
    _require(_matches(handoff, proposal_sha256=digest(proposal)), "changed_fixed_slot_handoff")
    src, dst = action["args"]["src"], action["args"]["dst"]
    centers = measured_centers(proposal, src, dst)
    occupants = [item["instance_id"] if item else None for item in proposal["slot_objects"]]
    bundle = fixed_cup_bundle(folder, parent=handoff["fixed_parent"], slot_review=dict(
        views=review["fixed_views"], occupants=occupants, src=src, dst=dst, target=proposal["instance_id"]))
    plan = strict_json(raw_plan)["plan"]
    ref = bundle["fixed_ref"]
    return (bundle["raw"] == raw and bundle["raw_plan"] == raw_plan
            and all(digest(row["fixed_ref"]) == digest(ref) for row in (review, data))
            and data["clock_id"] == ref["clock_id"] and data["control_release_ns"] >= ref["bridge_return_ns"]
            and data["operation_start_ns"] <= ref["grasp_sent_ns"] < ref["place_sent_ns"] < data["execution_ended_ns"]
            and proposal["target_torso_m"] == centers[dst]
            and dist(plan["target_torso_m"], centers[dst]) <= proposal["slot_tolerance_m"])
