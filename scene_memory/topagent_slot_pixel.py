"""Compare retained fixed-transfer pixels to a 02 three-slot review, offline.

The fixed host only supports one container. These checks do not register a
multi-cup action, infer metric offsets from pixels or supply a final plan.
"""
from itertools import combinations

from .action_evidence import _id
from .fixed_pixel import _inside
from .fixed_transfer import review_fixed_transfer
from .topagent_effect import _external
from .topagent_native_slot import SLOT_MEASUREMENT, measured_slot_offset
from .v6_log import _matches, _require, digest


def _regions(boxes):
    if not isinstance(boxes, list) or len(boxes) != 3:
        return False
    for box in boxes:
        if (not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box)
                or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480)):
            return False
    return all(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
               for a, b in combinations(boxes, 2))


def _link_pixels(record, proposal, review):
    parent = record["parent"]
    scope = {k: parent[k] for k in ("run_id", "task_id", "scene_version")}
    _require(_matches(proposal, **scope, decision="review_action", next_skill="move_slot",
                      observation_id=record["approval"]["observation_id"])
             and _external(proposal) and not proposal.get("execution_authorized"),
             "linked_three_slot_proposal_required")
    args = proposal["bindings"]
    src, dst = args["src"], args["dst"]
    offset = measured_slot_offset(proposal, src, dst)
    bindings = proposal["slot_bindings"]
    occupants = [item[0] if item else None for item in bindings]
    _require(len(bindings) == len(set(occupants)) == 3 and occupants[dst] is None
             and bindings[src] == [proposal["target"], args["cup_id"]]
             and all(_id(item) for item in occupants if item is not None), "invalid_slot_occupants")
    _require(_external(review) and _matches(review, parent=parent, proposal_sha256=digest(proposal),
             approval_id=record["approval"]["approval_id"], independent_of_executor=True,
             source_kind="visual_review", reviewer=record["reviewer"], **{k: proposal[k] for k in
             ("station", "table_instance_id", *SLOT_MEASUREMENT)})
             and len(review["views"]) == 3, "independent_three_view_slot_record_required")
    _view_pixels(record, review["views"], occupants, src, dst, proposal["target"])
    return offset


def _view_pixels(record, views, occupants, src, dst, target):
    """Same three-view identity and pixel checks for both host receipt formats."""
    _require(isinstance(views, list) and len(views) == len(record["observations"]) == 3,
             "independent_three_view_slot_record_required")
    occupants = list(occupants)
    refs = set()
    for i, (frame, witness) in enumerate(zip(record["observations"], views)):
        if i == 1:
            occupants[src] = None
        elif i == 2:
            occupants[dst] = target
        expected = {k: frame[k] for k in ("observation_id", "web_frame_id", "camera_session",
                                         "after_call_id", "image_sha256", "depth_sha256")}
        _require(_external(witness) and witness.get("source_kind") != "executor"
                 and witness.get("independent_of_executor", True) is True
                 and _matches(witness, **expected, observation_call_id=frame["call_id"],
                 slot_instances=occupants, held_instance_id=target if i == 1 else None,
                 fully_visible=True, protected_stationary=True)
                 and _id(witness.get("review_ref")) and witness["review_ref"] not in refs,
                 "different_or_obscured_slot_view")
        refs.add(witness["review_ref"])
        regions = witness["slot_regions_xyxy"]
        _require(_regions(regions), "three_distinct_slot_regions_required")
        if i < 2:
            mark = record["children"][i]["selection"]
            box = regions[src if i == 0 else dst]
            x1, y1, x2, y2 = mark["bbox_xyxy"]
            _require(mark["noun"] == ("cup" if i == 0 else "table")
                     and _inside(box, mark) and box[0] <= x1 < x2 <= box[2] and box[1] <= y1 < y2 <= box[3],
                     "grasp_pixel_outside_source_cup" if i == 0 else "landing_patch_outside_destination")


def review_fixed_slot_transfer(folder, *, proposal, review=None):
    """Read the fixed originals. An independent witness maps slots in each image.

    proposal is the table story's measured candidate before native side mapping.
    review.outcome uses the fixed trial's independent review template. Each
    review.views entry names all three physical occupants (None means visibly
    vacant) and their disjoint regions in that view's original 640x480 grid.
    Pixel matches alone cannot establish that the ordered side plan was used.
    """
    review = review if isinstance(review, dict) else {}
    record = review_fixed_transfer(folder, review=review.get("outcome"))
    result = dict(decision="pause", reason=record.get("reason"), parent=record.get("parent"),
                  query=record.get("query"), control_returned=record["control_returned"],
                  fixed_status=record["status"], pixels_match=False, final_plan_verified=False,
                  confirmed=[], sent=False, retry_allowed=False, execution_authorized=False,
                  physical_result_verified=False)
    if result["query"]:
        return dict(result, decision="wait", reason="query_original_call")
    if record["status"] != "manual_consistent":
        return result
    try:
        signed = _link_pixels(record, proposal, review)
    except ValueError as exc:
        return dict(result, reason=str(exc))
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError):
        return dict(result, reason="incomplete_linked_slot_review")
    return dict(result, decision="report", reason="pixel_review_only_original_final_plan_missing",
                pixels_match=True, signed_offset_m=signed, review_ref=record["review_ref"],
                child_calls=[c["call_id"] for c in record["children"]])
