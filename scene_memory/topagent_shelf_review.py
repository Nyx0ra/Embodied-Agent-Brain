"""Bind independent shelf evidence and timed control records for a TopAgent step."""

from primitive_vla.tools.contracts import ToolResult

from .action_evidence import _id
from .shelf_placement import _MAX_GAP_NS
from .topagent_cycle import control_problem, handoff_problem
from .topagent_effect import _latest_frame, _linked_independent_review, shelf_control_returned
from .v6_log import _matches


def _uncertain(reason):
    return dict(status="ok", conclusion="uncertain", reason=reason, evidence=[])


def _review_window_problem(ctx, obs, receipt, review, stamp):
    data = receipt["result"]["data"]
    clock = data["clock_id"]
    scope = review["scope"]
    if not _matches(scope, end_record_id=data["end_record_id"], stop_record_id=data["stop_record_id"]):
        return "review_control_record_conflict"
    if not _matches(stamp, clock=clock):
        return "review_clock_conflict"

    grip, *terminal = [row["exposure_ns"] for row in review["observations"]]
    if not data["operation_start_ns"] <= grip < min(data["execution_ended_ns"], data["standstill_ns"]):
        return "grasp_exposure_outside_execution"
    if obs["data"]["exposure_ns"] != terminal[-1]:
        return "terminal_observation_exposure_conflict"
    gate = handoff_problem if "control_events" in data else control_problem
    problem = gate(receipt, clock_id=clock, exposure_ns=terminal[0])
    if problem:
        return problem
    settled = max(data["control_release_ns"], data["standstill_ns"])
    if terminal[0] - settled > _MAX_GAP_NS:
        return "first_terminal_exposure_too_late"
    if terminal[-1] - terminal[0] < 1_000_000_000 or any(
            later - earlier > _MAX_GAP_NS for earlier, later in zip(terminal, terminal[1:])):
        return "insufficient_continuous_terminal_exposures"

    frame_digests = {row["detection"]["image_sha256"] for row in review["observations"]}
    if any(row.get("seq", ctx.target["seq"]) < ctx.target["seq"]
           and row["data"].get("image_sha256") in frame_digests for row in ctx.observations):
        return "pre_action_frame_reused_for_shelf_review"
    return None


def _review_conclusion(review, stamp):
    checks = review["checks"]
    released, stable, in_goal_zone = (checks[k] for k in ("released", "stable", "in_goal_zone"))
    if any(value is not None and type(value) is not bool for value in (released, stable, in_goal_zone)):
        return "uncertain", "invalid_shelf_evidence"
    if in_goal_zone is False:
        return "failure", "bowl_on_wrong_shelf_layer"
    if stable is False:
        return "failure", "bowl_not_stable"
    if released is False:
        return "failure", "bowl_still_grasped"
    if released and stable and in_goal_zone and stamp.get("interrupted") is False:
        return "success", "independent_fixed_view_shelf_review"

    if review.get("reason") == "discontinuous or conflicting placement evidence":
        return "uncertain", "shelf_review_discontinuous_or_conflicting"
    grasp, *terminal = review["observations"]
    if any(row.get("visible") is False or row["detection"].get("status") in ("not_detected", "poor_quality")
           for row in terminal):
        return "uncertain", "bowl_not_visible_in_terminal_window"
    if grasp.get("grip") != "held":
        return "uncertain", "held_bowl_reference_required"
    if any(row.get("identity_verified") is False for row in terminal):
        return "uncertain", "terminal_bowl_identity_unresolved"
    if review.get("reason") == "hand clearance or visible support unresolved":
        return "uncertain", "shelf_hand_clearance_or_support_unresolved"
    return "uncertain", "inconclusive_shelf_review"


def shelf_step_verdict(ctx, *, receipt=None, effect=None, review_bytes=None):
    """Return the TopAgent shelf step verdict without dispatch, I/O or host mutation.

    The trusted host supplies the original deliver envelope and the exposure
    clock from the camera side. Take effect from ShelfBowlEffect.execute and
    review_bytes from its review_resource_id, never from an action or planner.
    The control receipt's end and stop IDs must refer to the same records used
    by that provider. Evidence cites only the latest world observation ID.
    """
    try:
        if receipt is None:
            return _uncertain("missing_control_receipt")
        if ctx.skill != "verify_effect" or not shelf_control_returned(ctx, receipt):
            return _uncertain("matching_control_return_required")
        problem = control_problem(receipt)
        if problem:
            return _uncertain(problem)
        data = receipt["result"]["data"]
        if not all(_id(data.get(k)) for k in ("end_record_id", "stop_record_id")):
            return _uncertain("execution_or_stop_record_required")
        obs = _latest_frame(ctx)
        if obs is None:
            return _uncertain("fresh_post_action_observation_required")
        frame = obs["data"]
        if (frame.get("timestamp_source") != "exposure" or not _id(frame.get("clock_id"))
                or type(frame.get("exposure_ns")) is not int):
            return _uncertain("linked_exposure_required")
        problem = control_problem(receipt, clock_id=frame["clock_id"], exposure_ns=frame["exposure_ns"])
        if problem:
            return _uncertain(problem)
        if effect is None or review_bytes is None:
            return _uncertain("missing_independent_shelf_review")
        if not isinstance(effect, ToolResult):
            return _uncertain("invalid_shelf_evidence")
        review = _linked_independent_review(ctx, obs, effect, review_bytes)
        reason = effect.payload.get("reason")
        if review is None or type(reason) is not str or not _matches(review, reason=reason):
            return _uncertain("unlinked_independent_shelf_review")
        stamp = effect.payload["shelf_window"]
        problem = _review_window_problem(ctx, obs, receipt, review, stamp)
        if problem:
            return _uncertain(problem)

        conclusion, reason = _review_conclusion(review, stamp)
        evidence = [] if conclusion == "uncertain" else [obs["observation_id"]]
        return dict(status="ok", conclusion=conclusion, reason=reason, evidence=evidence)
    except (ValueError, AttributeError, TypeError, KeyError, IndexError, OverflowError):
        return _uncertain("invalid_shelf_evidence")
