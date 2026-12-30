"""Bind independent shelf evidence and timed control records for a TopAgent step."""

from primitive_vla.tools.contracts import ToolResult

from .action_evidence import _id
from .station_frame import SHELF_MAX_GAP_NS as _MAX_GAP_NS, exposure_bounds
from .topagent_cycle import control_problem, handoff_problem
from .topagent_effect import _external, _latest_frame, _linked_independent_review, shelf_control_returned
from .v6_log import _matches


def _uncertain(reason):
    return dict(status="ok", conclusion="uncertain", reason=reason, evidence=[])


def _window_bounds(obs, review):
    """Use at least the registered error of this camera clock across the fixed view."""
    data = obs["data"]
    exposure_bounds(data)
    error = data.get("exposure_error_ns", 0)
    for row in review["observations"]:
        exposure_bounds(row)
        yield exposure_bounds(dict(exposure_ns=row["exposure_ns"],
                                   exposure_error_ns=max(error, row.get("exposure_error_ns", 0))))


def _review_window_problem(ctx, obs, receipt, review, stamp):
    data = receipt["result"]["data"]
    clock = data["clock_id"]
    scope = review["scope"]
    if not _matches(scope, end_record_id=data["end_record_id"], stop_record_id=data["stop_record_id"]):
        return "review_control_record_conflict"
    if not _matches(stamp, clock=clock):
        return "review_clock_conflict"

    grip, *terminal = _window_bounds(obs, review)
    if not data["operation_start_ns"] <= grip[0] <= grip[1] < min(data["execution_ended_ns"], data["standstill_ns"]):
        return "grasp_exposure_outside_execution"
    if obs["data"]["exposure_ns"] != review["observations"][-1]["exposure_ns"]:
        return "terminal_observation_exposure_conflict"
    gate = handoff_problem if "control_events" in data else control_problem
    problem = gate(receipt, clock_id=clock, exposure_ns=terminal[0][0])
    if problem:
        return problem
    settled = max(data["control_release_ns"], data["standstill_ns"])
    if terminal[0][1] - settled > _MAX_GAP_NS:
        return "first_terminal_exposure_too_late"
    if terminal[-1][0] - terminal[0][1] < 1_000_000_000 or any(
            later[0] <= earlier[1] or later[1] - earlier[0] > _MAX_GAP_NS
            for earlier, later in zip(terminal, terminal[1:])):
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
        grasp, *terminal = review["observations"]
        if (grasp.get("grip") != "held"
                or not all(_matches(row, visible=True, identity_verified=True, grip="clear", zone=True)
                           for row in terminal)):
            return "uncertain", "conflicting_shelf_frame_evidence"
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


def _selection_matches(ctx, data, loaded, instruction):
    """Correlate the existing native selection ledger with this exact action.

    The ledger only identifies preparation. It cannot replace the independent
    observation of which adapter was used or the actual controller return.
    """
    from agent_v1.g1skills import TRANSPORT
    from agent_v1.selection import RECORD_FORMAT
    from .field_shared_shelf import SHELF_RANK
    from .v6_log import digest

    record = loaded.get("selection_record")
    action = ctx.target
    args = action["args"]
    return (_external(record)
            and _matches(record, format=RECORD_FORMAT, transport=TRANSPORT, real_g1skills_service=True,
                         run_id=ctx.run_id, task_id=ctx.task_id, call_id=action["call_id"],
                         scene_version=action["scene_version"], subgoal_id=ctx.step_id, skill="shelve_bowl",
                         target=args["bowl_id"], task=data["task"], step=data["step"],
                         checkpoint_step=data["step"], artifact_id=loaded["artifact_id"], instruction=instruction,
                         rank=SHELF_RANK, state="selected", http_status=200, delivery="delivered", error=None,
                         execution_authorized=False, action_completed=False)
            and record.get("replayed_from_ledger", False) is False
            and digest(record.get("parameters")) == digest(args)
            and _matches(data, artifact_id=loaded["artifact_id"])
            and _matches(action.get("handoff"), task=data["task"], step=data["step"],
                         artifact_id=loaded["artifact_id"]))


def _process_problem(ctx, obs, receipt, review, profile, process):
    """Keep operator evidence of contact, release and withdrawal separate from static poses."""
    from .field_shared_shelf import SHELF_ARTIFACT, SHELF_WEIGHT, _field_profile
    from .topagent_shelf_station import ENTRY

    data = receipt["result"]["data"]
    before = next((o for o in reversed(ctx.observations)
                   if o["subject"] == "world" and o["seq"] < ctx.target["seq"]), None)
    if not before:
        return "shelf_field_profile_required"
    try:
        _field_profile(profile, ctx.run_id, ctx.task_id)
    except ValueError as exc:
        return str(exc)
    except ImportError:
        return "shelf_release_catalog_unavailable"
    if (not _matches(before["data"], timestamp_source="exposure", clock_id=data["clock_id"])
            or type(before["data"].get("exposure_ns")) is not int or before["data"]["exposure_ns"] < 0):
        return "linked_shelf_pre_action_exposure_required"
    if (not _matches(review["view"], level_basis=profile["level_basis"], layer_count=profile["layer_count"])
            or profile["level_basis"] not in ("top_down", "bottom_up")
            or type(profile["layer_count"]) is not int or profile["layer_count"] < 2):
        return "shelf_layer_convention_conflict"
    grasp, terminal, *_ = _window_bounds(obs, review)
    problem = handoff_problem(receipt, before_ns=exposure_bounds(before["data"])[1], clock_id=data["clock_id"],
                              exposure_ns=terminal[0])
    if problem:
        return problem
    fields = ("bowl_instance_id", "rack_instance_id", "station_id", "layer_count", "level_basis")
    if (not _external(process) or process.get("source_kind") == "executor" or not _id(process.get("source_ref"))
            or process["source_ref"] in (profile["source_ref"], before["data"]["evidence_ref"],
                                        obs["data"]["evidence_ref"])
            or not _matches(process, run_id=ctx.run_id, task_id=ctx.task_id, call_id=ctx.target["call_id"],
                            step_id=ctx.step_id, before=before["observation_id"], after=obs["observation_id"],
                            independent_of_executor=True, clock_id=data["clock_id"], layer=2,
                            **{k: profile[k] for k in fields})):
        return "same_call_shelf_process_required"
    loaded = process.get("loaded_adapter")
    if (not _external(loaded) or not _id(loaded.get("source_ref"))
            or loaded["source_ref"] in (process["source_ref"], profile["source_ref"])
            or not _matches(loaded, call_id=ctx.target["call_id"], task_id=data["task"], step=data["step"],
                            run=profile["station"]["profile"]["release_run"],
                            artifact_id=SHELF_ARTIFACT, weight_sha256=SHELF_WEIGHT)):
        return "same_call_shelf_adapter_required"
    # G1config selects in its own client. The old TopAgent /select ledger
    # belongs only to the separate, preselected entry.
    handoff = ctx.target.get("handoff", {})
    if "entrypoint" in handoff or "station_trace" in loaded or "entrypoint" in data:
        identity = dict(entrypoint=ENTRY, task=data["task"], step=data["step"], artifact_id=SHELF_ARTIFACT)
        trace = loaded.get("station_trace")
        if (not _matches(handoff, **identity) or not _matches(data, **identity)
                or "selection_record" in loaded or not _external(trace)
                or not _matches(trace, status="native_trace_only", request_matches_selection=True,
                                time_compatible=True, return_501_reported=True, issues=[],
                                run_id=ctx.run_id, task_id=ctx.task_id, call_id=ctx.target["call_id"],
                                step_id=ctx.step_id, scene_version=ctx.target["scene_version"],
                                observation_id=before["observation_id"], image_sha256=before["data"]["image_sha256"],
                                args=ctx.target["args"], **identity)):
            return "same_call_shelf_station_trace_required"
    elif ("artifact_id" in data or ctx.target.get("native_return") or "handoff" in ctx.target
          or "selection_record" in loaded or "release_files" in profile):
        if not _selection_matches(ctx, data, loaded, profile["station"]["profile"]["instruction"]):
            return "same_call_shelf_selection_required"
    contact, release, withdraw = (process.get(k) for k in ("contact_ns", "release_ns", "withdraw_ns"))
    if (not all(type(t) is int for t in (contact, release, withdraw))
            or not grasp[1] <= contact < release < withdraw <= data["execution_ended_ns"]):
        return "shelf_contact_release_withdrawal_required"
    return None


def shelf_step_verdict(ctx, *, receipt=None, effect=None, review_bytes=None, field_profile=None, process=None):
    """Return the TopAgent shelf step verdict without dispatch, I/O or host mutation.

    The trusted host supplies the original deliver envelope and the exposure
    clock from the camera side. Take effect from ShelfBowlEffect.execute and
    review_bytes from its review_resource_id, never from an action or planner.
    The control receipt's end and stop IDs must refer to the same records used
    by that provider. Evidence cites only the latest world observation ID.
    For field stories supply the same station profile used before approval and
    a trusted process review keyed to this exact call and its before/after views.
    For G1config attach review_station_trace() as process.loaded_adapter.station_trace.
    Only the separate TopAgent-selected route uses loaded_adapter.selection_record.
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
        problem = control_problem(receipt, clock_id=frame["clock_id"], exposure_ns=exposure_bounds(frame)[0])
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
        if conclusion == "success" and (field_profile is not None or process is not None
                                        or "entrypoint" in ctx.target.get("handoff", {})):
            problem = _process_problem(ctx, obs, receipt, review, field_profile, process)
            if problem:
                return _uncertain(problem)
        evidence = [] if conclusion == "uncertain" else [obs["observation_id"]]
        return dict(status="ok", conclusion=conclusion, reason=reason, evidence=evidence)
    except (ValueError, AttributeError, TypeError, KeyError, IndexError, OverflowError):
        return _uncertain("invalid_shelf_evidence")
