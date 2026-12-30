"""Join one field20 handoff to an automatic 02-A cup observation, offline.

The station owner must register the *settled* pose and this exposure against
the fixed B view. A similar-looking cup, matching goal, or stationary motion
estimate cannot substitute for that registration. No dispatch port.
"""
from .action_evidence import EvidenceError, _id, require_evidence as _require, review_fault
from .cup_autonomy import observe_table
from .posnav_phases import check_phase_source
from .single_cup import CLOSED
from .single_cup_handoff import review_handoff
from .station_frame import normalize_initial_coral_frame
from .topagent_readonly import _check_capture_scope
from .v6_log import _matches, digest


def _registered_pair(plan, capture, data, review, registration, view):
    pair = view["capture"]
    _require(_matches(data, source_kind="dexhand", robot_station=review["station_id"],
                      image_size=[640, 480], depth_sha256=pair["depth_sha256"])
             and _id(data.get("pose_id")) and not data.get("screen_conflicts")
             and not any(data.get(k) for k in ("estimated_depth", "estimated_object")),
             "arrival_dexhand_inventory_required")
    frame = normalize_initial_coral_frame(view["jpeg"], pair)
    _check_capture_scope(data, pair, frame)
    nav = review["navigation"]
    check_phase_source(capture, registration)
    scope = {k: review[k] for k in ("run_id", "task_id", "navigation_call_id", "request_id",
                                    "operation_call_id", "station_id", "clock_id", "transform_version",
                                    "backend_exit_ref", "observation_call_id", "image_sha256", "exposure_ns")}
    _require(_matches(registration, **scope, coordinate_frame=plan["station"]["frame_id"],
                      map_version=plan["station"]["map_version"], pose_id=data["pose_id"],
                      pose_after_settle=nav["pose_after_settle"], depth_sha256=pair["depth_sha256"],
                      evidence_ref=data["evidence_ref"], table="B", fixed_view_verified=True,
                      direction_verified=True, participant_left="image_right", no_intervening_motion=True,
                      independent_of_executor=True)
             and all(_id(registration.get(k)) for k in ("calibration_ref", "source_ref"))
             and registration["source_ref"] not in {
                 review["backend_exit_ref"], data["evidence_ref"],
                 *(v for k, v in nav.items() if k.endswith("_ref"))},
             "independent_settled_b_view_registration_required")


def review_cup_arrival(plan, *, capture, handoff, inventory, backend_exit, view,
                       registration, now_s=None, unresolved=None):
    """Return one participant-relative observation, never a fixed transfer.

    Supply the same field20 inputs as review_handoff, plus the paired camera
    bytes and an independent camera/stance registration for this exposure.
    No clock callback means replay at the producer's recorded receipt.
    The operation host still requires its own observations and approval.
    """
    result = dict(CLOSED, status="paused", ready_for_fixed=False)
    if unresolved is not None:
        return dict(result, status="query_original_only", original=unresolved)
    stage = "handoff"
    try:
        review = review_handoff(plan, capture=capture, handoff=handoff, inventory=inventory,
                                backend_exit=backend_exit)
        if review["status"] != "ready_for_fixed":
            return dict(result, blocked_at=review.get("blocked_at", stage),
                        reason=review.get("reason", review["status"]))
        nav = review["navigation"]
        _require(_matches(nav, physical_stop_confirmed=True, control_handoff_confirmed=True,
                          controller_verified=True, fresh_frame=True, control_returned=True),
                 "independent_stop_and_control_required")
        stage = "registration"
        _registered_pair(plan, capture, inventory, review, registration, view)
        stage = "cup"
        candidate = observe_table(view, now_s=now_s)
        containers = [obj for obj in inventory.get("objects", {}).values() if obj["noun"] in ("cup", "bowl")]
        _require(not containers or (len(containers) == 1 and _matches(
                 containers[0], noun="cup", bbox_xyxy=candidate["bbox_xyxy"])
                 and containers[0].get("visible", True) is True
                 and not any(containers[0].get(k) for k in ("held_by", "occluded", "clipped", "truncated"))),
                 "conflicting_arrival_cup")
        return dict(result, status="candidate", slot=candidate["slot"],
                    plan_sha256=digest(plan), registration_ref=registration["source_ref"],
                    calibration_ref=registration["calibration_ref"], evidence_ref=inventory["evidence_ref"],
                    image_sha256=candidate["image_sha256"], depth_sha256=candidate["depth_sha256"],
                    recorded_time_only=candidate["recorded_time_only"],
                    **{k: review[k] for k in ("run_id", "task_id", "clock_id", "exposure_ns",
                                             "navigation_call_id", "request_id", "operation_call_id",
                                             "observation_call_id", "backend_exit_ref", "station_id")})
    except EvidenceError as exc:
        return dict(result, reason=str(exc), blocked_at=stage)
    except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError, OSError) as exc:
        return dict(result, reason="invalid_cup_arrival", blocked_at=stage, **review_fault(exc))
