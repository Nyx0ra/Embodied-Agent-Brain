"""One 619 G1config arrival, a fixed single-cup window and empty-hand return.

All inputs are retained records supplied by the host. No process, transport,
robot, model or device access. A reviewed stage never authorizes a command.
"""
from copy import deepcopy
from math import pi

from .action_evidence import EvidenceError, _id, require_evidence as _require, review_fault
from .desk_placement import _number
from .fixed_trial import transfer_id
from .posnav_phases import check_phase_source
from .posnav_review import FIELD20_FRAME, check_station, review_posnav
from .topagent_effect import _external
from .v6_log import _matches, digest


_IDS = ("run_id", "task_id", "navigation_call_id", "request_id", "transform_version", "operation_call_id")
_FRAME = ("frame_id", "clock_id", "exposure_ns", "observation_call_id", "image_sha256", "camera_session",
          "source_id", "station_id", "pose_frame_id")


def station_for_goal(selected_goal, *, station_id, map_version, position_tolerance_m, yaw_tolerance_rad):
    """Keep the caller's registered goal and tolerances in the field20 frame."""
    station = dict(station_id=station_id, map_version=map_version, frame_id=FIELD20_FRAME,
                   unit="m", angle_unit="rad", goal=deepcopy(selected_goal),
                   position_tolerance_m=position_tolerance_m, yaw_tolerance_rad=yaw_tolerance_rad)
    _require(isinstance(selected_goal, dict) and set(selected_goal) == {"x", "y", "yaw"}
             and all(map(_number, selected_goal.values())) and abs(selected_goal["yaw"]) <= pi,
             "invalid_single_cup_goal")
    check_station(station)
    return station


def _scope(result):
    return {k: result[k] for k in (*_IDS, "station_id", "clock_id")}


def _offline(row):
    # Same channels and listener checks as fixed_keeper, *before* reservation
    # or after its release. A path left by an exited listener is not a process.
    return (_matches(row, navigation_listener=False, panel_listener=False, onboard_navigation_present=False,
                     active_controllers=[])
            and _matches(row.get("channels"), arm="not_observed", body="not_observed", nav="not_observed",
                         handoff_session=False, interlock=False, field_pending=False))


def _exit(result, capture, row):
    nav = result["navigation"]
    check_phase_source(capture, row)
    _require(_matches(row, **_scope(result), controller_session=nav["controller_session"],
                      run=nav["controller_run"], arrival_ref=nav["nav_evidence_ref"], backend_exited=True)
             and _id(row.get("source_ref")) and row["source_ref"] not in {
                 v for k, v in nav.items() if k.endswith("_ref")}
             and type(row.get("at_ns")) is int
             and max(nav["standstill_ns"], nav["motion_at_ns"], capture["navigation_status"]["at_ns"])
             <= row["at_ns"] < result["exposure_ns"] - result["exposure_error_ns"]
             and _offline(row), "navigation_backend_exit_required")


def _return(result, returned):
    """The fixed host has its own window/run and task_id='fixed'. Never rename these.

    window is fixed_window.inspect_latest() from the same closed transfer.
    link is the dispatch owner's independent association captured on approval.
    site is the post-close empty-hand / standstill and resource observation.
    Neither closure nor a host-side success flag establishes the cup's effect.
    """
    window, link, released, closed, site = (
        returned[k] for k in ("window", "link", "released", "closed", "site"))
    _require(all(map(_external, (returned, window, link, released, closed, site))),
             "original_fixed_return_required")
    parent = window["parent"]
    namespace = transfer_id(parent)
    _require(_matches(window, status="closed", purpose="transfer", ref=parent["run_id"],
                      source="local_window_records") and _matches(parent, task_id="fixed")
             and _matches(link, **_scope(result), parent=parent, backend_exit_ref=result["backend_exit_ref"],
                          arrival_image_sha256=result["image_sha256"],
                          arrival_observation_call_id=result["observation_call_id"],
                          noun="cup", granted=True)
             and _id(link.get("source_ref")) and link["source_ref"] != result["backend_exit_ref"]
             and type(link.get("at_ns")) is int and link["at_ns"] >= result["navigation_reviewed_ns"],
             "same_arrival_fixed_window_required")
    record = window["original"]
    _require(_matches(record, query=None, last_hand_state="empty", arm_handoff_observed=True,
                      receiver_guard="handback_recorded", stage="independent_review")
             and record.get("status") in ("needs_independent_review", "manual_consistent")
             and len(window["children"]) == 2, "original_fixed_handback_required")
    for action, row in zip(("grasp", "place"), window["children"]):
        child = namespace + "." + action
        _require(_matches(row, call_id=child, invocation_ref=child + ".invoke", dispatched=True, completed=True)
                 and not row.get("stopped_before_first_write") and not row.get("write_refused"),
                 "original_grasp_and_place_required")
    _require(_matches(released, ref=window["ref"], source="guarded_station_window")
             and _matches(released.get("absence"), status="absence_observed")
             and type(released.get("recorded_ns")) is int and link["at_ns"] < released["recorded_ns"]
             and _matches(closed, window=window["window"], status="closed", release_sha256=digest(released)),
             "fixed_resources_not_released")
    _require(_matches(site, **_scope(result), parent=parent, window=window["window"], hand_state="empty",
                      standing_confirmed=True, independent_of_executor=True, pending=False, lease_owner=None)
             and _id(site.get("source_ref"))
             and site["source_ref"] not in {link["source_ref"], result["backend_exit_ref"]}
             and type(site.get("at_ns")) is int and site["at_ns"] > released["recorded_ns"]
             and _offline(site), "post_fixed_empty_stance_required")
    result.update(fixed_parent=deepcopy(parent), fixed_returned=True, handback_ns=site["at_ns"],
                  handback_ref=site["source_ref"], localization_recheck_required=True)


def review_handoff(plan, *, capture=None, handoff=None, inventory=None, backend_exit=None, returned=None):
    """Plan or review one explicit station goal. A move requires a new arrival.

    G1config does not echo the host request ID. The recorded field20 dispatch
    and controller link must establish it. The nested navigation report keeps
    its native request_id (host call) and transport_request_id unchanged.
    Supply stop events alone for a pre-adjustment stop review. Supply control
    events and a fresh inventory for view review, and backend_exit for fixed.
    """
    result = dict(status="paused", sent=False, retry_allowed=False, execution_authorized=False,
                  allows_motion=False, physical_result_verified=False, ready_for_fixed=False,
                  ready_for_navigation=False, stop_verified=False, fixed_returned=False)
    stage = "plan"
    try:
        _require(isinstance(plan, dict) and all(_id(plan.get(k)) for k in _IDS)
                 and plan["navigation_call_id"] != plan["operation_call_id"], "single_cup_call_scope_required")
        station = plan["station"]
        check_station(station)
        goal = station["goal"]
        _require(station["frame_id"] == FIELD20_FRAME and set(goal) == {"x", "y", "yaw"}
                 and all(map(_number, goal.values())) and abs(goal["yaw"]) <= pi, "invalid_single_cup_goal")
        ids = {k: plan[k] for k in _IDS}
        args = [str(goal[k]) for k in ("x", "y", "yaw")]
        result.update(**ids, station_id=station["station_id"], goal=deepcopy(goal), cwd="g1config",
                      argv=["bash", "run.sh", "nav", *args])
        if all(x is None for x in (capture, handoff, inventory, backend_exit, returned)):
            return dict(result, status="planned")
        stage = "navigation"
        _require(_matches(capture, **{k: ids[k] for k in _IDS if k != "operation_call_id"},
                          station_id=station["station_id"], args=args)
                 and capture.get("operation_call_id", ids["operation_call_id"]) == ids["operation_call_id"]
                 and capture.get("command", "nav") == "nav"
                 and capture.get("argv", result["argv"]) == result["argv"], "different_navigation_dispatch")
        nav = review_posnav(capture, handoff=handoff, inventory=inventory,
                            stations={station["station_id"]: station}, require_controller=True)
        result.update(navigation=nav, stop_verified=nav["stop_verified"])
        if nav["status"] != "confirmed":
            if (nav["stop_verified"] and nav["blocked_at"] == "handoff" and "control_events" not in handoff
                    and nav["standstill_ns"] <= capture["reviewed_ns"]
                    and all(x is None for x in (inventory, backend_exit, returned))
                    and not any(k in handoff for k in ("control_returned", "control_handoff_confirmed"))):
                return dict(result, status="stop_confirmed")
            return dict(result, reason=nav["reason"], blocked_at=nav["blocked_at"])
        result.update({k: nav[k] for k in _FRAME}, exposure_error_ns=nav.get("exposure_error_ns", 0),
                      navigation_reviewed_ns=capture["reviewed_ns"])
        if backend_exit is None and returned is None:
            return dict(result, status="arrival_review")
        stage = "backend_exit"
        _exit(result, capture, backend_exit)
        result.update(backend_exit_ref=backend_exit["source_ref"])
        if returned is None:
            return dict(result, status="ready_for_fixed", ready_for_fixed=True)
        stage = "fixed_return"
        _return(result, returned)
        return dict(result, status="ready_for_navigation", ready_for_navigation=True)
    except EvidenceError as exc:
        return dict(result, reason=str(exc), blocked_at=stage)
    except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError) as exc:
        return dict(result, reason="invalid_single_cup_evidence", blocked_at=stage, **review_fault(exc))
