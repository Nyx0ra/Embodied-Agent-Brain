"""02-A: one sample cup and one local cup. No model, I/O or actuator.

The two station identities, user-oriented slot centres and table occupancy
reviews are host observations. Neither the instruction nor the controller
supplies a destination label. The original two-cup rule is unchanged.
"""
from math import dist
import re

from .action_evidence import _id, EvidenceError, require_evidence as _require, review_fault
from .desk_placement import _number, _vector
from .topagent_effect import _external
from .v6_log import _matches, digest

INSTRUCTION = "参考样板桌，用目标桌上的杯子布置一个同侧杯位，保留样板。"
SLOTS = ("left", "center", "right")
CLOSED = dict(sent=False, execution_authorized=False, allows_motion=False,
              retry_allowed=False, physical_result_verified=False)


def _slot(layout, data):
    """The centres are in participant order, including for mirrored cameras."""
    _require(_external(layout) and _matches(layout, identity_verified=True, direction_verified=True,
             full_surface=True, empty_cup=True, upright=True, stable=True, on_table=True,
             independent_of_executor=True, **{k: data[k] for k in (
                 "run_id", "task_id", "observation_call_id", "image_sha256", "clock_id",
                 "exposure_ns", "robot_station", "map_version")})
             and all(_id(layout.get(k)) for k in ("instance_id", "table_ref", "direction_ref", "review_ref"))
             and type(layout["table_id"]) is int and layout["table_id"] >= 0
             and _external(data) and _matches(data, timestamp_source="exposure", image_size=[640, 480])
             and all(_id(data.get(k)) for k in ("run_id", "task_id", "observation_call_id", "clock_id",
                                                 "robot_station", "map_version"))
             and type(data["exposure_ns"]) is int and data["exposure_ns"] > 0
             and re.fullmatch("[0-9a-f]{64}", data["image_sha256"]), "independent_table_review_required")
    cups = [(key, v) for key, v in data["objects"].items() if v["noun"] == "cup"]
    _require(len(cups) == 1, "unique_cup_required")
    oid, obj = cups[0]
    _require(_external(obj) and _id(oid) and layout["object_id"] == oid
             and obj.get("instance_id", layout["instance_id"]) == layout["instance_id"]
             and obj.get("visible", True) is True and not any(obj.get(k) for k in
                 ("occluded", "clipped", "truncated", "inside", "held_by"))
             and obj.get("placement_status", "direct") == "direct", "current_cup_required")
    box, centers, tol = obj["bbox_xyxy"], layout["slot_centers_px"], layout["radius_px"]
    _require(_vector(box, 4) and 0 < box[0] < box[2] < 640 and 0 < box[1] < box[3] < 480
             and _number(tol) and tol > 0 and isinstance(centers, list) and len(centers) == 3
             and all(_vector(c, 2) and tol < c[0] < 640-tol and tol < c[1] < 480-tol for c in centers)
             and all(dist(c, p) > 2*tol for i, c in enumerate(centers) for p in centers[:i])
             and dist(centers[0], centers[2]) > max(dist(centers[1], c) for c in centers),
             "ambiguous_slot_centers")
    foot = [(box[0]+box[2])/2, box[3]]
    matches = [slot for slot, pos in zip(SLOTS, centers) if dist(pos, foot) <= tol]
    _require(len(matches) == 1, "cup_outside_slots")
    empty = layout["empty_slots"]
    _require(isinstance(empty, list) and len(empty) == 2 and set(empty) == set(SLOTS) - {matches[0]},
             "conflicting_occupancy_review")
    return matches[0]


def remember(sample, scope):
    layout, data = sample["layout"], sample["inventory"]
    _require(_matches(data, **scope), "foreign_sample")
    side = _slot(layout, data)
    _require(side != "center", "lateral_sample_required")
    return dict(side=side, reference_sha256=digest(sample),
                **{k: layout[k] for k in ("table_ref", "table_id", "instance_id", "robot_station",
                   "review_ref", "clock_id", "exposure_ns", "map_version", "image_sha256")})


def navigation_plan(sample, candidate, *, run_id, task_id, navigation_call_id, request_id,
                    operation_call_id, transform_version, station_id,
                    position_tolerance_m, yaw_tolerance_rad):
    from .single_cup_handoff import station_for_goal

    memory = remember(sample, dict(run_id=run_id, task_id=task_id))
    _require(_matches(candidate, status="candidate", map_version=memory["map_version"],
                      execution_authorized=False, sent=False)
             and candidate["table_id"] != memory["table_id"]
             and candidate["table_ref"] != memory["table_ref"] and station_id != memory["robot_station"],
             "different_registered_table_required")
    from .posnav_review import FIELD20_FRAME
    _require(candidate.get("frame_id") == FIELD20_FRAME or (
        candidate.get("frame_id") == "map" and _matches(candidate.get("registration"),
            transform_version=transform_version, source_frame="map", target_frame=FIELD20_FRAME,
            map_version=candidate["map_version"], grid_sha256=candidate["grid_sha256"],
            identity_verified=True) and _id(candidate["registration"].get("source_ref"))),
        "explicit_field20_map_registration_required")
    station = station_for_goal(candidate["selected_goal"], station_id=station_id,
                               map_version=candidate["map_version"],
                               position_tolerance_m=position_tolerance_m, yaw_tolerance_rad=yaw_tolerance_rad)
    return dict(run_id=run_id, task_id=task_id, navigation_call_id=navigation_call_id,
                request_id=request_id, operation_call_id=operation_call_id,
                transform_version=transform_version, station=station)


def _compare(memory, layout, data, candidate, plan):
    _require(_matches(data, run_id=plan["run_id"], task_id=plan["task_id"],
                      robot_station=plan["station"]["station_id"], map_version=memory["map_version"],
                      clock_id=memory["clock_id"])
             and data["exposure_ns"] > memory["exposure_ns"]
             and data["image_sha256"] != memory["image_sha256"]
             and _matches(layout, table_ref=candidate["table_ref"], table_id=candidate["table_id"])
             and layout["review_ref"] != memory["review_ref"] and layout["instance_id"] != memory["instance_id"],
             "sample_or_station_conflict")
    return _slot(layout, data)


def review_opening(*, sample, candidate, plan, arrival=None, layout=None, envelope=None,
                   adjustment=None, previous_move=None, unresolved=None):
    """Replay host-owned evidence; interrupted calls always take precedence."""
    from .single_cup_handoff import review_handoff
    from .single_cup_move import approach, review_move_reply

    result = dict(CLOSED, story="02-A", status="paused")
    if unresolved is not None:
        return dict(result, status="query_original_only", original=unresolved)
    try:
        scope = {k: plan[k] for k in ("run_id", "task_id")}
        memory = remember(sample, scope)
        result.update(memory=memory, **scope)
        station = plan["station"]
        expected = navigation_plan(sample, candidate, **{k:v for k,v in plan.items() if k != "station"},
                                   **{k:station[k] for k in ("station_id","position_tolerance_m","yaw_tolerance_rad")})
        _require(digest(expected) == digest(plan), "different_selected_station")
        result["plan_sha256"] = digest(plan)
        if previous_move is not None:
            move = review_move_reply(previous_move["advice"], previous_move["reply"])
            if move["status"] != "new_arrival_required":
                return dict(result, status=move["status"])
            old = previous_move["advice"]
            _require(_matches(old, **scope, memory=memory, status="review_adjustment")
                     and old["plan_sha256"] != result["plan_sha256"]
                     and old["target_table_ref"] == candidate["table_ref"]
                     and old["operation_call_id"] == plan["operation_call_id"]
                     and _matches(previous_move, advice_sha256=digest(old), clock_id=memory["clock_id"])
                     and _id(previous_move["movement_call_id"]) and _id(previous_move["source_ref"])
                     and plan["navigation_call_id"] != old["navigation_call_id"]
                     and plan["request_id"] != old["request_id"] and arrival is not None
                     and type(previous_move["ended_ns"]) is int
                     and old["exposure_ns"] < previous_move["ended_ns"] < arrival["capture"]["started_ns"],
                     "new_arrival_required")
        _require(arrival is None or isinstance(arrival, dict) and arrival and "returned" not in arrival,
                 "use_separate_fixed_return")
        handoff = review_handoff(plan, **(arrival or {}))
        result["handoff"] = handoff
        if handoff["status"] not in ("arrival_review", "ready_for_fixed"):
            return dict(result, status=handoff["status"], reason=handoff.get("reason"))
        data = arrival["inventory"]
        _require(memory["exposure_ns"] < arrival["capture"]["started_ns"], "sample_after_departure")
        _require(candidate["goal_inflation_cells"] == handoff["navigation"]["goal_inflation_cells"],
                 "different_endpoint_inflation")
        _require(layout is not None, "destination_layout_required")
        src = _compare(memory, layout, data, candidate, plan)
        if previous_move is not None:
            prior = old["handoff"]
            _require(old["instance_id"] == layout["instance_id"]
                     and prior["image_sha256"] != data["image_sha256"]
                     and prior["observation_call_id"] != data["observation_call_id"]
                     and any(prior["navigation"][k] != handoff["navigation"][k]
                             for k in ("controller_session", "controller_run")),
                     "reused_pre_adjustment_observation")
        dst = memory["side"]
        result.update(source=src, destination=dst, observation_sha256=digest(layout),
                      target_table_ref=layout["table_ref"],
                      exposure_ns=data["exposure_ns"], instance_id=layout["instance_id"],
                      operation_call_id=plan["operation_call_id"], navigation_call_id=plan["navigation_call_id"],
                      request_id=plan["request_id"])
        if src == dst:
            return dict(result, status="already_aligned", requires_final_review=True)
        _require(src == "center", "opposite_side_outside_single_step")
        view = approach(data, object_id=layout["object_id"], navigation=handoff["navigation"],
                        envelope=envelope, context=adjustment, adjusted=previous_move is not None)
        result["range_check"] = view
        if view["status"] == "review_adjustment":
            return dict(result, **view)
        if view["status"] != "host_review":
            return dict(result, status=view["status"], reason=view["reason"])
        if handoff["status"] != "ready_for_fixed":
            return dict(result, status="await_navigation_exit")
        _require(_matches(layout, path_clear=True, reach_verified=True) and layout["hand"] in ("left", "right")
                 and dst in layout["empty_slots"] and set(layout["empty_slots"]) == {"left","right"},
                 "free_reachable_slot_required")
        from .single_cup_station import within_work_area
        area = layout.get("work_area")
        _require(_matches(area, hand=layout["hand"], table_ref=layout["table_ref"],
                          image_sha256=data["image_sha256"], calibration_ref=envelope["calibration_ref"],
                          slot_centers_px=layout["slot_centers_px"])
                 and _id(area.get("measurement_ref")) and candidate.get("work_hand", layout["hand"]) == layout["hand"]
                 and candidate.get("work_profile_ref", area["profile_ref"]) == area["profile_ref"],
                 "current_arm_and_table_measurement_required")
        if not within_work_area(area, area["body_xy_m"], (1, SLOTS.index(dst))):
            return dict(result, status="reselect_station", reason="outside_measured_work_area")
        return dict(result, status="review_fixed_transfer", skill="fixed_transfer",
                    target_px=layout["slot_centers_px"][SLOTS.index(dst)], hand=layout["hand"],
                    source_bbox=data["objects"][layout["object_id"]]["bbox_xyxy"])
    except EvidenceError as exc:
        return dict(result, status="paused", reason=str(exc))
    except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as exc:
        return dict(result, status="paused", reason="invalid_opening_record", **review_fault(exc))
