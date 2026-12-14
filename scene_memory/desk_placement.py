"""Task 05 synthetic placement evidence in one registered desk-local frame.

The blue foot is a disk. Bounds are [xmin, ymin, xmax, ymax] in metres.
xy_error_m bounds radial error, clearance_m measures free space from the
cup exterior, and yaw is in radians. White pose agreement covers the two
observed endpoints only. No thresholds are inferred from the fixture.
"""
from math import dist, isfinite, pi, remainder, tau

from .action_evidence import iter_checked_events, settled_receipt
from .desk_reinspection import review_desk


def _number(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def _vector(value, length):
    return isinstance(value, list) and len(value) == length and all(_number(v) for v in value)


def _metric(row, frame):
    return (row.get("frame_id", frame) == frame and row.get("unit", "m") == "m"
            and row.get("angle_unit", "rad") == "rad")


def _configured(policy, reference, protected):
    if not isinstance(policy, dict):
        return False
    frame, white = policy.get("frame_id"), policy.get("white_start")
    if (not isinstance(frame, str) or not frame.strip() or not _metric(policy, frame)
            or not isinstance(white, dict) or not _metric(white, frame)
            or white.get("id") != protected or white.get("frame_ref") != reference
            or not _vector(white.get("xy_m"), 2) or not _number(white.get("yaw_rad"))
            or any(not _number(white.get(k)) or white[k] < 0 for k in ("xy_error_m", "yaw_error_rad"))
            or not _vector(policy.get("zone_bounds_m"), 4)):
        return False
    x0, y0, x1, y1 = policy["zone_bounds_m"]
    if not (x0 < x1 and y0 < y1):
        return False
    for field in ("blue_radius_m", "grasp_clearance_m", "white_translation_tolerance_m",
                  "white_yaw_tolerance_rad"):
        if not _number(policy.get(field)) or policy[field] < 0:
            return False
    if min(policy["blue_radius_m"], policy["grasp_clearance_m"]) == 0 or policy["white_yaw_tolerance_rad"] > pi:
        return False
    if policy.get("orientation_required") is False:
        return (policy.get("axisymmetric") is True and "target_yaw_rad" not in policy
                and "target_yaw_tolerance_rad" not in policy)
    return (policy.get("orientation_required", True) is True and _number(policy.get("target_yaw_rad"))
            and _number(policy.get("target_yaw_tolerance_rad"))
            and 0 <= policy["target_yaw_tolerance_rad"] <= pi)


def _margin(distance_inside, *errors):
    """True only if the entire uncertainty interval is inside the limit."""
    if not _number(distance_inside) or not all(_number(e) and e >= 0 for e in errors):
        return None
    bound = sum(errors)
    if distance_inside >= bound:
        return True
    if distance_inside < -bound:
        return False
    return None


def _yaw(cup, target, tolerance, initial_error=0.):
    angle = cup.get("yaw_rad")
    if _number(angle) and _number(target):
        delta = abs(remainder(remainder(angle, tau) - remainder(target, tau), tau))
        return _margin(tolerance - delta, cup.get("yaw_error_rad"), initial_error)
    return None


def _measures(policy, view, target, protected):
    white_start = policy["white_start"]
    checks = dict(footprint_in_zone=None, grasp_clearance=None, grasp_orientation=None,
                  white_position=None, white_orientation=None, stable=None, gripper_clear=None,
                  cable_absent=None)
    visible = view.get("full_zone_visible") is True
    if view.get("cable_in_zone") is True:
        checks["cable_absent"] = False
    elif visible and view.get("cable_in_zone") is False:
        checks["cable_absent"] = True
    cups = view.get("cups")
    if not isinstance(cups, list) or len(cups) != 2 or not all(isinstance(c, dict) for c in cups):
        return checks

    def find(item, color):
        return next((c for c in cups if c.get("id") == item and c.get("color") == color
                     and c.get("confirmed") is True and c.get("occluded", False) is False
                     and _metric(c, policy["frame_id"])), None)

    blue, white = find(target, "blue"), find(protected, "white")
    if white:
        if _vector(white.get("xy_m"), 2) and _vector(white_start.get("xy_m"), 2):
            shift = dist(white["xy_m"], white_start["xy_m"])
            checks["white_position"] = _margin(policy["white_translation_tolerance_m"] - shift,
                                               white.get("xy_error_m"), white_start.get("xy_error_m"))
        checks["white_orientation"] = _yaw(white, white_start.get("yaw_rad"),
                                           policy["white_yaw_tolerance_rad"], white_start.get("yaw_error_rad"))
    if blue:
        for field in ("stable", "gripper_clear"):
            if type(blue.get(field)) is bool:
                checks[field] = blue[field]
        if _vector(blue.get("xy_m"), 2):
            x, y = blue["xy_m"]
            x0, y0, x1, y1 = policy["zone_bounds_m"]
            margin = min(x - x0, x1 - x, y - y0, y1 - y) - policy["blue_radius_m"]
            checks["footprint_in_zone"] = _margin(margin, blue.get("xy_error_m"))
        if visible and _number(blue.get("clearance_m")) and blue["clearance_m"] >= 0:
            checks["grasp_clearance"] = _margin(blue["clearance_m"] - policy["grasp_clearance_m"],
                                               blue.get("clearance_error_m"))
        checks["grasp_orientation"] = (
            "not_applicable" if policy.get("orientation_required") is False else
            _yaw(blue, policy["target_yaw_rad"], policy["target_yaw_tolerance_rad"]))
    return checks


def review_placement(checkpoint, observations, events):
    """Review one place receipt followed by independent, same-action views."""
    result = review_desk(checkpoint, observations)
    target = result["candidate_id"]
    result.update(physical_result_verified=False, candidate_id=None, observation_request=None,
                  clear_for_placement=None, placement_call_id=None, placement_view_refs=[], checks={},
                  white_pose_scope="endpoints_only", white_motion="unknown")

    def finish(status, reason):
        return dict(result, status=status, reason=reason)

    if not target:
        return finish("blocked", "placement_without_clearance")
    events = iter_checked_events(checkpoint, observations, events)
    try:
        receipt = next(events)
    except (ValueError, StopIteration):
        return finish("paused", "invalid_placement_history")
    goal = checkpoint["pending"]["subgoal_id"]
    scope = dict(subgoal_id=goal, desk_id=result["desk_id"], zone_id=result["zone_id"])
    def matches(row):
        return all(row.get(k) == v for k, v in scope.items()) and row.get("assistance") is None

    if not matches(receipt):
        return finish("paused", "unmatched_placement_scope")
    if (receipt["event"] != "place" or receipt.get("item") != target
            or receipt["related_call_id"] != result["observation_evidence"][-1]["call_id"]):
        return finish("paused", "unmatched_placement_receipt")
    result["placement_call_id"] = receipt["call_id"]
    if not settled_receipt(receipt):
        return finish("paused", "check_original_placement_call")
    policy = checkpoint.get("placement_policy")
    white_ref = checkpoint["facts"]["white_cup_reference"]
    protected, = result["protected_object_ids"]
    moved = receipt.get("moved_object_ids", [target])
    if not isinstance(moved, list):
        return finish("paused", "invalid_movement_record")
    if protected in moved or receipt.get("protected_stationary") is False:
        result["white_motion"] = "movement_observed"
        return finish("blocked", "protected_cup_moved")
    if moved != [target]:
        return finish("paused", "unexpected_moved_objects")
    if not _configured(policy, white_ref, protected):
        return finish("paused", "missing_placement_policy_or_reference")
    last_seq = receipt["seq"]
    while True:
        try:
            view = next(events)
        except StopIteration:
            break
        except ValueError:
            return finish("paused", "invalid_placement_history")
        if (not matches(view) or view["event"] != "placement_view" or view["related_call_id"] != receipt["call_id"]
                or view.get("independent_of_executor") is not True or view.get("fresh_after_settle") is not True
                or view.get("frame_id") != policy["frame_id"] or not _metric(view, policy["frame_id"])):
            return finish("paused", "unmatched_placement_view")
        result["placement_view_refs"].append(view["frame_ref"])
        last_seq = view["seq"]
        cups = view.get("cups")
        if view.get("protected_stationary") is False or (isinstance(cups, list) and any(
                isinstance(c, dict) and c.get("id") == protected and c.get("moved_during_action") is True
                for c in cups)):
            result["white_motion"] = "movement_observed"
            return finish("blocked", "protected_cup_moved")
        # Endpoint agreement alone cannot establish what happened during the move.
        if view.get("protected_stationary") is True:
            result["white_motion"] = "reported_stationary"
        # No correction action occurred. A later good frame cannot erase a failure.
        result["checks"] = _measures(policy, view, target, protected)
        result["checks"]["white_stationary_during_move"] = (
            True if result["white_motion"] == "reported_stationary" else None)
        if any(result["checks"][key] is False for key in ("white_position", "white_orientation")):
            result["white_motion"] = "movement_observed"
            result["checks"]["white_stationary_during_move"] = False
        if False in result["checks"].values():
            return finish("blocked", "placement_constraints_violated")
    if not result["placement_view_refs"] or None in result["checks"].values():
        result["observation_request"] = dict(
            **scope, task_id=checkpoint["task_id"], scene_version=checkpoint["scene_version"],
            event="placement_view", related_call_id=receipt["call_id"], target_id=target,
            protected_object_ids=[protected], after_seq=last_seq,
            missing_checks=[key for key, value in result["checks"].items() if value is None],
            frame_id=policy["frame_id"], allows_motion=False)
        return finish("needs_observation", "placement_evidence_incomplete")
    result["verified_subgoal_ids"].append(goal)
    return finish("effect_verified", "synthetic_placement_verified")
