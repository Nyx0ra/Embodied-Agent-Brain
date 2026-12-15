"""Task 05 checks for V6 observations already linked to their action by the host.

Geometry uses the desk-local frame in the facts, separate from the host's
image identifier. The two clearance measurements start at the cup exterior:
the intended placement before the action and the observed position after it.
"""

from .desk_placement import _configured, _margin, _measures, _metric, _number


_COMMON = ("frame_id", "unit", "angle_unit", "fresh_after_settle", "full_zone_visible",
           "cable_in_zone", "cups")
_FIELDS = {
    "observe": _COMMON + ("box_call_id", "receiver_accepted", "returned_to_desk", "settled_at_desk",
                          "clearance_m", "clearance_error_m"),
    "verify_effect": _COMMON + ("independent_of_executor", "protected_stationary", "moved_object_ids"),
}


def fields(goal, kind) -> tuple[str, ...]:
    return _FIELDS.get(kind, ()) if goal == "stage" else ()


def _named(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _request(event, goal, skill, call_id):
    req = event.get("request")
    if (event.get("event") == "request" and event.get("subgoal") == goal and isinstance(req, dict)
            and req.get("kind") == "skill_preview" and req.get("skill") == skill
            and req.get("call_id") == call_id and _named(req.get("call_id"))):
        return req
    return None


def _action_input(state, goal, skill, call_id):
    """Find the accepted input observation preceding this preview's request."""
    log = state.get("log", [])
    for index, event in enumerate(log):
        req = _request(event, goal, skill, call_id)
        if req is None or not _named(event.get("input_frame")):
            continue
        for prior in reversed(log[:index]):
            if (prior.get("event") == "observation" and prior.get("subgoal") == goal
                    and prior.get("scene_version") == req.get("scene_version")
                    and prior.get("frame_id") == event["input_frame"]
                    and prior.get("after_call") == req.get("after_call")
                    and isinstance(prior.get("observed"), dict)):
                return prior["frame_id"], prior["observed"]
        break
    return None, {}


def _shelf_reference(state):
    verified = state.get("actions_verified", ())
    for event in state.get("log", []):
        req = event.get("request")
        if not isinstance(req, dict) or req.get("call_id") not in verified:
            continue
        if _request(event, "shelf", "shelve_bowl", req["call_id"]) is not None:
            frame, original = _action_input(state, "shelf", "shelve_bowl", req["call_id"])
            if original.get("white_bound") is True and _named(original.get("original_id")):
                return frame, original["original_id"]
            break
    return None, None


def _cup_pair(facts, protected, frame, target=None):
    cups = facts.get("cups")
    if not isinstance(cups, list):
        return None, None, "missing_cup_pair"
    known = [cup for cup in cups if isinstance(cup, dict) and _named(cup.get("id"))
             and cup.get("confirmed") is True and cup.get("occluded", False) is False]
    whites = [cup for cup in known if cup.get("color") == "white"]
    blues = [cup for cup in known if cup.get("color") == "blue"]
    if (len({cup["id"] for cup in known}) != len(known)
            or any(cup["id"] != protected for cup in whites)
            or any(cup["id"] == protected or (target is not None and cup["id"] != target) for cup in blues)):
        return False, None, "cup_identity_conflict"
    if len(cups) != 2 or len(whites) != 1 or len(blues) != 1:
        return None, None, "missing_cup_pair"
    blue = blues[0]["id"]
    if not all(_metric(cup, frame) for cup in (whites[0], blues[0])):
        return False, None, "wrong_cup_coordinate_frame"
    return True, blue, "cup_pair_confirmed"


def box_conflict(state, facts):
    """Contradictory return evidence is actionable even without a calibrated desk."""
    call = state.get("after_call")
    if _named(call) and _named(facts.get("box_call_id")) and facts["box_call_id"] != call:
        return "wrong_box_call"
    if any(facts.get(key) is False for key in _RETURN):
        return "desk_return_conflict"
    return None


_RETURN = ("receiver_accepted", "returned_to_desk", "settled_at_desk")


def _ready_after_box(state, facts):
    call = state.get("after_call")
    if (not _named(call) or facts.get("box_call_id") != call
            or "box" not in state.get("done", ()) or call not in state.get("actions_verified", ())
            or not any(_request(event, "box", "move_box", call) for event in state.get("log", []))
            or not all(facts.get(key) is True for key in _RETURN)):
        return None, "missing_box_return_evidence"
    return True, "box_return_confirmed"


def _white_motion_conflict(facts, protected):
    moved, cups = facts.get("moved_object_ids"), facts.get("cups")
    return (facts.get("protected_stationary") is False
            or (isinstance(moved, list) and protected in moved)
            or (isinstance(cups, list) and any(
                isinstance(cup, dict) and cup.get("id") == protected
                and cup.get("moved_during_action") is True for cup in cups)))


def _measure(kind, policy, facts, target, protected):
    measured = _measures(policy, facts, target, protected)
    if kind == "observe":
        clearance = facts.get("clearance_m")
        margin = (_margin(clearance - policy["grasp_clearance_m"], facts.get("clearance_error_m"))
                  if _number(clearance) and clearance >= 0 and facts.get("full_zone_visible") is True else None)
        measured = {key: measured[key] for key in ("white_position", "white_orientation")}
        measured["grasp_clearance"] = margin
    if any(value is False for value in measured.values()):
        return False, "placement_measurement_conflict"
    if any(value is None for value in measured.values()):
        return None, "missing_placement_measurements"
    return True, "placement_measurements_confirmed"


def check(goal, kind, state, facts) -> tuple[bool | None, str]:
    """Return True for corroborated evidence, False for conflict, or None for gaps."""
    if not fields(goal, kind):
        return True, "not_applicable"
    if not isinstance(facts, dict):
        return None, "missing_stage_facts"

    setup = state.get("guard_config", {})
    policy = setup.get("placement_policy") if isinstance(setup, dict) else None
    reference, protected = _shelf_reference(state)
    current = facts.get("current_id")
    before_stage = kind == "observe"
    if (facts.get("cable_in_zone") is True
            or (before_stage and facts.get("center") in ("cable", "occupied"))):
        return False, "desk_zone_obstructed"
    if (facts.get("white_unchanged") is False or (protected and _named(current) and current != protected)
            or (not before_stage and protected and _white_motion_conflict(facts, protected))):
        return False, "protected_cup_conflict"
    if before_stage and any(facts.get(key) is False for key in ("blue_bound", "white_bound")):
        return False, "cup_identity_conflict"
    if before_stage and (conflict := box_conflict(state, facts)):
        return False, conflict

    white_start = policy.get("white_start") if isinstance(policy, dict) else None
    if protected and isinstance(white_start, dict) and any(
            _named(white_start.get(key)) and white_start[key] != bound
            for key, bound in (("id", protected), ("frame_ref", reference))):
        return False, "wrong_white_cup_reference"
    if not protected or not _configured(policy, reference, protected):
        return None, "missing_bound_placement_policy"
    frame = policy["frame_id"]
    if not _metric(facts, frame):
        return False, "wrong_desk_coordinate_frame"
    if facts.get("fresh_after_settle") is not True or facts.get("frame_id") != frame:
        return None, "missing_fresh_desk_view"

    prior, target = (True, "stage_input_confirmed"), None
    if before_stage:
        prior = _ready_after_box(state, facts)
    else:
        _, action_input = _action_input(state, "stage", "stage_blue", state.get("after_call"))
        bound, target, _ = _cup_pair(action_input, protected, frame)
        if bound is not True:
            prior = None, "missing_blue_cup_at_preview"

    pair, blue, identity_reason = _cup_pair(facts, protected, frame, target)
    measured = (_measure(kind, policy, facts, blue, protected) if pair is True
                else (None, "missing_measurement_identity"))
    for verdict, reason in (prior, (pair, identity_reason), measured):
        if verdict is False:
            return verdict, reason
    if not before_stage and "moved_object_ids" in facts:
        moved = facts["moved_object_ids"]
        if not isinstance(moved, list) or not all(_named(item) for item in moved):
            return None, "invalid_movement_record"
        if target is not None and moved != [target]:
            return False, "unexpected_moved_objects"
    if not before_stage and (facts.get("protected_stationary") is not True
                             or facts.get("independent_of_executor") is not True):
        return None, "missing_independent_stationarity_evidence"
    if facts.get("full_zone_visible") is not True or facts.get("cable_in_zone") is not False:
        return None, "missing_full_zone_view"
    if current != protected or facts.get("white_unchanged") is not True:
        return None, "missing_white_cup_confirmation"
    if before_stage and (facts.get("center") != "free"
                         or not all(facts.get(key) is True for key in ("blue_bound", "white_bound"))):
        return None, "missing_stage_prerequisites"
    for verdict, reason in (prior, (pair, identity_reason), measured):
        if verdict is None:
            return verdict, reason
    return True, "stage_evidence_confirmed"
