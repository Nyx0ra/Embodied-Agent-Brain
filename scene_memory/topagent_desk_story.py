"""Task 05 decisions over TopAgent's scoped observations, with shared 03 box checks."""

import re

from .action_evidence import _id
from .box_landing import _HOLD, _LANDING, _PHASES, _hold_covers_landing, _order
from .desk_placement import _configured, _metric
from .desk_reinspection import _view
from .topagent_memory import reviewed_identity
from .topagent_protection import matches_protected_action
from .v6_cleanup_guard import _flags
from .v6_log import _matches
from .v6_stage_guard import _cup_pair, _measure, _white_motion_conflict


_OK = (True, "box_evidence_confirmed")
_BOX_SCOPE = ("box_id", "mat_id", "desk_id", "zone_id")


def _fact(row, key):
    value = row.get("facts", {}).get(key)
    return value if isinstance(value, dict) else {}


def _object(row, oid, noun, color=None):
    obj = row["data"]["objects"].get(oid)
    return (isinstance(obj, dict) and obj.get("noun", obj.get("label")) == noun
            and obj.get("visible", True) is True and obj.get("occluded", False) is False
            and (color is None or obj.get("color") == color))


def _span(value):
    return (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)
            and 0 <= value[0] <= value[1])


def _box_before(row, box, require_pedal):
    contents = row["data"].get("relation_review", {}).get("boxes", {}).get(box["box_object_id"])
    relation = row["data"].get("relation_evidence_sha256")
    if contents in ("occupied", "conflict") or row["data"]["objects"][box["box_object_id"]].get("has_items") is True:
        return False, "box_contents_occupied_or_conflicting"
    if contents != "free" or not isinstance(relation, str) or not re.fullmatch("[0-9a-f]{64}", relation):
        return None, "box_contents_not_confirmed_empty"
    mat = box.get("mat", {})
    if not _id(mat.get("source_ref")) or mat.get("source_ref") == row["data"]["evidence_ref"]:
        return None, "mat_occupancy_source_required"
    if mat.get("occupancy") in ("occupied", "conflict") or row["data"]["objects"][box["mat_object_id"]].get("free") is False:
        return False, "mat_occupied_or_conflicting"
    if mat.get("occupancy") != "free" or mat.get("fully_visible") is not True:
        return None, "mat_free_not_observed"
    return _flags(mat, "fits", *(["pedal_clear"] if require_pedal else []))


def _box_landing(before, row, box, require_pedal):
    old = _fact(before, "box")
    action = row.get("action") or {}
    if (action.get("skill") != "move_box" or not _matches(action.get("args"), **box_bindings(before))
            or not _matches(box, **{key: old.get(key) for key in (*_BOX_SCOPE, "desk_station_id")})):
        return False, "box_action_binding_conflict"
    if box["source_ref"] in (old["source_ref"], old["mat"]["source_ref"], before["data"]["evidence_ref"]):
        return None, "new_box_landing_review_required"
    checks = _flags(box, "box_off_table", "released", "withdrawn", "stable", "inside_mat",
                    *(["pedal_clear"] if require_pedal else []))
    if checks[0] is False:
        return checks
    control = action["control"]
    data = row["data"]
    scope = dict(run_id=data["run_id"], task_id=data["task_id"], action_id=action["call_id"],
                 box_id=box["box_id"], mat_id=box["mat_id"],
                 before=row["action"].get("preaction_observation_id", before["observation_id"]),
                 after=row["observation_id"], clock_id=control["clock_id"], method="independent_observation")
    seen = {box.get("source_ref"), old.get("source_ref"), old.get("mat", {}).get("source_ref"),
            before["data"]["evidence_ref"], data["evidence_ref"]}
    times = {}
    events = box.get("events", [])
    if not isinstance(events, list):
        return None, "box_process_records_required"
    for event in events:
        if not isinstance(event, dict):
            return None, "invalid_box_process_record"
        kind, source, span = (event.get(k) for k in ("kind", "source_ref", "interval_ns"))
        if (kind not in _PHASES or kind in times or not _id(source) or source in seen
                or not _matches(event, **scope) or not _span(span)
                or not control["operation_start_ns"] < span[0] <= span[1] < control["execution_ended_ns"]):
            return None, "unlinked_or_invalid_box_process_record"
        times[kind] = span
        seen.add(source)
    order = _order(times, _LANDING)
    if order is False:
        return False, "box_landing_phase_order_conflict"
    if order is None or _HOLD not in times:
        return None, "box_landing_process_incomplete"
    if not _hold_covers_landing(times, times[_HOLD]):
        return False, "two_hand_hold_does_not_cover_landing"
    if before["station_id"] != row["station_id"]:
        nav = row.get("navigation") or {}
        if (not _matches(nav, clock_id=control["clock_id"], from_station=before["station_id"],
                         station_id=row["station_id"]) or type(nav.get("arrived_ns")) is not int
                or type(nav.get("standstill_ns")) is not int):
            return None, "box_arrival_and_stop_required"
        if not times["lift"][1] < nav["arrived_ns"] <= nav["standstill_ns"] < times["contact"][0]:
            return False, "box_arrival_outside_hold_before_contact"
    return _OK if checks[0] is True else checks


def box_bindings(row):
    """Local action arguments from a frame whose independent box check passed."""
    box = _fact(row, "box")
    return {key: box.get(key.replace("_id", "_object_id")) for key in ("box_id", "mat_id")}


def box_check(row, *, before=None, require_pedal=False):
    """Validate pre-lift evidence or the same box's landing. Shared by 03 and 05."""
    try:
        box = _fact(row, "box")
        if not all(_id(box.get(k)) for k in (*_BOX_SCOPE, "source_ref", "desk_station_id")):
            return None, "box_mat_and_desk_identity_required"
        if len({box[k] for k in _BOX_SCOPE}) != len(_BOX_SCOPE):
            return False, "box_mat_and_desk_identity_conflict"
        if (not _object(row, box.get("box_object_id"), "box") or not _object(row, box.get("mat_object_id"), "mat")):
            return None, "current_box_and_mat_observation_required"
        if before is None:
            if row.get("action") is not None or row.get("station_id") != box["desk_station_id"]:
                return None, "new_box_and_mat_pre_action_observation_required"
            return _box_before(row, box, require_pedal)
        prior = box_check(before, require_pedal=require_pedal)
        if prior[0] is not True:
            return None, prior[1]
        return _box_landing(before, row, box, require_pedal)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None, "invalid_box_evidence"


def review_box_return(landing, row, *, navigation=None):
    """Check a new world image of the original desk and box occlusion area."""
    try:
        box, desk = _fact(landing, "box"), _fact(row, "desk")
        if (row.get("action") is not None or not _id(desk.get("source_ref"))
                or desk["source_ref"] == box.get("source_ref")):
            return None, "fresh_desk_observation_required"
        original = dict(desk_id=box["desk_id"], zone_id=box["zone_id"], previously_occluded_by=box["box_id"],
                        box_call_id=landing["action"]["call_id"])
        if not all(_id(desk.get(k)) for k in original):
            return None, "original_occlusion_zone_required"
        if not _matches(desk, **original):
            return False, "returned_desk_or_occlusion_zone_conflict"
        nav = row.get("navigation") or navigation
        data = row["data"]
        if not _matches(nav, station_id=box["desk_station_id"], desk_id=box["desk_id"], **{
                k: data[k] for k in ("run_id", "task_id", "map_version", "clock_id")}):
            return None, "same_desk_navigation_and_stop_required"
        if not _id(nav.get("navigation_call_id")) or nav["navigation_call_id"] == original["box_call_id"]:
            return None, "independent_desk_navigation_required"
        if (row.get("station_id") != box["desk_station_id"] or row["seq"] <= landing["seq"]
                or data["clock_id"] != landing["data"]["clock_id"]
                or not landing["data"]["exposure_ns"] < nav["arrived_ns"] <= nav["standstill_ns"] < data["exposure_ns"]):
            return None, "post_stop_desk_exposure_required"
        return True, "same_desk_return_confirmed"
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None, "invalid_desk_return_evidence"


def _cups(row, desk):
    known = {}
    for cup in desk.get("cups", []):
        color, oid = cup.get("color"), cup.get("object_id")
        if (color not in ("blue", "white") or color in known or not reviewed_identity(row["data"], cup, key="id")
                or cup.get("confirmed") is not True or cup.get("occluded", False) is not False
                or not _object(row, oid, "cup", color)):
            return {}
        known[color] = cup
    if len(known) != 2 or known["white"]["id"] == known["blue"]["id"]:
        return {}
    return known


def _opening(row):
    desk = _fact(row, "desk")
    cups = _cups(row, desk)
    if (not cups or row.get("action") is not None or not all(_id(desk.get(k)) for k in (
            "desk_id", "zone_id", "previously_occluded_by", "source_ref"))
            or any(cup.get("position") != "right" for cup in cups.values())):
        return None
    white = dict(cups["white"], frame_ref=row["observation_id"])
    policy = dict(_fact(row, "placement_policy"), white_start=white)
    return dict(row=row, desk=desk, blue=cups["blue"]["id"], white=white["id"], policy=policy,
                white_object=white["object_id"])


def _shelf_bindings(row):
    shelf = _fact(row, "shelf")
    bowl, rack = (shelf.get(k) for k in ("bowl_id", "rack_id"))
    if _object(row, bowl, "bowl") and _object(row, rack, "rack"):
        return dict(bowl_id=bowl, rack_id=rack, layer=2)
    return None


def _white_stays(opening, row, desk):
    record = desk.get("white_history")
    start = opening["row"]
    data = row["data"]
    fields = dict(item_id=opening["white"], before=start["observation_id"], after=row["observation_id"],
                  independent_of_executor=True, verified=True, continuous=True, identity_verified=True,
                  run_id=data["run_id"], task_id=data["task_id"], clock_id=data["clock_id"])
    if not _matches(record, **fields) or not _id(record.get("source_ref")) or record["source_ref"] == desk["source_ref"]:
        return None
    span = record.get("interval_ns")
    if (not _span(span) or data["clock_id"] != start["data"]["clock_id"]
            or not span[0] <= start["data"]["exposure_ns"] <= data["exposure_ns"] <= span[1]):
        return None
    moving = record.get("motion_detected")
    return not moving if type(moving) is bool else None


def _stage(opening, row, *, before=None):
    desk = _fact(row, "desk")
    policy, white, blue = (opening[k] for k in ("policy", "white", "blue"))
    if not _id(desk.get("source_ref")) or not _matches(desk, **{
            k: opening["desk"][k] for k in ("desk_id", "zone_id", "previously_occluded_by")}):
        return None, "current_original_desk_view_required", None
    unchanged = _white_stays(opening, row, desk)
    if unchanged is False or _white_motion_conflict(desk, white):
        return False, "protected_white_cup_moved", None
    if desk.get("cable_in_zone") is True:
        return False, "cable_in_zone", None
    if not _configured(policy, opening["row"]["observation_id"], white) or not _metric(desk, policy["frame_id"]):
        return None, "calibrated_desk_policy_required", None
    cups = _cups(row, desk)
    pair, _, reason = _cup_pair(desk, white, policy["frame_id"], blue)
    if not cups or pair is not True:
        return pair if cups else None, reason, None
    if not _object(row, desk.get("table_object_id"), "table"):
        return None, "current_brown_desk_identity_required", None
    measured, reason = _measure("observe" if before is None else "verify_effect", policy, desk, blue, white)
    if measured is False:
        return False, reason, None
    if before is None:
        roles = {"白杯": white, "蓝杯": blue}
        reviewed = dict(desk, cups=[dict(c, unchanged_from=opening["row"]["observation_id"] if unchanged else None)
                                    for c in cups.values()])
        state, reason = _view(reviewed, roles, opening["row"]["observation_id"])
        if state != "candidate":
            return False if state == "blocked" else None, reason, None
    if unchanged is not True:
        return None, "continuous_white_cup_history_required", None
    if measured is not True:
        return None, "missing_placement_measurements", None
    if before is None:
        bindings = dict(cup_id=cups["blue"]["object_id"], table_id=desk["table_object_id"])
        return True, "blue_cup_ready_for_review", bindings
    prior, reason, bindings = _stage(opening, before)
    if prior is not True:
        return None, reason, None
    legacy_ref = _cups(before, _fact(before, "desk"))["white"]["object_id"]
    if not matches_protected_action(row["action"]["args"], bindings, legacy_protected_id=legacy_ref):
        return False, "blue_cup_action_binding_conflict", None
    if not _matches(desk, box_call_id=_fact(before, "desk")["box_call_id"]):
        return None, "blue_effect_missing_verified_box_context", None
    moved = desk.get("moved_object_ids")
    if desk.get("independent_of_executor") is not True or not isinstance(moved, list) or not all(map(_id, moved)):
        return None, "independent_blue_cup_motion_required", None
    if moved != [blue]:
        return False, "unexpected_objects_moved_during_blue_placement", None
    return True, "blue_cup_placement_confirmed", None


def review_desk(rows):
    """Read the current 05 history and propose at most one next decision."""
    confirmed = []
    memo = {}

    def result(decision, reason, **extra):
        return dict(decision=decision, reason=reason, confirmed=confirmed, **memo, **extra)

    def pending(status, reason, *, action=False):
        if status is False:
            return result("pause", reason, **({"failure": True} if action else {}))
        return result("observe", reason, missing=[reason])

    try:
        if not rows:
            return pending(None, "desk_opening_observation_required")
        actions = [(i, r) for i, r in enumerate(rows) if r.get("action") is not None]
        shelf_passed = bool(actions) and _matches(actions[0][1]["action"], skill="shelve_bowl", verified=True,
                                                  reason="independent_fixed_view_shelf_review")
        if shelf_passed:
            confirmed.append(actions[0][1]["action"]["call_id"])
        opening_end = actions[0][0] if actions else len(rows)
        start = next((opening for r in rows[:opening_end] if r.get("stage") == "desk_opening"
                      and (opening := _opening(r))), None)
        if start is None:
            return pending(None, "opening_white_cup_and_occluder_reference_required")
        opening_id = start["row"]["observation_id"]
        links = {opening_id: start["white_object"]}
        memo.update(protected=start["white"], white_reference=opening_id,
                    protection=dict(instance_id=start["white"], color="white", observations=links))
        if not actions:
            bindings = _shelf_bindings(rows[-1])
            if bindings is None:
                return pending(None, "shelf_bowl_and_rack_binding_required")
            return result("review_action", "review_bowl_shelf_preflight", next_skill="shelve_bowl", bindings=bindings)
        if not shelf_passed:
            return pending(None, "independent_shelf_review_required")
        shelf_input = _shelf_bindings(rows[opening_end - 1])
        if shelf_input is None or not _matches(actions[0][1]["action"]["args"], **shelf_input):
            return result("pause", "shelf_action_does_not_match_pre_action_binding")
        memo["bowl_location"] = "shelf_layer_2"
        box_scope = dict(box_id=start["desk"]["previously_occluded_by"], desk_id=start["desk"]["desk_id"],
                         zone_id=start["desk"]["zone_id"], desk_station_id=start["row"]["station_id"])

        if len(actions) == 1:
            before = rows[-1]
            box = _fact(before, "box")
            if before.get("action") is not None:
                return pending(None, "new_box_and_mat_observation_required")
            if not _matches(box, **box_scope):
                return pending(None, "original_desk_box_mat_binding_required")
            status, reason = box_check(before)
            if status is not True:
                return pending(status, reason)
            return result("review_action", "empty_box_and_mat_ready", next_skill="move_box",
                          target=box["box_id"], bindings=box_bindings(before), mat_free=True)

        box_index, landing = actions[1]
        before = rows[box_index - 1]
        if not _matches(_fact(before, "box"), **box_scope):
            return pending(None, "original_desk_box_mat_binding_required")
        status, reason = box_check(landing, before=before)
        if status is not True:
            return pending(status, reason, action=len(actions) == 2)
        confirmed.append(landing["action"]["call_id"])
        memo["box_location"] = _fact(landing, "box")["mat_id"]
        if len(actions) > 3 or len(actions) == 3 and actions[-1][1]["action"].get("skill") != "stage_blue":
            return result("pause", "unexpected_desk_action")

        final_index = actions[-1][0] if len(actions) == 3 else len(rows)
        returns = rows[box_index + 1:final_index]
        if not returns:
            return pending(None, "settled_observation_of_original_desk_required")
        nav, unresolved = None, 0
        for view in returns:
            status, reason = review_box_return(landing, view, navigation=nav)
            if status is False:
                return pending(status, reason)
            if status is True:
                nav = view.get("navigation") or nav
                # An observed obstruction or protected-object movement persists
                # until the operator resolves it outside this read-only history.
                check, cause, _ = _stage(start, view)
                if check is False:
                    if cause in ("cable_in_zone", "zone_unavailable"):
                        return result("report", cause, keep_blue_at_right=True, paused=True)
                    return result("pause", cause)
                if check is True:
                    links[view["observation_id"]] = _cups(view, _fact(view, "desk"))["white"]["object_id"]
                unresolved = unresolved + 1 if check is None else 0
                if unresolved > 1:
                    return result("pause", "desk_still_unresolved_after_recheck", missing=[cause], keep_blue_at_right=True)
        if status is not True:
            return pending(status, reason)
        check, cause, bindings = _stage(start, returns[-1])
        if check is not True:
            return pending(check, cause)
        if len(actions) == 2:
            return result("review_action", cause, next_skill="stage_blue", target=start["blue"], bindings=bindings)
        effect = actions[-1][1]
        if effect["station_id"] != returns[-1]["station_id"]:
            return pending(None, "same_desk_blue_cup_observation_required")
        check, cause, _ = _stage(start, effect, before=returns[-1])
        if check is not True:
            return pending(check, cause, action=True)
        links[effect["observation_id"]] = _cups(effect, _fact(effect, "desk"))["white"]["object_id"]
        confirmed.append(effect["action"]["call_id"])
        return result("complete", cause, blue_location="desk_centre")
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return result("pause", "invalid_desk_story_evidence")
