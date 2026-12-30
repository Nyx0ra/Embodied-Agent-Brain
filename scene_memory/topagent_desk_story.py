"""Task 05 decisions over TopAgent's scoped observations, with shared 03 box checks."""

import re

from .action_evidence import _id, review_fault
from .box_landing import _HOLD, _LANDING, _PHASES, _hold_covers_landing, _order
from .desk_placement import _configured, _metric
from .desk_reinspection import _view
from .station_frame import exposure_bounds
from .topagent_effect import _external
from .topagent_memory import reviewed_identity
from .topagent_protection import matches_protected_action
from .v6_cleanup_guard import _flags
from .v6_log import _matches, digest
from .v6_stage_guard import _cup_pair, _measure, _white_motion_conflict


_OK = (True, "box_evidence_confirmed")
_BOX_SCOPE = ("box_id", "mat_id", "desk_id", "zone_id")


def _fact(row, key):
    value = row.get("facts", {}).get(key)
    return value if isinstance(value, dict) else {}


def _current(row, evidence):
    """Reject explicit stale or non-observational claims, including nested records."""
    data = row["data"]
    return (_external(row) and _external(data) and _external(evidence)
            and evidence.get("source_kind") not in ("executor", "manual_reference", "model_observation")
            and evidence.get("independent_of_executor", True) is True
            and evidence.get("observation_id", row["observation_id"]) == row["observation_id"]
            and all(_matches(data, **{k: evidence[k]}) for k in (
                "run_id", "task_id", "image_sha256", "observation_call_id", "scene_version",
                "map_version", "clock_id", "exposure_ns") if k in evidence))


def _object(row, oid, noun, color=None):
    obj = row["data"]["objects"].get(oid)
    return (_current(row, obj) and obj.get("noun", obj.get("label")) == noun
            and obj.get("visible", True) is True and obj.get("occluded", False) is False
            and (color is None or obj.get("color") == color))


def _span(value):
    return (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)
            and 0 <= value[0] <= value[1])


def _empty_box(row, box, *, require_visible=True):
    data = row["data"]
    oid = box["box_object_id"]
    contents = data.get("relation_review", {}).get("boxes", {}).get(oid)
    relation = data.get("relation_evidence_sha256")
    item = data["objects"][oid]
    if (contents in ("occupied", "conflict") or item.get("has_items") is True or item.get("contents")
            or any(other.get("inside") == oid or other.get("on") == oid for other in data["objects"].values())):
        return False, "box_contents_occupied_or_conflicting"
    if require_visible and (contents != "free" or not isinstance(relation, str)
                            or not re.fullmatch("[0-9a-f]{64}", relation)):
        return None, "box_contents_not_confirmed_empty"
    return _OK


def _box_scene(row, box, *, landed):
    """Cross-check the current observations with the claimed box and support."""
    data = row["data"]
    if not _current(row, box):
        return None, "current_box_and_mat_observation_required"
    if (box.get("box_on_table") is landed or any(
            box.get(key) is (not landed) for key in ("box_on_mat", "inside_mat", "box_off_table"))):
        return False, "box_support_conflict"
    if data.get("held") or box.get("held_by") or box.get("inside"):
        return False, "box_or_mat_not_available"
    mat = box.get("mat", {})
    if landed and (mat.get("occupancy") in ("free", "conflict")
                   or mat.get("occupant_id", box["box_id"]) != box["box_id"]):
        return False, "box_support_conflict"
    for role in ("box", "mat"):
        oid = box.get(role + "_object_id")
        if not _object(row, oid, role):
            return None, "current_box_and_mat_observation_required"
        item = data["objects"][oid]
        if item.get("instance_id", box[role + "_id"]) != box[role + "_id"]:
            return False, "box_mat_and_desk_identity_conflict"
        if item.get("held_by") or item.get("inside"):
            return False, "box_or_mat_not_available"
        placement = (data.get("relation_review", {}).get("placement", {}).get(oid), item.get("placement_status"))
        if any(state in ("conflict", "inside") for state in placement):
            return False, "box_support_conflict"
        if role == "mat":
            if (item.get("free") is landed or "direct" in placement
                    or any(obj.get("on") == oid and (not landed or key != box["box_object_id"])
                           for key, obj in data["objects"].items())):
                return False, "box_support_conflict" if landed else "mat_occupied_or_conflicting"
            continue
        support = item.get("on")
        # A direct support relation in TopAgent is always a table relation.
        if landed:
            if ("direct" in placement or support not in (None, box["mat_object_id"])
                    or any(link.get("object_id") == oid and link.get("direct") is True
                           for link in data.get("relation_evidence", {}).get("support", []))):
                return False, "box_support_conflict"
        elif support is not None:
            desk = data["objects"].get(support, {})
            if (not _object(row, support, "table") or desk.get("instance_id", box["desk_id"]) != box["desk_id"]
                    or box.get("table_object_id", support) != support):
                return False, "box_support_conflict"
    return _empty_box(row, box, require_visible=not landed)


def _box_before(row, box, require_pedal):
    mat = box.get("mat", {})
    if (not _current(row, mat) or not _id(mat.get("source_ref"))
            or mat.get("source_ref") == row["data"]["evidence_ref"]):
        return None, "mat_occupancy_source_required"
    if mat.get("occupancy") in ("occupied", "conflict") or mat.get("occupant_id"):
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
        if not _current(row, event):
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
    box = _fact(row, "box")
    if not _external(box) or not all(_id(box.get(k)) for k in (*_BOX_SCOPE, "source_ref", "desk_station_id")):
        return None, "box_mat_and_desk_identity_required"
    if len({box[k] for k in _BOX_SCOPE}) != len(_BOX_SCOPE):
        return False, "box_mat_and_desk_identity_conflict"
    state = _box_scene(row, box, landed=before is not None)
    if state[0] is not True:
        return state
    if before is None:
        if row.get("action") is not None or row.get("station_id") != box["desk_station_id"]:
            return None, "new_box_and_mat_pre_action_observation_required"
        return _box_before(row, box, require_pedal)
    prior = box_check(before, require_pedal=require_pedal)
    if prior[0] is not True:
        return None, prior[1]
    return _box_landing(before, row, box, require_pedal)


def review_box_return(landing, row, *, navigation=None):
    """Check a new world image of the original desk and box occlusion area."""
    box, desk = _fact(landing, "box"), _fact(row, "desk")
    if (row.get("action") is not None or not _current(row, desk) or not _id(desk.get("source_ref"))
            or desk["source_ref"] == box.get("source_ref")):
        return None, "fresh_desk_observation_required"
    original = dict(desk_id=box["desk_id"], zone_id=box["zone_id"], previously_occluded_by=box["box_id"],
                    box_call_id=landing["action"]["call_id"])
    if not all(_id(desk.get(k)) for k in original):
        return None, "original_occlusion_zone_required"
    if not _matches(desk, **original):
        return False, "returned_desk_or_occlusion_zone_conflict"
    retained = _retained_box(row, box, call_id=original["box_call_id"])
    if retained[0] is not True:
        return retained
    nav = row.get("navigation") or navigation
    data = row["data"]
    if (row.get("station_id") != box["desk_station_id"] or not _later_view(landing, row)
            or data["evidence_ref"] == landing["data"]["evidence_ref"]):
        return None, "post_stop_desk_exposure_required"
    if nav is None and landing["station_id"] == box["desk_station_id"]:
        return True, "same_desk_recheck_confirmed"
    if not _matches(nav, station_id=box["desk_station_id"], desk_id=box["desk_id"], **{
            k: data[k] for k in ("run_id", "task_id", "map_version", "clock_id")}):
        return None, "same_desk_navigation_and_stop_required"
    if not _id(nav.get("navigation_call_id")) or nav["navigation_call_id"] == original["box_call_id"]:
        return None, "independent_desk_navigation_required"
    if (nav.get("from_station") != landing["station_id"]
            or not exposure_bounds(landing["data"])[1] < nav["arrived_ns"]
            <= nav["standstill_ns"] < exposure_bounds(data)[0]):
        return None, "post_stop_desk_exposure_required"
    return True, "same_desk_return_confirmed"


def _cups(row, desk):
    known = {}
    for cup in desk.get("cups", []):
        color, oid = cup.get("color"), cup.get("object_id")
        if (not _current(row, cup) or color not in ("blue", "white") or color in known
                or not reviewed_identity(row["data"], cup, key="id")
                or cup.get("confirmed") is not True or cup.get("occluded", False) is not False
                or not _object(row, oid, "cup", color)):
            return {}
        item = row["data"]["objects"][oid]
        if (item.get("instance_id", cup["id"]) != cup["id"] or item.get("held_by") or item.get("inside")
                or item.get("on") not in (None, desk.get("table_object_id"))
                or item.get("placement_status") in ("conflict", "inside")
                or row["data"].get("relation_review", {}).get("placement", {}).get(oid) in ("conflict", "inside")):
            return {}
        known[color] = cup
    if len(known) != 2 or known["white"]["id"] == known["blue"]["id"]:
        return {}
    return known


def _opening(row):
    desk = _fact(row, "desk")
    cups = _cups(row, desk)
    box_id = desk.get("box_id", desk.get("previously_occluded_by"))
    if (not _current(row, desk) or not cups or row.get("action") is not None or not _id(box_id)
            or desk.get("previously_occluded_by") not in (None, box_id)
            or not all(_id(desk.get(k)) for k in ("desk_id", "zone_id", "source_ref"))
            or any(cup.get("position") != "right" for cup in cups.values())):
        return None
    white = dict(cups["white"], frame_ref=row["observation_id"])
    policy = dict(_fact(row, "placement_policy"), white_start=white)
    return dict(row=row, desk=desk, box_id=box_id, blue=cups["blue"]["id"], white=white["id"], policy=policy,
                white_object=white["object_id"])


def _shelf_bindings(row):
    shelf = _fact(row, "shelf")
    bowl, rack = (shelf.get(k) for k in ("bowl_id", "rack_id"))
    if (_current(row, shelf) and row["stage"] in ("desk_opening", "shelf_pre_action")
            and ("layer" not in shelf or _matches(shelf, layer=2))
            and _object(row, bowl, "bowl") and _object(row, rack, "rack")):
        return dict(bowl_id=bowl, rack_id=rack, layer=2)
    return None


def _already_on_mat(row, scope):
    """Prove the initial state directly. There is no move_box call or landing movie."""
    box = _fact(row, "box")
    if not _id(scope.get("mat_id")):
        return None, "designated_mat_identity_required"
    if not _external(box) or not _matches(box, **scope) or len({box[k] for k in _BOX_SCOPE}) != 4:
        return False, "initial_box_or_mat_conflict"
    if not _id(box.get("source_ref")) or box.get("box_call_id") is not None:
        return None, "direct_box_on_mat_observation_required"
    state = _box_scene(row, box, landed=True)
    if state[0] is not True:
        return state
    empty = _empty_box(row, box)
    if empty[0] is not True:
        return empty
    mat = box.get("mat", {})
    if (not _current(row, mat) or not _id(mat.get("source_ref"))
            or mat["source_ref"] in (box["source_ref"], row["data"]["evidence_ref"])
            or not _matches(mat, occupancy="occupied", fully_visible=True, occupant_id=box["box_id"])):
        return None, "same_box_on_designated_mat_required"
    return _flags(box, "box_off_table", "stable", "inside_mat")


def _retained_box(row, scope, *, call_id=None):
    """Keep earlier evidence when the mat is out of frame. Never suppress a contrary observation."""
    desk = _fact(row, "desk")
    if call_id is not None and desk.get("box_call_id") is None:
        return None, "original_occlusion_zone_required"
    if (desk.get("box_on_mat") is False or desk.get("box_on_table") is True
            or desk.get("box_id", scope["box_id"]) != scope["box_id"]
            or desk.get("mat_id", scope["mat_id"]) != scope["mat_id"]
            or desk.get("box_call_id") != call_id):
        return False, "box_retention_conflict"
    if "box" not in row["facts"]:
        return _OK
    expected = {key: scope[key] for key in (*_BOX_SCOPE, "desk_station_id")}
    if call_id is None:
        return _already_on_mat(row, expected)
    box = _fact(row, "box")
    if not _matches(box, **expected) or box.get("box_call_id", call_id) != call_id:
        return False, "box_retention_conflict"
    if box.get("stable") is False or box.get("pedal_clear") is False:
        return False, "box_retention_conflict"
    return _box_scene(row, box, landed=True)


def _desk_after_shelf(start, shelf, row, navigation):
    """A fresh desk check after shelving, without inventing a box action or a return trip."""
    desk, data = _fact(row, "desk"), row["data"]
    original = start["row"]
    if not _current(row, desk) or not _id(desk.get("source_ref")):
        return None, "fresh_desk_observation_required"
    if (not _matches(desk, desk_id=start["desk"]["desk_id"], zone_id=start["desk"]["zone_id"])
            or desk.get("box_call_id") is not None or desk.get("box_id", start["box_id"]) != start["box_id"]
            or desk.get("mat_id", start["desk"]["mat_id"]) != start["desk"]["mat_id"]):
        return False, "prepositioned_box_desk_context_conflict"
    if (row.get("action") is not None or row.get("station_id") != original["station_id"]
            or not _matches(data, timestamp_source="exposure", **{
                k: original["data"][k] for k in ("run_id", "task_id", "clock_id", "map_version")})
            or not _later_view(shelf, row)
            or desk.get("source_ref") == start["desk"]["source_ref"]
            or data["evidence_ref"] in (original["data"]["evidence_ref"], shelf["data"]["evidence_ref"])):
        return None, "fresh_desk_observation_required"
    if original["station_id"] != shelf["station_id"]:
        nav = row.get("navigation") or navigation
        if (not _matches(nav, station_id=original["station_id"], from_station=shelf["station_id"],
                         **{k: data[k] for k in ("run_id", "task_id", "map_version", "clock_id")})
                or not _id(nav.get("navigation_call_id"))
                or not exposure_bounds(shelf["data"])[1] < nav["arrived_ns"]
                <= nav["standstill_ns"] < exposure_bounds(data)[0]):
            return None, "same_desk_navigation_and_stop_required"
    return True, "same_desk_return_confirmed"


def _white_stays(opening, row, desk):
    record = desk.get("white_history")
    start = opening["row"]
    data = row["data"]
    fields = dict(item_id=opening["white"], before=start["observation_id"], after=row["observation_id"],
                  independent_of_executor=True, verified=True, continuous=True, identity_verified=True,
                  run_id=data["run_id"], task_id=data["task_id"], clock_id=data["clock_id"])
    if (not _current(row, record) or not _matches(record, **fields) or not _id(record.get("source_ref"))
            or record["source_ref"] in (desk["source_ref"], data["evidence_ref"])):
        return None
    span = record.get("interval_ns")
    first, last = exposure_bounds(start["data"]), exposure_bounds(data)
    if (not _span(span) or data["clock_id"] != start["data"]["clock_id"]
            or not span[0] <= first[0] <= first[1] < last[0] <= last[1] <= span[1]):
        return None
    moving = record.get("motion_detected")
    return not moving if type(moving) is bool else None


def _later_view(previous, row):
    a, b = previous["data"], row["data"]
    return (_matches(b, timestamp_source="exposure", **{k: a[k] for k in (
                "run_id", "task_id", "map_version", "clock_id")})
            and row["seq"] > previous["seq"] and row["observation_id"] != previous["observation_id"]
            and exposure_bounds(b)[0] > exposure_bounds(a)[1])


def _placement_goal(opening, row):
    """Desk-local constraints for the placement planner, never a camera pixel or a motion."""
    policy = opening["policy"]
    x0, y0, x1, y1 = policy["zone_bounds_m"]
    radius = policy["blue_radius_m"]
    bounds = [x0 + radius, y0 + radius, x1 - radius, y1 - radius]
    if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
        return None
    result = dict(frame_id=policy["frame_id"], unit="m", angle_unit="rad",
                  desk_id=opening["desk"]["desk_id"], zone_id=opening["desk"]["zone_id"],
                  observation_id=row["observation_id"], target_instance_id=opening["blue"],
                  protected_instance_id=opening["white"], centre_bounds_m=bounds,
                  grasp_clearance_m=policy["grasp_clearance_m"],
                  orientation_required=policy.get("orientation_required", True))
    if result["orientation_required"]:
        result.update(target_yaw_rad=policy["target_yaw_rad"],
                      target_yaw_tolerance_rad=policy["target_yaw_tolerance_rad"])
    return result


def _stage(opening, row, *, before=None, final=False):
    desk = _fact(row, "desk")
    policy, white, blue = (opening[k] for k in ("policy", "white", "blue"))
    if (not _current(row, desk) or not _id(desk.get("source_ref")) or not _matches(desk, **{
            k: opening["desk"][k] for k in ("desk_id", "zone_id")})
            or desk.get("previously_occluded_by") not in (None, opening["box_id"])
            or desk.get("box_id", opening["box_id"]) != opening["box_id"]):
        return None, "current_original_desk_view_required", None
    unchanged = _white_stays(opening, row, desk)
    if unchanged is False or _white_motion_conflict(desk, white):
        return False, "protected_white_cup_moved", None
    if desk.get("cable_in_zone") is True:
        return False, "cable_in_zone", None
    if not _configured(policy, opening["row"]["observation_id"], white) or not _metric(desk, policy["frame_id"]):
        return None, "calibrated_desk_policy_required", None
    if ("placement_policy" in row["facts"]
            and digest(row["facts"]["placement_policy"]) != digest(_fact(opening["row"], "placement_policy"))):
        return False, "desk_placement_policy_changed", None
    if _placement_goal(opening, row) is None:
        return False, "blue_footprint_exceeds_start_zone", None
    cups = _cups(row, desk)
    pair, _, reason = _cup_pair(desk, white, policy["frame_id"], blue)
    if not cups or pair is not True:
        return (pair, reason, None) if pair is not True else (None, "current_cup_observation_required", None)
    if (not _object(row, desk.get("table_object_id"), "table")
            or row["data"]["objects"][desk["table_object_id"]].get("color", "brown") != "brown"):
        return None, "current_brown_desk_identity_required", None
    measured, reason = _measure("observe" if before is None and not final else "verify_effect",
                                policy, desk, blue, white)
    if measured is False:
        return False, reason, None
    if before is None and not final:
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
    if final:
        return True, "blue_cup_placement_confirmed", None
    if before is None:
        bindings = dict(cup_id=cups["blue"]["object_id"], table_id=desk["table_object_id"])
        return True, "blue_cup_ready_for_review", bindings
    prior, reason, bindings = _stage(opening, before)
    if prior is not True:
        return None, reason, None
    legacy_ref = _cups(before, _fact(before, "desk"))["white"]["object_id"]
    if not matches_protected_action(row["action"]["args"], bindings, legacy_protected_id=legacy_ref):
        return False, "blue_cup_action_binding_conflict", None
    if desk.get("box_call_id") != _fact(before, "desk").get("box_call_id"):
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
        opening_end = actions[0][0] if actions else len(rows)
        start = next((opening for r in rows[:opening_end] if r.get("stage") == "desk_opening"
                      and (opening := _opening(r))), None)
        if start is None:
            return pending(None, "opening_white_cup_and_occluder_reference_required")
        opening_id = start["row"]["observation_id"]
        links = {opening_id: start["white_object"]}
        memo.update(protected=start["white"], white_reference=opening_id,
                    protection=dict(instance_id=start["white"], color="white", observations=links))
        box_scope = dict(box_id=start["box_id"], desk_id=start["desk"]["desk_id"],
                         zone_id=start["desk"]["zone_id"], desk_station_id=start["row"]["station_id"])
        if start["desk"].get("mat_id") is not None:
            box_scope["mat_id"] = start["desk"]["mat_id"]
        initial = None
        if (start["desk"].get("box_on_mat") is True or any(
                _fact(r, "box").get(key) is True for r in rows[:opening_end]
                for key in ("inside_mat", "box_off_table", "box_on_mat"))):
            if (start["desk"].get("box_call_id") is not None or start["desk"].get("box_on_mat") is False
                    or start["desk"].get("box_on_table") is True):
                return result("pause", "prepositioned_box_desk_context_conflict")
            status, reason = None, "direct_box_on_mat_observation_required"
            for frame in rows[:opening_end]:
                if _fact(frame, "box"):
                    if initial and not _later_view(initial, frame):
                        return pending(None, "direct_box_on_mat_observation_required")
                    status, reason = _already_on_mat(frame, box_scope)
                    if status is False:
                        return pending(status, reason)
                    initial = frame
            if status is not True:
                return pending(status, reason)
            memo.update(box_location=box_scope["mat_id"], box_already_on_mat=True,
                        box_observation_id=initial["observation_id"])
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
        confirmed.append(actions[0][1]["action"]["call_id"])
        memo["bowl_location"] = "shelf_layer_2"

        if initial is not None:
            box_index, landing = actions[0]
            completed = 1
        elif len(actions) == 1:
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

        else:
            box_index, landing = actions[1]
            before = rows[box_index - 1]
            if not _matches(_fact(before, "box"), **box_scope):
                return pending(None, "original_desk_box_mat_binding_required")
            status, reason = box_check(landing, before=before)
            if status is not True:
                return pending(status, reason, action=len(actions) == 2)
            confirmed.append(landing["action"]["call_id"])
            memo["box_location"] = _fact(landing, "box")["mat_id"]
            box_scope["mat_id"] = memo["box_location"]
            completed = 2
        if len(actions) > completed + 1 or (len(actions) > completed and actions[-1][1]["action"].get("skill") != "stage_blue"):
            return result("pause", "unexpected_desk_action")

        final_index = actions[-1][0] if len(actions) > completed else len(rows)
        returns = rows[box_index + 1:final_index]
        if not returns:
            return pending(None, "settled_observation_of_original_desk_required")
        box_call = None if initial is not None else landing["action"]["call_id"]
        nav, unresolved, previous = None, 0, landing
        for view in returns:
            if previous is not landing and not _later_view(previous, view):
                return pending(None, "fresh_desk_observation_required")
            if view.get("station_id") != start["row"]["station_id"]:
                nav = None
            previous = view
            if initial is not None:
                status, reason = _desk_after_shelf(start, landing, view, navigation=nav)
                if status is True:
                    status, reason = _retained_box(view, box_scope)
            else:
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
        if len(actions) == completed:
            return result("review_action", cause, next_skill="stage_blue", target=start["blue"], bindings=bindings,
                          placement_goal=_placement_goal(start, returns[-1]))
        effect = actions[-1][1]
        if effect["station_id"] != returns[-1]["station_id"] or not _later_view(returns[-1], effect):
            return pending(None, "same_desk_blue_cup_observation_required")
        status, reason = _retained_box(effect, box_scope, call_id=box_call)
        if status is not True:
            return pending(status, reason, action=True)
        check, cause, _ = _stage(start, effect, before=returns[-1])
        if check is not True:
            return pending(check, cause, action=True)
        links[effect["observation_id"]] = _cups(effect, _fact(effect, "desk"))["white"]["object_id"]
        confirmed.append(effect["action"]["call_id"])
        previous = effect
        for later in rows[final_index + 1:]:
            if later.get("station_id") != effect.get("station_id") or not _later_view(previous, later):
                return pending(None, "same_desk_blue_cup_observation_required")
            status, reason = _retained_box(later, box_scope, call_id=box_call)
            if status is not True:
                return pending(status, reason)
            check, cause, _ = _stage(start, later, final=True)
            if check is not True:
                return pending(check, cause)
            links[later["observation_id"]] = _cups(later, _fact(later, "desk"))["white"]["object_id"]
            previous = later
        return result("complete", cause, blue_location="desk_centre")
    except (AttributeError, LookupError, TypeError, ValueError, ArithmeticError) as exc:
        return result("pause", "invalid_desk_story_evidence", **review_fault(exc))
