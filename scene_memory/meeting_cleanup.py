"""619 task 03. Evaluate scoped drawer, pedal-bin and box observations only."""

from .box_outcome import BOX_CHECKS
from .task_chain import review_chain


_FIXTURES = ("desk_id", "drawer_id", "cabinet_id", "bin_id", "mat_id", "zone_id")
_PEDAL_PHASES = ["grasped", "turned", "pedal_down", "lid_open", "carton_released",
                 "pedal_up", "lid_closed", "balanced"]


def _named(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def _block(reason):
    return dict(status="blocked", reason=reason)


def _need(reason, *fields, consumed=False):
    return dict(status="needs_observation", reason=reason, required=list(fields), consumed=consumed)


def _offer(skill, item, destination):
    return dict(status="candidate", reason=skill,
                action=dict(skill=skill, item_id=item, destination_id=destination))


def _check(view, *positive, negative=()):
    """An observed contradiction overrides unknown fields in the same observation."""
    expected = dict.fromkeys(positive, True)
    expected.update(dict.fromkeys(negative, False))
    for key, value in expected.items():
        if view.get(key) is (not value):
            return _block(key + "_conflict")
    missing = [k for k, value in expected.items() if view.get(k) is not value]
    if missing:
        return _need("missing_cleanup_evidence", *missing)


def _identified(obj, kind):
    if not isinstance(obj, dict) or not _named(obj.get("id")) or obj.get("kind") != kind:
        return False
    if kind == "box":
        return obj.get("size") == "large"
    if kind == "carton":
        return obj.get("size") == "small" and obj.get("color") == "white"
    return True


def _bind(cp, state, view):
    equipment = cp.get("protected_object_ids")
    if not isinstance(equipment, list) or not equipment:
        return _block("missing_equipment_reference")
    fixed = [cp.get(k) for k in _FIXTURES] + equipment
    if not all(map(_named, fixed)) or len(set(fixed)) != len(fixed):
        return _block("invalid_station_bindings")
    objects, visible = view.get("inventory"), view.get("equipment_ids")
    if (view.get("inventory_visible") is not True or not isinstance(objects, list)
            or not isinstance(visible, list) or not all(map(_named, visible))):
        return _need("survey_required", "inventory", "inventory_visible", "equipment_ids")
    if sorted(visible) != sorted(equipment):
        return _block("equipment_reference_conflict")
    bindings = {}
    for kind in ("bowl", "carton", "box"):
        matches = [obj["id"] for obj in objects if _identified(obj, kind)]
        if len(matches) != 1:
            return dict(status="needs_clarification", reason="ambiguous_" + kind)
        bindings[kind] = matches[0]
    if len(objects) != 3 or len(set(fixed + list(bindings.values()))) != len(fixed) + 3:
        return _block("ambiguous_object_ids")
    if view.get("zone_id") != cp["zone_id"] or view.get("occluded_by") != bindings["box"]:
        return _block("wrong_occluded_area")
    state.update(objects=bindings, protected_object_ids=list(equipment), verified_subgoal_ids=[],
                 station="drawer", assistance=None, drawer_origin=None, bowl_stored=False,
                 desk_clear=None, initial_frame_ref=view["frame_ref"])


def _advance(state, goal, station):
    state["verified_subgoal_ids"].append(goal)
    state["station"] = station
    return _need(station + "_view_required", "station", consumed=True)


def _drawer(cp, state, view, skill):
    drawer, bowl = cp["drawer_id"], state["objects"]["bowl"]
    if view.get("drawer_id") != drawer or view.get("bowl_id") != bowl:
        return _block("wrong_drawer_or_bowl")
    if skill == "close_drawer":
        return (_check(view, "bowl_retained", negative=("drawer_open",))
                or _advance(state, "drawer", "bin"))
    if skill == "store_bowl" or state["bowl_stored"]:
        missing = _check(view, "drawer_open", "bowl_inside", "bowl_stable", "hands_clear")
        if missing:
            return missing
        state["bowl_stored"] = True
        return _offer("close_drawer", drawer, cp["cabinet_id"])

    opened = view.get("drawer_open")
    if type(opened) is not bool:
        return _need("drawer_state_unknown", "drawer_open")
    if not opened:
        if skill or state["drawer_origin"] or view.get("assistance"):
            return _block("drawer_not_open")
        state["was_closed"] = True
        return _offer("open_drawer", drawer, cp["cabinet_id"])
    if skill == "open_drawer":
        state["drawer_origin"] = "robot"
    elif view.get("assistance") == "manual_open":
        state.update(drawer_origin="human", assistance="manual_open")
    elif not state["drawer_origin"]:
        if state.get("was_closed"):
            return _block("unattributed_drawer_open")
        state["drawer_origin"] = "already_open"
    return _check(view, "space_for_bowl") or _offer("store_bowl", bowl, drawer)


def _bin(cp, state, view, skill):
    items = state["objects"]
    if view.get("bin_id") != cp["bin_id"] or view.get("box_id") != items["box"]:
        return _block("bin_or_box_changed")
    if not skill:
        carton = view.get("carton")
        if not _identified(carton, "carton") or carton["id"] != items["carton"]:
            return _block("wrong_disposal_target")
        return (_check(view, "box_on_table", "stance_stable", "pedal_reachable", "turn_clear")
                or _offer("discard_carton", items["carton"], cp["bin_id"]))
    if view.get("carton_id") != items["carton"]:
        return _block("wrong_disposal_result")
    missing = _check(view, "carton_in_bin", "carton_intact", "lid_closed", "pedal_released",
                     "stance_stable", "box_on_table")
    phases = view.get("phases")
    if phases is not None and phases != _PEDAL_PHASES:
        return _block("pedal_order_conflict")
    if missing:
        return missing
    if phases is None:
        return _need("missing_pedal_history", "phases")
    return _advance(state, "carton", "mat")


def _mat(cp, state, view, receipt):
    box = state["objects"]["box"]
    if view.get("mat_id") != cp["mat_id"] or view.get("bin_id") != cp["bin_id"]:
        return _block("wrong_landing_or_pedal")
    if not receipt:
        if not _identified(view.get("box"), "box") or view["box"]["id"] != box:
            return _block("wrong_keep_box")
        if view.get("box_empty") is False:
            return _block("box_not_empty")
        missing = _check(view, "box_on_table", "box_empty", "mat_clear", "mat_fits", "pedal_outside_landing")
        if missing:
            return missing
        if view.get("contents_visible") is not True:
            return _need("box_contents_occluded", "contents_visible", "box_empty")
        return _offer("move_box", box, cp["mat_id"])
    if view.get("box_id") != box:
        return _block("wrong_box_result")
    missing = _check(view, *BOX_CHECKS, "held_with_both_hands", "stable_before_release", "pedal_clear")
    if missing:
        return missing
    state.update(desk_clear=None, invalidated_by=receipt["call_id"])
    return _advance(state, "box", "desk")


def _desk(cp, state, view):
    if (any(view.get(k) != cp[k] for k in ("zone_id", "mat_id", "drawer_id"))
            or view.get("previously_occluded_by") != state["objects"]["box"]
            or view.get("box_id") != state["objects"]["box"]
            or view.get("bowl_id") != state["objects"]["bowl"]
            or view.get("equipment_reference") != state["initial_frame_ref"]):
        return _block("wrong_return_scope")
    unchanged = view.get("equipment_unchanged")
    missing = _check(view, "returned_and_settled", "desk_clear", "box_on_mat", "bowl_retained",
                     negative=("drawer_open",))
    if missing:
        return missing
    if (view.get("zone_visible") is not True or not isinstance(unchanged, dict)
            or not all(unchanged.get(k) is True for k in state["protected_object_ids"])):
        return _need("desk_reinspection_required", "zone_visible", "equipment_unchanged")
    state["verified_subgoal_ids"].append("desk")
    state["desk_clear"] = True
    return dict(status="effect_verified", reason="cleanup_evidence_complete")


def _step(cp, state, view, receipt):
    if "objects" not in state:
        error = _bind(cp, state, view)
        if error:
            return error
    station = state["station"]
    if view.get("station") != station or view.get("desk_id") != cp["desk_id"]:
        return _block("wrong_cleanup_station")
    unchanged = view.get("equipment_unchanged")
    if isinstance(unchanged, dict) and any(unchanged.get(k) is False for k in state["protected_object_ids"]):
        return _block("equipment_moved")
    if view.get("assistance") is not None and not (
            station == "drawer" and not receipt and state["drawer_origin"] is None
            and view["assistance"] == "manual_open"):
        return _block("unexpected_assistance")
    skill = receipt["skill"] if receipt else None
    if station == "drawer":
        return _drawer(cp, state, view, skill)
    if station == "bin":
        return _bin(cp, state, view, skill)
    if station == "mat":
        return _mat(cp, state, view, receipt)
    return _desk(cp, state, view)


def review_cleanup(checkpoint, events):
    """Read one offline task 03 history. No action is executed here."""
    return review_chain(checkpoint, events, _step)
