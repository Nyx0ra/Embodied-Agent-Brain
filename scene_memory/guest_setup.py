"""Task 01. Bind three seats and three drinks from independent station views.

Slot lists run inside to outside. A slot is an observed resting position.
Approach and route facts are supplied by the host and expire at the next view.
"""
from .task_chain import review_chain


class _Issue(Exception):
    def __init__(self, status, reason, *fields):
        self.result = dict(status=status, reason=reason, required=list(fields))


def _named(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _require(row, key):
    if row.get(key) is False:
        raise _Issue("blocked", key + "_failed")
    if row.get(key) is not True:
        raise _Issue("needs_observation", key + "_unknown", key)


def _configure(cp, state, *, party_size=3):
    ids = [cp.get(k) for k in ("sofa_id", "desk_id", "entry_id")]
    if type(party_size) is not int or party_size < 1:
        raise _Issue("blocked", "invalid_party_size")
    for key, count in (("screen_ids", 2), ("seat_slots", party_size), ("edge_slots", party_size)):
        values = cp.get(key)
        if not isinstance(values, list) or len(values) != count:
            raise _Issue("blocked", "invalid_layout")
        ids.extend(values)
    if (not all(_named(v) for v in ids) or len(set(ids)) != len(ids)
            or {"staging", "supply"}.intersection(ids) or cp.get("drink_kind") not in ("water_bottle", "cup")):
        raise _Issue("blocked", "invalid_layout")
    state.update(stage="seats", seats={}, drinks={}, verified_subgoal_ids=[],
                 pushed_ids=[], substitute=cp["drink_kind"] == "cup")


def _inventory(cp, state, view, area, receipt):
    """Compare an entire station against prior bindings and the one allowed change."""
    seating = area == "seats"
    key = "chairs" if seating else "drinks"
    slots = cp["seat_slots" if seating else "edge_slots"]
    supply = "staging" if seating else "supply"
    if view.get(area + "_visible") is not True or not isinstance(view.get(key), list):
        raise _Issue("needs_observation", "incomplete_inventory", key, area + "_visible")
    occupied, items = {}, {}
    for item in view[key]:
        if (not isinstance(item, dict) or not _named(item.get("id"))
                or not _named(item.get("slot")) or item.get("occluded", False) is not False):
            raise _Issue("needs_observation", "object_unresolved", key)
        uid, slot = item["id"], item["slot"]
        if (uid in items or uid in state.get("drink_ids" if seating else "chair_ids", ())
                or uid in (cp["sofa_id"], cp["desk_id"], cp["entry_id"], *cp["screen_ids"],
                           *cp["seat_slots"], *cp["edge_slots"])):
            raise _Issue("blocked", "duplicate_object")
        items[uid] = item
        if slot == supply:
            continue
        if slot not in slots or slot in occupied:
            raise _Issue("blocked", "slot_conflict")
        occupied[slot] = uid
        _require(item, "stable")
        if seating:
            _require(item, "empty")
            # Already suitable seats need not be movable office chairs.
            if uid in state["pushed_ids"] or (receipt and receipt["item_id"] == uid):
                if not _named(item.get("color")):
                    raise _Issue("needs_observation", "unknown_chair_color", "color")
                if item["color"] != "black":
                    raise _Issue("blocked", "chair_identity_conflict")
                _require(item, "wheeled")
            if not _named(item.get("faces")):
                raise _Issue("needs_observation", "unknown_orientation", "faces")
            if item["faces"] not in cp["screen_ids"]:
                raise _Issue("blocked", "seat_not_facing_screen")
        else:
            if item.get("kind") != cp["drink_kind"]:
                raise _Issue("blocked", "wrong_drink")
            _require(item, "upright")
    prior = "chair_ids" if seating else "drink_ids"
    if prior in state:
        expected = dict(state[area])
        if receipt:
            expected[receipt["destination_id"]] = receipt["item_id"]
        # Only confirmed assignments are fixed. An unplaced object may first
        # become identifiable on a later, more complete sweep of the station.
        if occupied != expected:
            raise _Issue("blocked", "unexpected_inventory_change")
    return occupied, items, prior


def _switch(state, stage, cp):
    state["stage"] = stage
    return dict(status="needs_observation", reason="inspect_" + stage,
                required=["station_id", *_FIELDS[stage]], station_id=cp[_STATIONS[stage]])


_STATIONS = {"seats": "sofa_id", "drinks": "desk_id", "entry": "entry_id"}
_FIELDS = {"seats": ["chairs", "seats_visible"], "drinks": ["drinks", "drinks_visible"],
           "entry": ["chairs", "drinks", "entry_clear", "center_clear"]}


def _next(cp, state, view, items):
    seating = state["stage"] == "seats"
    seats_done = len(state["seats"]) == len(cp["seat_slots"])
    water_done = len(state["drinks"]) == len(cp["edge_slots"])
    if seats_done and water_done:
        return _switch(state, "entry", cp)
    if seating:
        if len(state["seats"]) == len(cp["seat_slots"]) - 1 and not water_done:
            if type(view.get("table_access_after_last")) is not bool:
                raise _Issue("needs_observation", "last_seat_route_unknown", "table_access_after_last")
            if not view["table_access_after_last"]:
                _require(view, "path_to_table_clear")
                return _switch(state, "drinks", cp)
        if seats_done:
            _require(view, "path_to_table_clear")
            return _switch(state, "drinks", cp)
        slot = next(s for s in cp["seat_slots"] if s not in state["seats"])
        candidates = [c for c in items.values() if c["slot"] == "staging" and c.get("color") == "black"
                      and c.get("empty") is True and c.get("wheeled") is True]
        if not candidates:
            raise _Issue("needs_observation", "no_confirmed_empty_black_chair", "chairs")
        reachable = [c for c in candidates if c.get("rear_access_clear") is True]
        if not reachable:
            if all(c.get("rear_access_clear") is False for c in candidates):
                raise _Issue("blocked", "rear_access_blocked")
            raise _Issue("needs_observation", "rear_access_unknown", "rear_access_clear")
        available = [c for c in reachable if c.get("aligned_behind") is True]
        if not available:
            raise _Issue("needs_observation", "rear_alignment_required", "aligned_behind")
        skill = "push_chair"
    else:
        if water_done:
            _require(view, "path_back_clear")
            return _switch(state, "seats", cp)
        _require(view, "pickup_clear")
        _require(view, "withdrawal_clear")
        remaining = [s for s in cp["edge_slots"] if s not in state["drinks"]]
        free = view.get("free_edge_slots")
        if not isinstance(free, list):
            raise _Issue("needs_observation", "check_edge_space", "free_edge_slots")
        if len(free) != len(remaining) or not all(s in free for s in remaining):
            raise _Issue("blocked", "edge_space_conflict")
        slot = remaining[0]
        available = [d for d in items.values() if d["slot"] == "supply" and d.get("kind") == cp["drink_kind"]]
        if len(available) < len(remaining):
            raise _Issue("needs_observation", "insufficient_confirmed_drinks", "drinks")
        skill = "place_drink"
    return dict(status="candidate", reason="next_empty_slot",
                action=dict(skill=skill, item_id=min(c["id"] for c in available), destination_id=slot))


def _step(cp, state, view, receipt):
    consumed = False
    try:
        if not state:
            _configure(cp, state)
        stage = state["stage"]
        if view.get("station_id") != cp[_STATIONS[stage]] or view.get("assistance") is not None:
            raise _Issue("blocked", "unexpected_station_or_assistance")
        if receipt or state["seats"] or state["drinks"]:
            _require(view, "protected_stationary")
        if stage == "entry":
            for area in ("seats", "drinks"):
                _inventory(cp, state, view, area, None)
            _require(view, "center_clear")
            _require(view, "entry_clear")
            state["verified_subgoal_ids"].append("entry")
            return dict(status="effect_verified", reason="substitute_setup" if state["substitute"] else "guest_setup")
        if receipt:
            _require(view, "hands_clear")
        occupied, items, prior = _inventory(cp, state, view, stage, receipt)
        state[stage], state[prior] = occupied, sorted(set(state.get(prior, ())).union(items))
        if receipt and stage == "seats":
            state["pushed_ids"].append(receipt["item_id"])
        state["verified_subgoal_ids"] = [s for s in cp["seat_slots"] + cp["edge_slots"]
                                         if s in state["seats"] or s in state["drinks"]]
        consumed = receipt is not None
        if stage == "drinks":
            _require(view, "center_clear")
        result = _next(cp, state, view, items)
    except _Issue as issue:
        result = issue.result
    if consumed:
        result["consumed"] = True
    return result


def review_guest(checkpoint, events):
    return review_chain(checkpoint, events, _step)
