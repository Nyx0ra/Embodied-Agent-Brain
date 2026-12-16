"""Task 01 station inventories for a single pending offline V6 request.

An observation owner supplies the station layout, independently identified
items and the current route/space observations. Keep instance bindings in
the run's checkpoint. No scheduling and no inference from the user answer.
"""
from copy import deepcopy

from .action_evidence import _id
from .guest_setup import _Issue, _configure, _inventory
from .v6_host_provider import _pending, _send
from .v6_log import digest, _require


def _conditions(view):
    record = view.get("conditions")
    if record is None:
        return {}
    _require(isinstance(record, dict) and record.get("frame_ref") == view["frame_id"]
             and _id(record.get("source_ref")), "unlinked guest conditions")
    if record.get("verified") is not True:
        return {}
    values = record.get("values")
    allowed = {"aisle_clear", "center_clear", "last_blocks_water", "water_space_free", "water_region"}
    _require(isinstance(values, dict) and values.keys() <= allowed and all(
        _id(v) if k == "water_region" else type(v) is bool for k, v in values.items()),
        "unexpected guest conditions")
    return values.copy()


def _available(area, items):
    """A verified candidate suffices. Do not turn an incomplete check into a negative."""
    chairs = area == "seats"
    check = (dict(color="black", empty=True, wheeled=True, rear_access_clear=True, aligned_behind=True)
             if chairs else dict(kind="water_bottle"))
    eligible, uncertain = [], False
    for item in items.values():
        if item["slot"] != ("staging" if chairs else "supply"):
            continue
        if any(type(item.get(k)) is type(v) and item[k] != v for k, v in check.items()):
            continue
        if all(type(item.get(k)) is type(v) and item[k] == v for k, v in check.items()):
            eligible.append(item["id"])
        else:
            uncertain = True
    return eligible, None if uncertain and not eligible else bool(eligible)


def _effect(view, state, prior):
    action = state["effect"]
    record = view.get("effect")
    if not record or not prior:
        return None
    event = next(e for e in reversed(state["log"]) if e["event"] == "request"
                 and e["request"]["call_id"] == action["call_id"])
    _require(isinstance(record, dict) and event["input_frame"] == prior["frame_id"]
             and all(record.get(k) == view[k] for k in ("run_id", "task_id"))
             and record.get("before") == prior["frame_id"] and record.get("after") == view["frame_id"]
             and record.get("action_id") == action["call_id"] == view["after_call"]
             and _id(record.get("source_ref")), "foreign guest effect")
    if record.get("verified") is not True or record.get("independent_of_executor") is not True:
        return None
    _require(record.get("hands_clear") is not False and record.get("protected_stationary") is not False,
             "unsafe guest placement")
    if record.get("hands_clear") is not True or record.get("protected_stationary") is not True:
        return None
    area = "seats" if action["skill"] == "place_seat" else "drinks"
    _require(record.get("item_id") in prior["eligible"][area]
             and _id(record.get("destination_id")), "unverified placement target")
    return area, record


def _station(area, view, binding, receipt, facts):
    chairs = area == "seats"
    rows = view.get("chairs" if chairs else "drinks")
    if not isinstance(rows, list) or view.get(area + "_visible") is not True:
        return False
    for item in rows:
        _require(isinstance(item, dict) and item.get("frame_ref") == view["frame_id"],
                 "foreign inventory frame")
        if (item.get("occluded") is not False or item.get("identity_verified") is not True
                or item.get("identity_method") not in ("physical_marker", "independent_review")
                or not _id(item.get("identity_ref"))):
            return False
    memory = binding["memory"]
    if receipt:
        slots = binding["layout"]["seat_slots" if chairs else "edge_slots"]
        _require(receipt["destination_id"] == next((s for s in slots if s not in memory[area]), None),
                 "unexpected placement slot")
    try:
        occupied, items, key = _inventory(binding["layout"], memory, view, area, receipt)
    except _Issue as error:
        if error.result["status"] == "needs_observation":
            return False
        raise ValueError(error.result["reason"]) from error
    if not chairs:
        regions = {uid: items[uid].get("region_id") for uid in occupied.values()}
        if not all(map(_id, regions.values())):
            return False
        _require(all(regions.get(uid) == r for uid, r in binding.get("regions", {}).items()),
                 "existing bottle changed region")
        if receipt:
            facts["water_placed_region"] = regions[receipt["item_id"]]
        elif regions:
            # A measured partial count can precede clarification. Never use
            # the location of an existing bottle as the requested region.
            if "water_region" not in facts and len(regions) == 3:
                return False
            _require(len(set(regions.values())) == 1 and (
                "water_region" not in facts or facts["water_region"] in regions.values()), "wrong bottle region")
        binding["regions"] = regions
    memory[area] = occupied
    memory[key] = sorted(set(memory.get(key, ())).union(items))
    if receipt and chairs:
        memory["pushed_ids"].append(receipt["item_id"])
    eligible, available = _available(area, items)
    binding["eligible"][area] = eligible
    if chairs:
        facts.update(seated=len(occupied), faces_screen=True, free_chair=available)
    else:
        facts.update(waters=len(occupied), water_available=available)
    if receipt:
        facts["seat_stable" if chairs else "water_stable"] = True
    return True


def accept_guest_view(port, view):
    """Consume a complete or partial task 01 view and return its field receipt.

    layout uses the guest_setup identifiers. Both inventories on ordinary
    views and the changed station on effect views need fresh instance proof.
    The independent effect record links the item and slot to the input frame
    and placement call. Unconfirmed progress never changes the inventory.
    """
    packet = _pending(port, "01", view, "frame_id")
    req, state = packet["request"], port.run.state
    tracking = state["guard_config"].get("guest_input", {})
    prior = tracking.get("binding")
    layout = view.get("layout")
    _require(view.get("method") == "independent_observation" and view.get("verified") is True
             and _id(view.get("source_ref")) and view["source_ref"] not in tracking.get("sources", {})
             and isinstance(layout, dict) and layout.get("drink_kind") == "water_bottle",
             "missing or repeated guest source or invalid layout")
    if prior:
        _require(digest(layout) == digest(prior["layout"]), "changed guest layout")
        binding = deepcopy(prior)
    else:
        binding = dict(layout=deepcopy(layout), memory={}, eligible={})
        try:
            _configure(layout, binding["memory"])
        except _Issue as error:
            raise ValueError(error.result["reason"]) from error
    facts = _conditions(view)
    effect = req["kind"] == "verify_effect"
    if effect:
        proof = _effect(view, state, prior)
        complete = proof is not None and _station(proof[0], view, binding, proof[1], facts)
    else:
        _require("effect" not in view, "unexpected guest effect")
        chairs = _station("seats", view, binding, None, facts)
        water = _station("drinks", view, binding, None, facts)
        complete = chairs and water
    selected = {k: v for k, v in facts.items() if k in req["fields"] and v is not None}
    fingerprint = digest(view)
    result = _send(port, packet, view, view["frame_id"], selected)
    tracking.setdefault("sources", {})[view["source_ref"]] = fingerprint
    if complete and (not effect or req["after_call"] in state["actions_verified"]):
        binding["frame_id"] = view["frame_id"]
        tracking["binding"] = binding
    state["guard_config"]["guest_input"] = tracking
    return result
