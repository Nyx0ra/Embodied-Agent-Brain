"""Review task 01 against authenticated TopAgent observations in host order."""
from .action_evidence import _id
from .guest_setup import _FIELDS, _STATIONS, _Issue, _configure, _inventory, _next, _require


_SKILL = {"seats": "place_seat", "drinks": "place_water"}
_ROLE = {"seats": "chair_id", "drinks": "water_id"}


def _review(confirmed, state, decision, reason, **details):
    return dict(decision=decision, reason=reason, confirmed=list(confirmed),
                seats=dict(state.get("seats", {})), drinks=dict(state.get("drinks", {})),
                substitution=state.get("substitute", False), **details)


def _station_inventory(row, area, drink_kind):
    """Keep the existing station inventory schema and require native object linkage."""
    view = row["facts"]
    key = "chairs" if area == "seats" else "drinks"
    if not isinstance(view.get(key), list):
        raise _Issue("needs_observation", "incomplete_inventory", key)
    linked = []
    objects = row["data"]["objects"]
    used = set()
    for item in view[key]:
        if not isinstance(item, dict):
            raise _Issue("needs_observation", "object_unresolved", key)
        local = item.get("object_id")
        obj = objects.get(local) if _id(local) else None
        if (not isinstance(obj, dict) or not _id(item.get("id")) or item["id"] in objects
                or item.get("occluded") is not False or obj.get("occluded", False) is not False
                or obj.get("visible", True) is not True or obj.get("inside") or obj.get("held_by")
                or item.get("identity_method") not in ("physical_marker", "independent_review")
                or not _id(item.get("identity_ref"))):
            raise _Issue("needs_observation", "object_identity_unresolved", key)
        if local in used:
            raise _Issue("blocked", "duplicate_frame_object")
        used.add(local)
        noun = obj.get("noun", obj.get("label"))
        if area == "seats":
            if noun not in ("chair", "seat", "office chair"):
                raise _Issue("blocked", "chair_category_conflict")
            if obj.get("color") and item.get("color") and obj["color"] != item["color"]:
                raise _Issue("blocked", "chair_identity_conflict")
        elif item.get("kind") == drink_kind:
            allowed = ("cup",) if drink_kind == "cup" else ("water bottle", "bottle")
            if noun not in allowed:
                raise _Issue("blocked", "drink_category_conflict")
            if drink_kind == "water_bottle" and (item.get("potable_verified") is not True
                                                 or not _id(item.get("contents_ref"))):
                if item.get("slot") != "supply":
                    raise _Issue("needs_observation", "water_contents_unverified", "contents_ref")
                item = dict(item, kind=None)
        linked.append(item)
    return dict(view, **{key: linked})


def _question(row):
    data = row["data"]
    return dict(run_id=data["run_id"], task_id=data["task_id"], observation_id=row["observation_id"],
                after_call_id=data.get("after_call_id"))


def _drink_region(layout, memory, view, row, answer):
    """Check the placement region as well as the stock before offering a drink."""
    _require(view, "center_clear")
    if not memory["drinks"] or len(memory["drinks"]) < len(layout["edge_slots"]):
        observed = view.get("water_region")
        if not _id(observed):
            return dict(status="clarify" if not answer else "needs_observation",
                        reason="water_region_required", required=["water_region"], question=_question(row))
        if answer and observed != answer:
            raise _Issue("blocked", "clarified_water_region_conflict")
        regions = {item.get("region_id") for item in view["drinks"] if item["slot"] in memory["drinks"]}
        if regions - {observed}:
            raise _Issue("blocked", "drink_region_conflict")
    return None


def _next_decision(layout, state, view, items, region):
    area = state["stage"]
    result = _next(layout, state, view, items)
    if result["status"] == "needs_observation":
        return dict(decision="observe", reason=result["reason"], station_id=result["station_id"],
                    missing=result["required"])
    action = result["action"]
    bindings = {_ROLE[area]: items[action["item_id"]]["object_id"], "destination": action["destination_id"]}
    if area == "drinks":
        bindings["region"] = region
    return dict(decision="review_action", reason=result["reason"], next_skill=_SKILL[area],
                target=action["item_id"], bindings=bindings)


def review_guest(rows, *, layout=None, clarification=None, drink_kind="water_bottle"):
    """Check each directly observed seat and drink, retaining verified progress.

    Facts use guest_setup station fields. Physical items also carry object_id,
    identity_method and identity_ref. Drinking water requires independently
    identified contents. The optional clarification supplies intent only.
    """
    confirmed, state = [], {}
    if not rows:
        return _review(confirmed, state, "observe", "guest_site_observation_required")
    configured = layout
    start = 0
    if configured is None:
        for start, row in enumerate(rows):
            if row.get("action"):
                return _review(confirmed, state, "pause", "guest_action_without_layout", failure=True)
            configured = row["facts"].get("layout")
            if configured is not None:
                break
    if not isinstance(configured, dict):
        return _review(confirmed, state, "observe", "guest_layout_required", missing=["layout"])
    if configured.get("drink_kind", drink_kind) != drink_kind:
        return _review(confirmed, state, "pause", "guest_goal_configuration_conflict")
    layout = dict(configured, drink_kind=drink_kind)
    previous, answer = None, None
    drink_locations = {}
    try:
        _configure(layout, state)
    except _Issue as issue:
        return _review(confirmed, state, "pause", issue.result["reason"], missing=issue.result["required"])
    for row in rows[start:]:
        action, view = row.get("action"), row["facts"]
        area = state["stage"]
        station = layout[_STATIONS[area]]
        try:
            if row.get("station_id") != station:
                if action:
                    raise _Issue("blocked", "guest_action_at_wrong_station")
                previous = dict(decision="observe", reason="inspect_" + area, station_id=station, missing=_FIELDS[area])
                continue
            if (view.get("method") != "independent_observation" or not _id(view.get("source_ref"))
                    or view.get("assistance") is not None):
                raise _Issue("needs_observation", "independent_guest_observation_required", "source_ref")
            if state["seats"] or state["drinks"] or action:
                _require(view, "protected_stationary")
            if area == "entry":
                if action:
                    raise _Issue("blocked", "unexpected_guest_action_at_entry")
                for name in ("seats", "drinks"):
                    checked_view = _station_inventory(row, name, drink_kind)
                    _inventory(layout, state, checked_view, name, None)
                if any(item.get("region_id") != drink_locations.get(item["id"])
                       for item in checked_view["drinks"] if item["id"] in drink_locations):
                    raise _Issue("blocked", "drink_region_changed")
                _require(view, "center_clear")
                _require(view, "entry_clear")
                previous = dict(decision="complete", reason="guest_setup_confirmed")
                continue
            checked_view = _station_inventory(row, area, drink_kind)
            receipt = None
            if action:
                if (not previous or previous.get("decision") != "review_action"
                        or action["skill"] != previous["next_skill"] or action["args"] != previous["bindings"]):
                    raise _Issue("blocked", "guest_action_binding_conflict")
                _require(view, "hands_clear")
                receipt = dict(item_id=previous["target"], destination_id=previous["bindings"]["destination"])
            occupied, items, key = _inventory(layout, state, checked_view, area, receipt)
            if receipt and occupied.get(receipt["destination_id"]) != receipt["item_id"]:
                raise _Issue("blocked", "guest_placement_not_observed")
            if area == "drinks":
                locations = {uid: items[uid].get("region_id") for uid in occupied.values()}
                if not all(map(_id, locations.values())):
                    raise _Issue("needs_observation", "drink_region_unobserved", "region_id")
                if any(locations.get(uid) != region for uid, region in drink_locations.items()):
                    raise _Issue("blocked", "drink_region_changed")
                if receipt and locations[receipt["item_id"]] != previous["bindings"]["region"]:
                    raise _Issue("blocked", "drink_placed_in_wrong_region")
                drink_locations = locations
            state[area], state[key] = occupied, sorted(set(state.get(key, ())).union(items))
            if receipt:
                if area == "seats":
                    state["pushed_ids"].append(receipt["item_id"])
                confirmed.append(action["call_id"])
            if area == "drinks":
                region_check = _drink_region(layout, state, checked_view, row, answer)
                if region_check:
                    if region_check["status"] == "clarify" and clarification:
                        question = region_check["question"]
                        if (not isinstance(clarification, dict) or not _id(clarification.get("region_id"))
                                or any(k not in clarification or clarification[k] != v for k, v in question.items())):
                            return _review(confirmed, state, "pause", "water_clarification_scope_conflict",
                                           question=question)
                        answer = clarification["region_id"]
                        previous = dict(decision="observe", reason="fresh_view_after_water_clarification",
                                        station_id=station, missing=["water_region", "free_edge_slots"])
                        continue
                    if not answer:
                        return _review(confirmed, state, "clarify", region_check["reason"], question=region_check["question"],
                                       station_id=station, missing=region_check["required"])
                    raise _Issue("needs_observation", region_check["reason"], *region_check["required"])
            previous = _next_decision(layout, state, checked_view, items, view.get("water_region"))
        except _Issue as issue:
            result = issue.result
            pending_effect = action and action["call_id"] not in confirmed
            if result["status"] == "blocked":
                return _review(confirmed, state, "pause", result["reason"], **({"failure": True} if pending_effect else {}))
            previous = dict(decision="observe", reason=result["reason"], station_id=station, missing=result["required"])
            if pending_effect:
                break
    return _review(confirmed, state, **previous)
