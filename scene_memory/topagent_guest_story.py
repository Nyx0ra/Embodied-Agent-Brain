"""Review task 01 against authenticated TopAgent observations in host order."""
from .action_evidence import _id
from .guest_setup import _FIELDS, _STATIONS, _Issue, _configure, _inventory, _next, _require
from .topagent_effect import _external
from .v6_log import _matches


_SKILL = {"seats": "place_seat", "drinks": "place_water"}
_ROLE = {"seats": "chair_id", "drinks": "water_id"}
REGION_QUESTION = "请确认饮水应摆在哪个区域？请回复区域名称。"


def _review(confirmed, state, decision, reason, **details):
    return dict(decision=decision, reason=reason, confirmed=list(confirmed),
                seats=dict(state.get("seats", {})), drinks=dict(state.get("drinks", {})),
                substitution=state.get("substitute", False), **details)


def _current_identity(item, obj):
    if (not _external(item) or not _external(obj) or not _id(item.get("id"))
            or item.get("identity_method") not in ("physical_marker", "independent_review")
            or not _id(item.get("identity_ref"))):
        return False
    for record in (item, obj):
        if (record.get("identity_verified", True) is not True
                or record.get("instance_id", item["id"]) != item["id"]
                or record.get("occluded", False) is not False or record.get("visible", True) is not True
                or record.get("inside") or record.get("held_by")):
            return False
    return True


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
        if (not _current_identity(item, obj) or item["id"] in objects or item.get("occluded") is not False):
            raise _Issue("needs_observation", "object_identity_unresolved", key)
        if local in used:
            raise _Issue("blocked", "duplicate_frame_object")
        used.add(local)
        if any(not _matches(obj, **{k: item[k]}) for k in (
                "stable", "empty", "wheeled", "faces", "rear_access_clear", "aligned_behind",
                "upright", "region_id", "slot", "sealed", "potable_verified") if k in item and k in obj):
            raise _Issue("blocked", "guest_object_facts_conflict", key)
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
            if drink_kind == "water_bottle" and (
                    item.get("potable_verified") is not True or item.get("sealed") is not True
                    or item.get("empty") is not False or obj.get("empty") is True
                    or obj.get("sealed") is False or not _id(item.get("contents_ref"))):
                if item.get("slot") != "supply":
                    raise _Issue("needs_observation", "water_contents_unverified", "contents_ref")
                item = dict(item, kind=None)
        linked.append(item)
    return dict(view, **{key: linked})


def _screens(row, layout):
    """Two identifiers in a layout do not establish a current orientation reference."""
    screens = row["facts"].get("screens")
    if not isinstance(screens, list) or len(screens) != 2:
        raise _Issue("needs_observation", "both_screen_references_required", "screens")
    seen, refs = set(), set()
    for screen in screens:
        if not isinstance(screen, dict) or not all(_id(screen.get(k)) for k in ("id", "object_id", "identity_ref")):
            raise _Issue("needs_observation", "screen_identity_required", "screens")
        obj = row["data"]["objects"].get(screen["object_id"], {})
        if (screen["id"] not in layout["screen_ids"] or screen["id"] in seen or screen["object_id"] in refs
                or screen["id"] in row["data"]["objects"]):
            raise _Issue("blocked", "different_screen_reference")
        if (not _current_identity(screen, obj)
                or obj.get("noun", obj.get("label")) not in ("screen", "monitor", "display")):
            raise _Issue("needs_observation", "screen_visibility_required", "screens")
        seen.add(screen["id"])
        refs.add(screen["object_id"])


def _route(row, state):
    """Do not reuse a path checked before a seat moved or a station changed."""
    route = row["facts"].get("route")
    if (not _external(route) or not _matches(route, observation_id=row["observation_id"], station_id=row["station_id"],
                     seats=state["seats"]) or not _id(route.get("source_ref"))):
        raise _Issue("needs_observation", "recheck_route_for_current_seating", "route")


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


def review_guest(rows, *, layout=None, clarification=None, drink_kind="water_bottle", party_size=3):
    """Check each directly observed seat and drink, retaining verified progress.

    Facts use guest_setup station fields. Physical items also carry object_id,
    identity_method and identity_ref. Drinking water requires independently
    identified contents. The optional clarification supplies intent only.
    A variant count must be provided by the caller, never inferred from fewer visible slots.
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
        _configure(layout, state, party_size=party_size)
    except _Issue as issue:
        return _review(confirmed, state, "pause", issue.result["reason"], missing=issue.result["required"])
    for row in rows[start:]:
        action, view = row.get("action"), row["facts"]
        area = state["stage"]
        station = layout[_STATIONS[area]]
        try:
            observed_layout = view.get("layout")
            if observed_layout is not None and (not isinstance(observed_layout, dict)
                    or any(observed_layout.get(k) != layout[k] for k in
                           ("sofa_id", "desk_id", "entry_id", "screen_ids", "seat_slots", "edge_slots"))):
                raise _Issue("blocked", "guest_layout_changed_recheck_assignments")
            if row.get("station_id") != station:
                if action:
                    raise _Issue("blocked", "guest_action_at_wrong_station")
                previous = dict(decision="observe", reason="inspect_" + area, station_id=station, missing=_FIELDS[area])
                continue
            if (not _external(view) or view.get("method") != "independent_observation" or not _id(view.get("source_ref"))
                    or view.get("assistance") is not None):
                raise _Issue("needs_observation", "independent_guest_observation_required", "source_ref")
            if row["data"].get("held") is not None:
                raise _Issue("blocked", "guest_hands_occupied")
            if "hands_clear" in view:
                _require(view, "hands_clear")
            if state["seats"] or state["drinks"] or action:
                _require(view, "protected_stationary")
            if area in ("entry", "seats"):
                _screens(row, layout)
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
                _route(row, state)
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
            if area == "seats" or len(state["drinks"]) == len(layout["edge_slots"]):
                _route(row, state)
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
                                       question_text=REGION_QUESTION,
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
