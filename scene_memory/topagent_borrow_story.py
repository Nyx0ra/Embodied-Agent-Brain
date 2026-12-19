"""Review 619 borrowed-cup memory, return, and empty-cup gesture."""
from .action_evidence import _id
from .cup_memory_trial import COLORS, SLOTS, choose, remember
from .topagent_effect import _external
from .topagent_memory import _visible, reviewed_identity
from .topagent_protection import matches_protected_action
from .v6_log import _matches


def _item(data, info, table, *, noun):
    if not reviewed_identity(data, info):
        return None
    local = info.get("object_id")
    if not _visible(data, local):
        return None
    obj = data["objects"][local]
    if not _external(obj) or not _matches(obj, noun=noun, on=table, placement_status="direct"):
        return None
    return dict(info, color=obj.get("color"))


def _view(row):
    """Read only independently reviewed, directly supported table occupants."""
    data, facts, station = row["data"], row["facts"], row["station_id"]
    table = facts.get("table_id")
    raw = facts.get("cups")
    if (not _id(station) or data.get("robot_station", station) != station
            or facts.get("cup_area_visibility") != "full" or not _id(row.get("review_ref"))
            or not _id(facts.get("table_instance_id"))
            or not _id(facts.get("viewpoint")) or not isinstance(raw, dict) or set(raw) != set(SLOTS)
            or not _visible(data, table) or not _matches(data["objects"][table], noun="table")):
        return None
    cups = {}
    for slot, info in raw.items():
        if info is None:
            continue
        item = _item(data, info, table, noun="cup")
        if (not item or item.get("stable") is not True or item["color"] not in COLORS.values()
                or item["color"] in cups
                or any(old["instance_id"] == item["instance_id"] for old in cups.values())):
            return None
        cups[item["color"]] = dict(item, slot=slot)
    if {v["object_id"] for v in cups.values()} != {oid for oid, obj in data["objects"].items()
                                                     if _matches(obj, noun="cup", on=table)}:
        return None
    bowl = _item(data, facts.get("bowl"), table, noun="bowl")
    if bowl is not None and (bowl["color"] != "pink" or bowl["instance_id"] in {v["instance_id"] for v in cups.values()}):
        bowl = None
    code = "".join(next((c for c, color in COLORS.items() if color in cups and cups[color]["slot"] == slot), "0")
                   for slot in SLOTS)
    return dict(cups=cups, bowl=bowl, code=code, table=facts["table_instance_id"], viewpoint=facts["viewpoint"])


def _process(row, expected, item, used_refs, stations, *, receiver=None):
    """Check an ordered set of independently cited observations for this call."""
    action, facts, data = row["action"], row["facts"], row["data"]
    if facts.get("interrupted") is True or facts.get("protected_stationary") is False:
        return False, "cup_process_interrupted_or_protection_failed"
    if facts.get("interrupted") is not False or facts.get("protected_stationary") is not True:
        return None, "continuous_protected_cup_review_required"
    moved = facts.get("moved_object_ids")
    if moved is not None and moved != [item]:
        return False, "unexpected_demo_object_movement"
    process = facts.get("process")
    if not isinstance(process, list) or len(process) != len(expected) or moved is None:
        return None, "independent_cup_process_required"
    control = action["control"]
    last = control["operation_start_ns"]
    sources = used_refs | {data["evidence_ref"], row["review_ref"]}
    if receiver is not None and not _id(receiver):
        return None, "receiver_identity_required"
    for event, (kind, place) in zip(process, expected):
        if (not _external(event) or event.get("independent_of_executor") is not True
                or not _id(event.get("source_ref")) or event["source_ref"] in sources):
            return None, "independent_cup_process_required"
        stamp = event.get("exposure_ns")
        if (not _matches(event, call_id=action["call_id"], clock_id=control["clock_id"],
                         run_id=data["run_id"], task_id=data["task_id"], map_version=data["map_version"])
                or type(stamp) is not int or not last < stamp <= control["execution_ended_ns"]):
            return None, "linked_ordered_cup_process_required"
        station = stations[place][0] if place != "transit" else "transit"
        if not _matches(event, kind=kind, station_id=station, item_id=item):
            return False, "cup_process_identity_or_sequence_conflict"
        if kind == "tilted_toward_receiver" and not _matches(event, receiver_id=receiver):
            return False, "tilt_receiver_conflict"
        sources.add(event["source_ref"])
        last = stamp
    if expected == _RETRIEVE:
        interval = process[1].get("interval_ns")
        if (process[1].get("continuous") is not True or not isinstance(interval, list) or len(interval) != 2
                or any(type(ns) is not int for ns in interval)
                or not control["operation_start_ns"] <= interval[0] <= process[0]["exposure_ns"]
                or not process[2]["exposure_ns"] <= interval[1] <= control["execution_ended_ns"]):
            return None, "continuous_in_transit_hold_required"
    used_refs.update(sources)
    return True, "cup_process_confirmed"


def _candidate(skill, target, bindings, reason):
    return dict(decision="review_action", reason=reason, next_skill=skill,
                target=target["instance_id"], bindings=bindings)


def _home_candidate(view, facts, cup):
    if facts.get("hands_clear") is not True:
        return dict(decision="observe", reason="clear_hands_required", station="home")
    if cup.get("empty") is not True or cup.get("interior_visible") is not True:
        return dict(decision="pause" if cup.get("empty") is False else "observe",
                    reason="empty_cup_required", station="home")
    bowl = view["bowl"]
    if not bowl or not _id(bowl.get("position")):
        return dict(decision="observe", reason="pink_bowl_position_required", station="home")
    if bowl["position"] != "center":
        if facts.get("bowl_center_free") is not True:
            return dict(decision="observe", reason="center_bowl_place_required", station="home")
        return _candidate("place_demo_bowl", bowl, dict(bowl_id=bowl["object_id"]), "center_pink_bowl")
    if bowl.get("stable") is not True or facts.get("pour_space_clear") is not True:
        return dict(decision="observe", reason="pour_clearance_and_bowl_support_required", station="home")
    return _candidate("tilt_empty", cup, dict(cup_id=cup["object_id"], bowl_id=bowl["object_id"]),
                      "tilt_selected_empty_cup")


_RETRIEVE = (("grasp_stable", "small"), ("held_in_transit", "transit"),
             ("arrived_holding_still", "home"), ("released_to_table", "home"))
_TILT = (("grasp_stable", "home"), ("tilted_toward_receiver", "home"),
         ("upright_in_hand", "home"), ("released_to_table", "home"))


def review_borrow(rows):
    """Resolve the borrowed cup from departure, then validate the actual used instance."""
    confirmed, stations, used_refs = [], {}, set()
    memory = protected_id = target_id = bowl_id = None
    protection = {}
    expected_id = None
    phase = "departure"
    result = dict(decision="observe", reason="departure_cup_inventory_required", station="home")

    def finish(decision, reason, **details):
        return dict(decision=decision, reason=reason, confirmed=confirmed.copy(), memory=memory,
                    **(dict(protection=protection) if protection else {}), **details)

    for index, row in enumerate(rows):
        station, action, facts = row["stage"], row["action"], row["facts"]
        # Retrieval starts at the small table and ends with a new home view.
        retrieving = phase == "small" and action is not None and action["skill"] == "retrieve_cup"
        assisted = phase == "long" and station == "home" and action is None and facts.get("assistance") == "manual_return"
        expected = "home" if retrieving or assisted or phase in ("departure", "demo") else phase
        if station != expected:
            if action:
                return finish("pause", "cup_action_at_wrong_station", failure=True)
            if result.get("decision") == "review_action":
                result = dict(decision="observe", reason="recheck_cup_at_expected_station", station=expected)
            continue
        previous_id = rows[index - 1]["observation_id"] if index else None
        legacy_ref = (protection["observations"].get(previous_id)
                      if protection and action and action["skill"] == "tilt_empty" else None)
        if action and (result.get("decision") != "review_action"
                       or action["skill"] != result["next_skill"]
                       or not matches_protected_action(action["args"], result["bindings"],
                                                       legacy_protected_id=legacy_ref)):
            if result.get("decision") == "review_action":
                return finish("pause", "unexpected_borrow_action", failure=True)
            return finish("observe", "cup_action_precheck_required", station=expected)
        view = _view(row)
        if view is None:
            if action:
                return finish("observe", "current_cup_inventory_required", station=station)
            result = dict(decision="observe", reason="current_cup_inventory_required", station=station)
            continue
        location = (row["station_id"], view["table"], view["viewpoint"])
        if (stations.setdefault(station, location) != location
                or any(other != station and (physical == location[0] or table == location[1])
                       for other, (physical, table, _) in stations.items())):
            return finish("clarify", "cup_station_or_view_changed")
        if phase == "departure":
            memory = remember(view["code"])
            if not memory:
                result = dict(decision="clarify", reason="departure_missing_cup_unclear", station="home")
                continue
            protected = view["cups"][memory["protected"]]
            protected_id = protected["instance_id"]
            registry = facts.get("cup_ids")
            if registry is not None:
                if (not isinstance(registry, dict) or set(registry) != set(COLORS.values())
                        or not all(map(_id, registry.values())) or len(set(registry.values())) != 2
                        or registry[memory["protected"]] != protected_id or not _id(facts.get("cup_registry_ref"))):
                    return finish("clarify", "departure_cup_registry_conflict")
                expected_id = registry[memory["target"]]
            protection = dict(instance_id=protected_id, color=memory["protected"],
                              observations={row["observation_id"]: protected["object_id"]})
            bowl_id = view["bowl"]["instance_id"] if view["bowl"] else None
            phase = "long"
            result = dict(decision="observe", reason="check_long_table_for_borrowed_cup", station="long",
                          color=memory["target"])
            continue
        cup = view["cups"].get(memory["target"])
        protected = view["cups"].get(memory["protected"])
        if cup and expected_id and cup["instance_id"] != expected_id and phase != "demo":
            return finish("pause" if action else "clarify", "borrowed_cup_instance_changed",
                          **({"failure": True} if action else {}))
        if assisted:
            selection = choose(memory, view["code"])
            if not selection or not protected or not cup or protected["instance_id"] != protected_id:
                return finish("clarify", "assisted_return_cup_or_slot_conflict")
            protection["observations"][row["observation_id"]] = protected["object_id"]
            return finish("report", "assisted_memory_choice_only", assisted_return=True,
                          target=cup["instance_id"], selected_slot=selection["selected"],
                          protected=protected_id)
        if station in ("long", "small"):
            if protected or (cup and cup["instance_id"] == protected_id):
                return finish("clarify", "borrowed_cup_identity_conflict")
            if cup and not expected_id:
                # Departure colour is a search cue only. An observer may also
                # identify the borrowed instance from a later independent record.
                if (_id(facts.get("cup_registry_ref")) and _matches(
                        facts.get("cup_ids"), **{memory["protected"]: protected_id,
                                               memory["target"]: cup["instance_id"]})):
                    expected_id = cup["instance_id"]
                else:
                    result = dict(decision="observe", reason="borrowed_instance_link_required", station=station)
                    continue
            if station == "long":
                if cup:
                    return finish("report", "borrowed_cup_found_on_long_table", station="long",
                                  target=cup["instance_id"], color=memory["target"])
                phase = "small"
                result = dict(decision="observe", reason="check_small_table_for_borrowed_cup", station="small")
            elif cup is None:
                result = dict(decision="clarify", reason="borrowed_cup_not_found", station="small")
            elif target_id not in (None, cup["instance_id"]):
                return finish("clarify", "borrowed_cup_instance_changed")
            else:
                target_id = cup["instance_id"]
                if (cup.get("empty") is True and cup.get("interior_visible") is True
                        and facts.get("hands_clear") is True):
                    result = _candidate("retrieve_cup", cup, dict(cup_id=cup["object_id"]), "retrieve_bound_empty_cup")
                else:
                    result = dict(decision="pause" if cup.get("empty") is False else "observe",
                                  reason="empty_cup_and_clear_hands_required", station="small")
            continue
        if not cup or not protected:
            if action:
                return finish("observe", "both_home_cups_required", station="home")
            result = dict(decision="observe", reason="both_home_cups_required", station="home")
            continue
        if not choose(memory, view["code"]) or cup["instance_id"] != target_id or protected["instance_id"] != protected_id:
            return finish("pause" if action else "clarify", "home_cup_identity_or_slot_conflict",
                          **({"failure": True} if action else {}))
        if facts.get("protected_stationary") is not True:
            if facts.get("protected_stationary") is False:
                return finish("pause", "protected_cup_moved", **({"failure": True} if action else {}))
            if action:
                return finish("observe", "protected_cup_process_required", station="home")
            result = dict(decision="observe", reason="protected_cup_process_required", station="home")
            continue
        protection["observations"][row["observation_id"]] = protected["object_id"]
        bowl = view["bowl"]
        if bowl and bowl_id not in (None, bowl["instance_id"]):
            return finish("pause" if action else "clarify", "pink_bowl_instance_changed",
                          **({"failure": True} if action else {}))
        if bowl:
            bowl_id = bowl["instance_id"]
        if action:
            if facts.get("hands_clear") is False or cup.get("upright") is False:
                return finish("pause", "cup_terminal_placement_failed", failure=True)
            if (facts.get("hands_clear") is not True or cup.get("upright") is not True
                    or row["data"].get("held") is not None):
                return finish("observe", "terminal_hands_and_upright_required", station="home")
            if retrieving:
                status, reason = _process(row, _RETRIEVE, target_id, used_refs, stations)
                if status is True:
                    arrival = row.get("navigation") or {}
                    process = facts["process"]
                    stopped = arrival.get("standstill_ns")
                    if (not _matches(arrival, clock_id=action["control"]["clock_id"], station_id=row["station_id"])
                            or type(stopped) is not int or type(arrival.get("arrived_ns")) is not int
                            or not process[1]["exposure_ns"] <= arrival["arrived_ns"] <= stopped
                            < process[2]["exposure_ns"]):
                        status, reason = None, "arrival_and_standstill_before_release_required"
            elif action["skill"] == "place_demo_bowl":
                if bowl is None or bowl.get("position") is None:
                    return finish("observe", "bowl_terminal_position_required", station="home")
                if bowl.get("position") != "center" or bowl.get("stable") is False:
                    return finish("pause", "bowl_centering_failed", failure=True)
                if bowl.get("stable") is not True:
                    return finish("observe", "bowl_terminal_stability_required", station="home")
                status, reason = _process(row, (("bowl_released_to_center", "home"),), bowl_id, used_refs, stations)
            else:
                if not bowl or bowl.get("position") != "center" or bowl.get("stable") is not True:
                    return finish("observe", "centered_bowl_and_terminal_cups_required", station="home")
                status, reason = _process(row, _TILT, target_id, used_refs, stations, receiver=bowl_id)
            if status is not True:
                if status is False:
                    return finish("pause", reason, failure=True)
                return finish("observe", reason, station="home")
            confirmed.append(action["call_id"])
            phase = "demo"
            if action["skill"] == "tilt_empty":
                return finish("complete", "empty_cup_gesture_verified", target=target_id, protected=protected_id)
            result = dict(decision="observe", reason="fresh_home_cup_and_receiver_review_required", station="home")
            continue
        result = _home_candidate(view, facts, cup)
    return finish(**result)
