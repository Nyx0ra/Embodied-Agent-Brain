"""Review 619 borrowed-cup memory, return, and empty-cup gesture.

The phone trials supply two colour windows only. They never enter the
live inventory, physical identity registry or action history.
"""
import re

from .action_evidence import _id
from .cup_memory_trial import COLORS, SLOTS, choose, remember
from .station_frame import exposure_bounds
from .topagent_effect import _external
from .topagent_memory import _visible, reviewed_identity
from .topagent_protection import matches_protected_action
from .v6_log import _matches


def review_phone_borrow(record):
    """Consume the two hash-checked windows returned by the 619 archive reader.

    Only the departure and final layouts feed the story's remember/choose
    pair. Video digests check that the comparison uses distinct recordings.
    No historic target, expected answer, clip name or order selects a cup.
    """
    report = dict(decision="observe", reason="two_distinct_phone_trials_required",
                  assisted_return=True, confirmed=[], trials={}, execution_authorized=False,
                  sent=False, physical_result_verified=False)
    if not _matches(record, execution_authorized=False, sent=False, physical_result_verified=False):
        return report
    trials = record.get("trials")
    if not isinstance(trials, dict) or len(trials) != 2:
        return report
    videos, layouts, selections = set(), set(), {}
    for key, trial in trials.items():
        video = trial.get("video_sha256") if isinstance(trial, dict) else None
        if not _id(video) or not re.fullmatch("[0-9a-f]{64}", video) or video in videos:
            return report
        videos.add(video)
        returned = trial.get("returned")
        choice = choose(remember(trial.get("departure")), returned)
        if not choice:
            return dict(report, reason="phone_departure_and_return_layouts_required")
        layouts.add(returned)
        selections[key] = dict(choice, without_departure=choose(None, returned))
    if len(layouts) != 1 or len({v["target"] for v in selections.values()}) != 2:
        return dict(report, reason="matching_layouts_and_opposite_departures_required")
    return dict(report, decision="report", reason="assisted_memory_choice_only", trials=selections)


class _Conflict(ValueError):
    """Two linked records in the same frame disagree about a physical fact."""


def _independent(record):
    return (_external(record) and record.get("source_kind") != "executor"
            and record.get("independent_of_executor", True) is True)


def _check_instance(obj, expected):
    if obj.get("instance_id") not in (None, expected) or obj.get("identity_verified") is False:
        raise _Conflict("cup_inventory_identity_conflict")


def _item(data, info, table, *, noun):
    if not _independent(info) or not reviewed_identity(data, info):
        return None
    local = info.get("object_id")
    if not _visible(data, local):
        return None
    obj = data["objects"][local]
    if (not _independent(obj) or not _matches(obj, noun=noun, on=table, placement_status="direct")
            or any(r.get("clipped", False) is not False or r.get("truncated", False) is not False
                   for r in (obj, info))
            or info.get("visible", True) is not True or info.get("occluded", False) is not False
            or obj.get("station", data.get("robot_station")) != data.get("robot_station")):
        return None
    _check_instance(obj, info["instance_id"])
    # A negative or contradictory object fact vetoes the independent review.
    # The detector alone can never fill a missing positive review.
    for key in ("color", "empty", "interior_visible", "upright", "stable", "position"):
        if obj.get(key) is not None and info.get(key) is not None and not _matches(info, **{key: obj[key]}):
            raise _Conflict("cup_inventory_fact_conflict")
    return dict(info, color=obj.get("color"),
                motion_detected=info.get("motion_detected") is True or obj.get("motion_detected") is True)


def _accounted_for(row, cups, pair):
    """Unresolved support and unreviewed lookalikes cannot prove an empty search area."""
    data, facts = row["data"], row["facts"]
    table, objects = facts["table_id"], data["objects"]
    bound = {v["object_id"] for v in cups.values()}
    others = set()
    for oid, obj in objects.items():
        if oid in bound or obj.get("noun") not in ("cup", "paper cup"):
            continue
        support = obj.get("on")
        if (support != table and _visible(data, support) and obj.get("placement_status") == "direct"
                and _matches(objects[support], noun="table")):
            continue
        others.add(oid)
    excluded = facts.get("excluded_cups", {})
    if not isinstance(excluded, dict) or set(excluded) != others or (others and row["stage"] == "home"):
        return False
    known = set(pair) | {v["instance_id"] for v in cups.values()}
    for oid, evidence in excluded.items():
        obj = objects[oid]
        if (not _independent(evidence) or not _id(evidence.get("source_ref"))
                or not _matches(evidence, object_id=oid, verified=True, independent_of_executor=True)
                or not _visible(data, oid) or obj.get("visible", True) is not True
                or obj.get("clipped", False) is not False or not _independent(obj)):
            return False
        if obj.get("instance_id") is not None and obj["instance_id"] in known:
            raise _Conflict("borrowed_cup_excluded_from_search")
        if _matches(evidence, kind="paper_stack", material="paper", stacked=True):
            if obj.get("material", "paper") != "paper" or obj.get("stacked", True) is not True:
                return False
        elif (evidence.get("kind") == "other_cup" and None not in pair
              and reviewed_identity(data, evidence) and evidence["instance_id"] not in known):
            _check_instance(obj, evidence["instance_id"])
            known.add(evidence["instance_id"])
        else:
            return False
    return True


def _view(row, pair):
    """Read only independently reviewed, directly supported table occupants."""
    data, facts, station = row["data"], row["facts"], row["station_id"]
    table = facts.get("table_id")
    raw = facts.get("cups")
    if (not _independent(facts) or not _id(station) or data.get("robot_station", station) != station
            or facts.get("cup_area_visibility") != "full" or not _id(row.get("review_ref"))
            or not _id(facts.get("table_instance_id"))
            or not _id(facts.get("viewpoint")) or not isinstance(raw, dict) or set(raw) != set(SLOTS)
            or not _visible(data, table) or not _matches(data["objects"][table], noun="table")
            or data["objects"][table].get("visible", True) is not True
            or not _independent(data["objects"][table])
            or data["objects"][table].get("station", station) != station):
        return None
    _check_instance(data["objects"][table], facts["table_instance_id"])
    cups = {}
    for slot, info in raw.items():
        if info is None:
            continue
        item = _item(data, info, table, noun="cup")
        if (not item or item["color"] not in COLORS.values()
                or item["color"] in cups
                or any(old["instance_id"] == item["instance_id"] for old in cups.values())):
            return None
        # An explicit unstable landing is a failed effect, not missing coverage.
        if item.get("stable") is not True and not (row["action"] and item.get("stable") is False):
            return None
        if data["objects"][item["object_id"]].get("slot", slot) != slot:
            raise _Conflict("cup_inventory_slot_conflict")
        cups[item["color"]] = dict(item, slot=slot)
    if not _accounted_for(row, cups, pair):
        return None
    bowl = _item(data, facts.get("bowl"), table, noun="bowl")
    if bowl is not None and (bowl["color"] != "pink" or bowl["instance_id"] in {v["instance_id"] for v in cups.values()}):
        bowl = None
    code = "".join(next((c for c, color in COLORS.items() if color in cups and cups[color]["slot"] == slot), "0")
                   for slot in SLOTS)
    return dict(cups=cups, bowl=bowl, code=code, table=facts["table_instance_id"], viewpoint=facts["viewpoint"])


def _linked_review(record, row, used_refs, **fields):
    data = row["data"]
    return (_independent(record) and _id(record.get("source_ref"))
            and record["source_ref"] not in used_refs
            and _matches(record, verified=True, independent_of_executor=True, **fields,
                         **{k: data[k] for k in ("run_id", "task_id", "clock_id", "map_version")}))


def _registered_pair(facts, memory, protected, expected):
    pair = facts["cup_ids"]
    return (isinstance(pair, dict) and set(pair) == set(COLORS.values())
            and _id(facts.get("cup_registry_ref")) and pair[memory["protected"]] == protected
            and _id(pair[memory["target"]]) and pair[memory["target"]] != protected
            and expected in (None, pair[memory["target"]]))


def _protected_interval(start, row, protected, used_refs):
    """Cover waiting, time away from home, and each movement without a gap."""
    record = row["facts"].get("protection_history")
    if not _linked_review(record, row, used_refs, item_id=protected, continuous=True,
                          identity_verified=True, visible=True, before=start["observation_id"],
                          after=row["observation_id"], table_instance_id=start["facts"]["table_instance_id"]):
        return None
    span = record.get("interval_ns")
    begin, end = start["data"], row["data"]
    first, last = exposure_bounds(begin), exposure_bounds(end)
    if (not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span)
            or not _matches(begin, **{k: end[k] for k in ("run_id", "task_id", "clock_id", "map_version")})
            or not 0 <= span[0] <= first[0] <= first[1] < last[0] <= last[1] <= span[1]):
        return None
    used_refs.add(record["source_ref"])
    moving = record.get("motion_detected")
    return not moving if type(moving) is bool else None


def _return_candidate(row, cup, home, memory, used_refs):
    """A positive pickup review needs a currently usable path and the original vacant slot."""
    facts = row["facts"]
    if (cup.get("empty") is not True or cup.get("interior_visible") is not True
            or cup.get("upright") is not True or facts.get("hands_clear") is not True
            or row["data"].get("held") is not None):
        return dict(decision="pause" if cup.get("empty") is False else "observe",
                    reason="empty_cup_and_clear_hands_required", station="small")
    route = facts.get("return_route")
    slot = next(slot for slot in SLOTS if slot != memory["fixed"])
    if not _linked_review(route, row, used_refs, observation_id=row["observation_id"],
                          item_id=cup["instance_id"], from_station=row["station_id"],
                          station_id=home[0], table_instance_id=home[1], destination=slot):
        return dict(decision="observe", reason="verified_return_to_original_slot_required", station="small")
    used_refs.add(route["source_ref"])
    required = ("carry_supported", "path_clear", "destination_free", "controlled_release")
    if any(route.get(k) is False for k in required):
        return dict(decision="report", reason="borrowed_cup_found_without_usable_return",
                    station="small", target=cup["instance_id"])
    if not all(route.get(k) is True for k in required):
        return dict(decision="observe", reason="return_route_and_landing_required", station="small")
    return _candidate("retrieve_cup", cup, dict(cup_id=cup["object_id"]), "retrieve_bound_empty_cup")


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
        if (not _independent(event) or event.get("independent_of_executor") is not True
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
        for field in _EVENT_FLAGS[kind]:
            if field in event and event[field] is not True:
                return (False if event[field] is False else None), "cup_process_event_conflict"
        if (event.get("interrupted", False) is not False or event.get("visible", True) is not True
                or event.get("identity_verified", True) is not True):
            return None, "continuous_visible_cup_process_required"
        sources.add(event["source_ref"])
        last = stamp
    if expected == _RETRIEVE:
        interval = process[1].get("interval_ns")
        if (process[1].get("continuous") is not True or not isinstance(interval, list) or len(interval) != 2
                or any(type(ns) is not int for ns in interval)
                or not control["operation_start_ns"] <= interval[0] <= process[0]["exposure_ns"]
                or not process[2]["exposure_ns"] <= interval[1] <= process[3]["exposure_ns"]):
            return None, "continuous_in_transit_hold_required"
    used_refs.update(sources)
    return True, "cup_process_confirmed"


def _candidate(skill, target, bindings, reason):
    return dict(decision="review_action", reason=reason, next_skill=skill,
                target=target["instance_id"], bindings=bindings)


def _home_candidate(view, row, cup):
    facts = row["facts"]
    if facts.get("hands_clear") is not True or row["data"].get("held") is not None:
        return dict(decision="observe", reason="clear_hands_required", station="home")
    if cup.get("empty") is not True or cup.get("interior_visible") is not True or cup.get("upright") is not True:
        return dict(decision="pause" if cup.get("empty") is False else "observe",
                    reason="empty_cup_required", station="home")
    bowl = view["bowl"]
    if (not bowl or bowl.get("position") not in ("center", "side", "left", "right", "off_center")
            or bowl.get("stable") is not True):
        return dict(decision="observe", reason="pink_bowl_position_required", station="home")
    if bowl["position"] != "center":
        if facts.get("bowl_center_free") is not True:
            return dict(decision="observe", reason="center_bowl_place_required", station="home")
        return _candidate("place_demo_bowl", bowl, dict(bowl_id=bowl["object_id"]), "center_pink_bowl")
    if facts.get("pour_space_clear") is not True:
        return dict(decision="observe", reason="pour_clearance_and_bowl_support_required", station="home")
    return _candidate("tilt_empty", cup, dict(cup_id=cup["object_id"], bowl_id=bowl["object_id"]),
                      "tilt_selected_empty_cup")


_RETRIEVE = (("grasp_stable", "small"), ("held_in_transit", "transit"),
             ("arrived_holding_still", "home"), ("released_to_table", "home"))
_TILT = (("grasp_stable", "home"), ("tilted_toward_receiver", "home"),
         ("upright_in_hand", "home"), ("released_to_table", "home"))
_EVENT_FLAGS = {"grasp_stable": ("holding", "stable"), "held_in_transit": ("holding",),
                "arrived_holding_still": ("holding", "still"),
                "tilted_toward_receiver": ("holding", "direction_verified"),
                "upright_in_hand": ("holding", "upright"),
                "released_to_table": ("released",), "bowl_released_to_center": ("released",)}


def review_borrow(rows):
    """Resolve the borrowed cup from departure, then validate the actual used instance.

    The route cites the current small-table view and original landing slot.
    Each protection interval starts at departure or the last verified effect,
    so an out-of-view cup and a matching final photo cannot fill a gap.
    """
    confirmed, stations = [], {}
    used_refs = {ref for row in rows for ref in (row["data"]["evidence_ref"], row["review_ref"])}
    memory = protected_id = target_id = bowl_id = None
    protection = {}
    expected_id = protection_start = None
    centered = False
    phase = "departure"
    result = dict(decision="observe", reason="departure_cup_inventory_required", station="home")

    def finish(decision, reason, **details):
        return dict(decision=decision, reason=reason, confirmed=confirmed.copy(), memory=memory,
                    **(dict(protection=protection) if protection else {}), **details)

    for index, row in enumerate(rows):
        station, action, facts = row["stage"], row["action"], row["facts"]
        if facts.get("protected_stationary") is False or facts.get("interrupted") is True:
            return finish("pause", "protected_cup_moved" if facts.get("protected_stationary") is False
                          else "cup_process_interrupted_or_protection_failed", **({"failure": True} if action else {}))
        if phase == "complete" and action:
            return finish("pause", "unexpected_action_after_empty_cup_gesture", failure=True)
        # Retrieval starts at the small table and ends with a new home view.
        retrieving = phase == "small" and action is not None and action["skill"] == "retrieve_cup"
        assisted = (phase in ("long", "small") and station == "home" and action is None
                    and facts.get("assistance") == "manual_return")
        if facts.get("assistance") is not None and not assisted:
            return finish("pause", "cup_manual_intervention_requires_separate_review",
                          **({"failure": True} if action else {}))
        expected = "home" if retrieving or assisted or phase in ("departure", "demo", "complete") else phase
        if station != expected:
            if action:
                return finish("pause", "cup_action_at_wrong_station", failure=True)
            if result.get("decision") in ("review_action", "complete"):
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
        try:
            view = _view(row, (protected_id, expected_id))
        except _Conflict as exc:
            return finish("pause" if action else "clarify", str(exc), **({"failure": True} if action else {}))
        if view is None:
            if action or assisted:
                return finish("observe", "current_cup_inventory_required", station=station)
            result = dict(decision="observe", reason="current_cup_inventory_required", station=station)
            continue
        location = (row["station_id"], view["table"], view["viewpoint"])
        if (stations.setdefault(station, location) != location
                or any(other != station and (physical == location[0] or table == location[1])
                       for other, (physical, table, _) in stations.items())):
            return finish("clarify", "cup_station_or_view_changed")
        if phase == "departure":
            if facts.get("hands_clear") is not True or row["data"].get("held") is not None:
                result = dict(decision="observe", reason="empty_hands_before_search_required", station="home")
                continue
            memory = remember(view["code"])
            if not memory:
                result = dict(decision="clarify", reason="departure_missing_cup_unclear", station="home")
                continue
            protected = view["cups"][memory["protected"]]
            protected_id = protected["instance_id"]
            registry = facts.get("cup_ids")
            if registry is not None:
                if not _registered_pair(facts, memory, protected_id, expected_id):
                    return finish("clarify", "departure_cup_registry_conflict")
                expected_id = registry[memory["target"]]
            protection_start = row
            protection = dict(instance_id=protected_id, color=memory["protected"],
                              observations={row["observation_id"]: protected["object_id"]})
            bowl_id = view["bowl"]["instance_id"] if view["bowl"] else None
            centered = _matches(view["bowl"], stable=True, position="center")
            phase = "long"
            result = dict(decision="observe", reason="check_long_table_for_borrowed_cup", station="long",
                          color=memory["target"])
            continue
        cup = view["cups"].get(memory["target"])
        protected = view["cups"].get(memory["protected"])
        if protected and protected["motion_detected"]:
            return finish("pause", "protected_cup_moved", **({"failure": True} if action else {}))
        registry = facts.get("cup_ids")
        if registry is not None:
            if not _registered_pair(facts, memory, protected_id, expected_id):
                return finish("pause" if action else "clarify", "borrowed_cup_registry_conflict",
                              **({"failure": True} if action else {}))
            expected_id = registry[memory["target"]]
        if cup and expected_id and cup["instance_id"] != expected_id and phase in ("long", "small"):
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
                result = dict(decision="observe", reason="borrowed_instance_link_required", station=station)
                continue
            if station == "long":
                if cup:
                    return finish("report", "borrowed_cup_found_on_long_table", station="long",
                                  target=cup["instance_id"], color=memory["target"])
                if facts.get("hands_clear") is not True or row["data"].get("held") is not None:
                    return finish("pause", "empty_hands_before_search_required", station="long")
                phase = "small"
                result = dict(decision="observe", reason="check_small_table_for_borrowed_cup", station="small")
            elif cup is None:
                result = dict(decision="clarify", reason="borrowed_cup_not_found", station="small")
            elif target_id not in (None, cup["instance_id"]):
                return finish("clarify", "borrowed_cup_instance_changed")
            else:
                target_id = cup["instance_id"]
                result = _return_candidate(row, cup, stations["home"], memory, used_refs)
                if result["decision"] in ("report", "pause"):
                    return finish(**result)
                if result["decision"] == "review_action":
                    unchanged = _protected_interval(protection_start, row, protected_id, used_refs)
                    if unchanged is False:
                        return finish("pause", "protected_cup_moved")
                    if unchanged is None:
                        result = dict(decision="observe", reason="continuous_protected_cup_review_required",
                                      station="small")
            continue
        if not cup or not protected:
            if action:
                return finish("observe", "both_home_cups_required", station="home")
            result = dict(decision="observe", reason="both_home_cups_required", station="home")
            continue
        if not choose(memory, view["code"]) or cup["instance_id"] != target_id or protected["instance_id"] != protected_id:
            return finish("pause" if action else "clarify", "home_cup_identity_or_slot_conflict",
                          **({"failure": True} if action else {}))
        unchanged = _protected_interval(protection_start, row, protected_id, used_refs)
        if unchanged is False:
            return finish("pause", "protected_cup_moved", **({"failure": True} if action else {}))
        if facts.get("protected_stationary") is not True or unchanged is None:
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
            if centered and bowl.get("position") in ("side", "left", "right", "off_center"):
                return finish("pause", "centered_pink_bowl_moved", **({"failure": True} if action else {}))
            centered = centered or _matches(bowl, stable=True, position="center")
        if action:
            if (facts.get("hands_clear") is False or cup.get("upright") is False
                    or cup.get("stable") is False or protected.get("stable") is False):
                return finish("pause", "cup_terminal_placement_failed", failure=True)
            if cup.get("empty") is False:
                return finish("pause", "empty_cup_required", failure=True)
            if (facts.get("hands_clear") is not True or cup.get("upright") is not True
                    or row["data"].get("held") is not None):
                return finish("observe", "terminal_hands_and_upright_required", station="home")
            if retrieving:
                status, reason = _process(row, _RETRIEVE, target_id, used_refs, stations)
                if status is True:
                    arrival = row.get("navigation") or {}
                    process = facts["process"]
                    stopped = arrival.get("standstill_ns")
                    if (not _matches(arrival, clock_id=action["control"]["clock_id"], station_id=row["station_id"],
                                     from_station=stations["small"][0])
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
            protection_start = row
            phase = "demo"
            if action["skill"] == "tilt_empty":
                phase = "complete"
            else:
                result = dict(decision="observe", reason="fresh_home_cup_and_receiver_review_required", station="home")
                continue
        if phase == "complete":
            if (facts.get("hands_clear") is True and cup.get("upright") is True and cup.get("empty") is not False
                    and row["data"].get("held") is None
                    and _matches(bowl, stable=True, position="center")):
                result = dict(decision="complete", reason="empty_cup_gesture_verified",
                              target=target_id, protected=protected_id)
            else:
                result = dict(decision="observe", reason="centered_bowl_and_terminal_cups_required", station="home")
            continue
        result = _home_candidate(view, row, cup)
    return finish(**result)
