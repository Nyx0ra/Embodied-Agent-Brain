"""Controlled 619 borrowed-cup histories, including independent process records."""
from hashlib import sha256

import pytest

from scene_memory.topagent_borrow_story import review_borrow, review_phone_borrow
from test_topagent_table_story import _journal_row


def _borrow_row(rows, station, positions, *, bowl=None, skill=None, color=None, empty=True):
    n = len(rows) + 1
    table = f"{station}-table"
    objects = {table: dict(noun="table")}
    cups = dict.fromkeys(["left", "right"])
    for slot, cup in positions.items():
        local = f"{cup}-{n}"
        objects[local] = dict(noun="cup", color=cup, on=table, placement_status="direct")
        cups[slot] = dict(object_id=local, instance_id=f"{cup}-instance", stable=True, upright=True, empty=empty,
                          interior_visible=True, identity_method="physical_marker", identity_verified=True,
                          identity_ref=f"tag-{local}")
    facts = dict(table_id=table, table_instance_id=f"{table}-instance", viewpoint="table-forward",
                 cup_area_visibility="full", cups=cups, hands_clear=True, protected_stationary=True,
                 bowl_center_free=True, pour_space_clear=True, interrupted=False)
    if n == 1:
        facts.update(cup_ids=dict(blue="blue-instance", white="white-instance"), cup_registry_ref="pair-record")
    if bowl:
        local = f"bowl-{n}"
        objects[local] = dict(noun="bowl", color="pink", on=table, placement_status="direct")
        facts["bowl"] = dict(object_id=local, instance_id="pink-bowl-instance", position=bowl, stable=True,
                             identity_method="physical_marker", identity_verified=True, identity_ref=f"tag-{local}")
    args = None
    if skill:
        prior = rows[-1]
        old_objects = prior["data"]["objects"]
        old_cup = next(oid for oid, obj in old_objects.items() if obj.get("color") == color)
        args = dict(cup_id=old_cup)
        if skill == "place_demo_bowl":
            args = dict(bowl_id=prior["facts"]["bowl"]["object_id"])
        elif skill == "tilt_empty":
            other = next(oid for oid, obj in old_objects.items() if obj.get("noun") == "cup" and oid != old_cup)
            args.update(protected_id=other, bowl_id=prior["facts"]["bowl"]["object_id"])
    row = _journal_row(rows, station, facts, objects, skill=skill, args=args)
    if n > 1 and station in ("small", "home"):
        start = next((r for r in reversed(rows[:-1]) if r["action"]), rows[0])
        initial = rows[0]["facts"]
        missing, = (slot for slot, cup in initial["cups"].items() if cup is None)
        protected, = (cup["instance_id"] for cup in initial["cups"].values() if cup)
        common = dict(run_id="run", task_id="task", map_version="map", clock_id="shared",
                      independent_of_executor=True, verified=True, table_instance_id=initial["table_instance_id"])
        facts["protection_history"] = dict(
            common, item_id=protected, continuous=True, visible=True, identity_verified=True, motion_detected=False,
            before=start["observation_id"], after=row["observation_id"], source_ref=f"protection-{n}",
            interval_ns=[start["data"]["exposure_ns"], row["data"]["exposure_ns"]])
        if station == "small" and positions:
            facts["return_route"] = dict(
                common, observation_id=row["observation_id"], source_ref=f"route-{n}",
                from_station=station, station_id=rows[0]["station_id"], destination=missing,
                item_id=next(cup["instance_id"] for cup in cups.values() if cup),
                carry_supported=True, path_clear=True, destination_free=True, controlled_release=True)
    if not skill:
        return row
    if skill == "retrieve_cup":
        steps = [("grasp_stable", "small"), ("held_in_transit", "transit"),
                 ("arrived_holding_still", "home"), ("released_to_table", "home")]
    elif skill == "tilt_empty":
        steps = [("grasp_stable", "home"), ("tilted_toward_receiver", "home"),
                 ("upright_in_hand", "home"), ("released_to_table", "home")]
    else:
        steps = [("bowl_released_to_center", "home")]
    target = "pink-bowl-instance" if skill == "place_demo_bowl" else f"{color}-instance"
    process = []
    for index, (kind, place) in enumerate(steps):
        process.append(dict(kind=kind, station_id=place, item_id=target, run_id="run", task_id="task",
                            map_version="map", clock_id="shared", call_id=row["action"]["call_id"],
                            source_ref=f"process-{n}-{index}", independent_of_executor=True,
                            exposure_ns=n * 1000 - 850 + index * 200))
    if skill == "retrieve_cup":
        process[1].update(continuous=True, interval_ns=[process[0]["exposure_ns"], process[2]["exposure_ns"]])
    elif skill == "tilt_empty":
        process[1]["receiver_id"] = "pink-bowl-instance"
    row["facts"].update(process=process, moved_object_ids=[target])
    return row


def borrow_rows(*, color="blue", found_long=False, centered=False):
    rows = []
    other = "white" if color == "blue" else "blue"
    home = dict(left="blue", right="white")
    departure = {slot: cup for slot, cup in home.items() if cup == other}
    initial = "center" if centered else "side"
    _borrow_row(rows, "home", departure, bowl=initial)
    _borrow_row(rows, "long", {"left": color} if found_long else {})
    if found_long:
        return rows
    _borrow_row(rows, "small", {"left": color})
    _borrow_row(rows, "home", home, bowl=initial, skill="retrieve_cup", color=color)
    if not centered:
        _borrow_row(rows, "home", home, bowl=initial)
        _borrow_row(rows, "home", home, bowl="center", skill="place_demo_bowl", color=color)
    _borrow_row(rows, "home", home, bowl="center")
    _borrow_row(rows, "home", home, bowl="center", skill="tilt_empty", color=color)
    return rows


@pytest.mark.parametrize("color", ["blue", "white"])
def test_departure_memory_selects_different_cups_and_completes_only_ordered_story(color):
    rows = borrow_rows(color=color)
    assert review_borrow(rows[:1])["memory"]["target"] == color
    assert review_borrow(rows[:3])["target"] == f"{color}-instance"
    assert review_borrow(rows[:4])["confirmed"] == [rows[3]["action"]["call_id"]]
    result = review_borrow(rows)
    assert result["decision"] == "complete"
    assert result["target"] == f"{color}-instance"
    assert len(result["confirmed"]) == 3


def test_protected_cup_interval_includes_both_exposure_uncertainties():
    rows = borrow_rows()[:3]
    for row in rows:
        row["data"]["exposure_error_ns"] = 5
    interval = rows[2]["facts"]["protection_history"]["interval_ns"]
    assert review_borrow(rows)["decision"] != "review_action"
    interval[1] += 5
    assert review_borrow(rows)["decision"] != "review_action"
    interval[0] -= 5
    assert review_borrow(rows)["decision"] == "review_action"


def test_long_table_detection_reports_without_grasp():
    result = review_borrow(borrow_rows(found_long=True))
    assert result["decision"] == "report" and "next_skill" not in result
    assert not result["confirmed"]


@pytest.mark.parametrize("color", ["blue", "white"])
def test_explicit_assisted_return_records_only_memory_choice(color):
    rows = borrow_rows(color=color)[:1]
    terminal = _borrow_row(rows, "home", dict(left="blue", right="white"), bowl="center")
    terminal["facts"]["assistance"] = "manual_return"
    outcome = review_borrow(rows)
    assert outcome["reason"] == "assisted_memory_choice_only"
    assert outcome["target"] == f"{color}-instance"
    assert not outcome["confirmed"] and "next_skill" not in outcome


def test_no_departure_memory_and_no_positive_empty_evidence_block_selection():
    rows = borrow_rows()
    assert not review_borrow(rows[1:])["memory"]
    rows[2]["facts"]["cups"]["left"]["empty"] = None
    assert review_borrow(rows[:3])["decision"] == "observe"
    rows[2]["facts"]["cups"]["left"]["empty"] = False
    assert review_borrow(rows[:3])["decision"] == "pause"


@pytest.mark.parametrize("kind", ["missing_carry", "hold_only", "wrong_clock", "late_settle"])
def test_return_needs_continuous_same_call_carry_hold_and_release(kind):
    rows = borrow_rows()
    row = rows[3]
    if kind == "missing_carry":
        row["facts"]["process"][1].pop("interval_ns")
    elif kind == "hold_only":
        row["facts"]["process"].pop()
    elif kind == "wrong_clock":
        row["facts"]["process"][2]["clock_id"] = "stale-clock"
    else:
        row["navigation"]["standstill_ns"] += 100
    outcome = review_borrow(rows)
    assert outcome["decision"] == "observe" and not outcome["confirmed"]


def test_visual_final_cups_without_tilt_never_confirm_gesture():
    rows = borrow_rows()
    rows[-1]["facts"].pop("process")
    outcome = review_borrow(rows)
    assert outcome["decision"] == "observe" and len(outcome["confirmed"]) == 2


@pytest.mark.parametrize("kind", ["wrong_upright_event", "unstable_landing", "not_empty"])
def test_tilt_alone_cannot_cover_upright_release_or_an_empty_cup(kind):
    rows = borrow_rows(centered=True)
    last = rows[-1]["facts"]
    if kind == "wrong_upright_event":
        last["process"][2]["item_id"] = "white-instance"
    else:
        last["cups"]["left"]["stable" if kind == "unstable_landing" else "empty"] = False
    result = review_borrow(rows)
    assert result["decision"] == "pause" and result["failure"]
    assert result["confirmed"] == [rows[3]["action"]["call_id"]]


def test_tilt_rejects_another_receiver_and_same_color_protected_replacement():
    rows = borrow_rows()
    rows[-1]["facts"]["process"][1]["receiver_id"] = "different-pink-bowl"
    outcome = review_borrow(rows)
    assert outcome["failure"] and outcome["reason"] == "tilt_receiver_conflict"
    rows[-1]["facts"]["cups"]["right"]["instance_id"] = "another-white"
    outcome = review_borrow(rows)
    assert outcome["failure"] and outcome["reason"] == "home_cup_identity_or_slot_conflict"
    assert len(outcome["confirmed"]) == 2


def test_process_reference_cannot_be_reused_for_a_later_action():
    rows = borrow_rows()
    rows[-1]["facts"]["process"][0]["source_ref"] = rows[3]["facts"]["process"][0]["source_ref"]
    outcome = review_borrow(rows)
    assert outcome["reason"] == "independent_cup_process_required"
    assert len(outcome["confirmed"]) == 2


def test_home_story_role_uses_the_linked_map_station_id_for_process():
    rows = borrow_rows()
    rows[2]["facts"]["return_route"]["station_id"] = "brown-desk-v2"
    for row in rows:
        if row["station_id"] == "home":
            row["station_id"] = row["data"]["robot_station"] = "brown-desk-v2"
        if row["navigation"]:
            for field in ("station_id", "from_station"):
                if row["navigation"][field] == "home":
                    row["navigation"][field] = "brown-desk-v2"
        for event in row["facts"].get("process", []):
            if event["station_id"] == "home":
                event["station_id"] = "brown-desk-v2"
    assert review_borrow(rows)["decision"] == "complete"


@pytest.mark.parametrize("kind", ["missing_registry", "other_cup", "not_visible", "detector", "color", "local"])
def test_small_table_needs_independent_borrowed_identity_and_visible_interior(kind):
    rows = borrow_rows()[:3]
    cup = rows[-1]["facts"]["cups"]["left"]
    if kind == "missing_registry":
        rows[0]["facts"].pop("cup_ids")
    elif kind == "not_visible":
        cup["interior_visible"] = False
    elif kind == "detector":
        cup["identity_method"] = "detector_id"
    else:
        cup["instance_id"] = {"color": "blue", "other_cup": "other-blue", "local": cup["object_id"]}[kind]
    result = review_borrow(rows)
    assert result["memory"]["target"] == "blue"
    assert result["decision"] in ("observe", "clarify") and not result["confirmed"]


def test_phone_replay_uses_only_layouts_without_assigning_action_or_identity():
    # Deliberately reverse the labels and supply wrong historical answers.
    trials = {key: dict(video_sha256=sha256(key.encode()).hexdigest(), departure=start, returned="BW",
                        decision=dict(target=wrong), goals=[dict(target=wrong)])
              for key, start, wrong in (("B", "B0", "blue"), ("A", "0W", "white"))}
    record = dict(trials=trials, execution_authorized=False, sent=False, physical_result_verified=False)
    result = review_phone_borrow(record)
    assert result["decision"] == "report" and not result["confirmed"] and "next_skill" not in result
    assert result["trials"] == {
        "B": dict(target="white", selected="right", protected="blue", leave="left", without_departure=None),
        "A": dict(target="blue", selected="left", protected="white", leave="right", without_departure=None)}
    trials["A"]["departure"] = "?"
    assert review_phone_borrow(record)["decision"] == "observe"
    trials["A"].update(departure="0W", video_sha256=trials["B"]["video_sha256"])
    assert not review_phone_borrow(record)["trials"]


def test_long_search_requires_covered_inventory_and_independent_exclusions():
    rows = borrow_rows()[:2]
    search = rows[-1]
    objects = search["data"]["objects"]
    objects["stack"] = dict(noun="cup", material="paper", stacked=True)
    objects["other"] = dict(noun="cup", color="blue", on="long-table", placement_status="direct")
    assert review_borrow(rows)["station"] == "long"
    search["facts"]["excluded_cups"] = {
        "stack": dict(object_id="stack", kind="paper_stack", material="paper", stacked=True, verified=True,
                      independent_of_executor=True, source_ref="stack-review"),
        "other": dict(object_id="other", kind="other_cup", instance_id="another-blue", identity_verified=True,
                      identity_method="physical_marker", identity_ref="other-tag", verified=True,
                      independent_of_executor=True, source_ref="other-review")}
    assert review_borrow(rows)["station"] == "small"
    other = search["facts"]["excluded_cups"]["other"]
    other["instance_id"] = "blue-instance"
    assert review_borrow(rows)["station"] == "long"
    other["instance_id"] = "another-blue"
    objects["stack"]["occluded"] = True
    assert review_borrow(rows)["station"] == "long"


def test_unknown_route_needs_its_own_review_and_unavailable_route_only_reports_location():
    rows = borrow_rows()[:3]
    facts = rows[-1]["facts"]
    route = facts.pop("return_route")
    assert review_borrow(rows)["reason"] == "verified_return_to_original_slot_required"
    facts["return_route"] = dict(route, destination="right")
    assert review_borrow(rows)["decision"] == "observe"
    facts["return_route"] = dict(route, path_clear=False)
    result = review_borrow(rows)
    assert result["decision"] == "report" and result["station"] == "small"
    assert "next_skill" not in result and not result["confirmed"]


def test_late_pair_registry_can_fill_a_gap_but_cannot_replace_the_original():
    rows = borrow_rows()[:3]
    registry = rows[0]["facts"].pop("cup_ids")
    rows[-1]["facts"].update(cup_ids=registry, cup_registry_ref="checked-pair")
    assert review_borrow(rows)["next_skill"] == "retrieve_cup"
    rows[0]["facts"]["cup_ids"] = dict(registry, blue="different-blue")
    assert review_borrow(rows)["reason"] == "borrowed_cup_registry_conflict"


@pytest.mark.parametrize("index", [2, 4, 6])
def test_clear_hands_and_current_unclipped_view_before_every_action(index):
    rows = borrow_rows()[:index+1]
    row = rows[-1]
    row["data"]["held"] = "something"
    assert review_borrow(rows)["decision"] == "observe"
    row["data"]["held"] = None
    row["data"]["objects"][row["facts"]["cups"]["left"]["object_id"]]["clipped"] = True
    assert review_borrow(rows)["decision"] == "observe"


@pytest.mark.parametrize("index", [2, 3, 5, 6, 7])
def test_protected_cup_interval_includes_search_wait_and_operation(index):
    rows = borrow_rows()[:index+1]
    facts = rows[-1]["facts"]
    record = facts["protection_history"]
    record["interval_ns"][0] += 1
    result = review_borrow(rows)
    assert result["decision"] == "observe" and len(result["confirmed"]) == (index-2)//2
    record["interval_ns"][0] -= 1
    record["motion_detected"] = True
    assert review_borrow(rows)["decision"] == "pause"


def test_protection_evidence_cannot_be_a_motion_event_or_a_different_clock():
    rows = borrow_rows()
    facts = rows[-1]["facts"]
    history = facts["protection_history"]
    history["clock_id"] = "other"
    assert review_borrow(rows)["decision"] == "observe"
    history.update(clock_id="shared", source_ref=facts["process"][1]["source_ref"])
    assert review_borrow(rows)["reason"] == "independent_cup_process_required"


def test_no_second_centering_action_for_a_centered_or_displaced_bowl():
    rows = borrow_rows(centered=True)
    assert review_borrow(rows[:-1])["next_skill"] == "tilt_empty"
    result = review_borrow(rows)
    assert result["decision"] == "complete" and len(result["confirmed"]) == 2
    rows = borrow_rows()[:-1]
    bowl = rows[-1]["facts"]["bowl"]
    bowl["position"] = "unknown"
    assert review_borrow(rows)["decision"] == "observe"
    bowl["position"] = "side"
    result = review_borrow(rows)
    assert result["decision"] == "pause" and "next_skill" not in result


def test_manual_return_after_search_and_intervention_during_retrieval_are_separate():
    rows = borrow_rows()[:3]
    terminal = _borrow_row(rows, "home", dict(left="blue", right="white"), bowl="center")
    terminal["facts"]["assistance"] = "manual_return"
    assert review_borrow(rows)["reason"] == "assisted_memory_choice_only"
    rows = borrow_rows()
    rows[3]["facts"]["assistance"] = "manual_return"
    result = review_borrow(rows)
    assert result["decision"] == "pause" and not result["confirmed"]


def test_newer_terminal_evidence_cannot_be_ignored_or_trigger_another_gesture():
    rows = borrow_rows()
    latest = _borrow_row(rows, "home", dict(left="blue", right="white"), bowl="center")
    assert review_borrow(rows)["decision"] == "complete"
    latest["facts"]["cups"]["left"]["upright"] = None
    result = review_borrow(rows)
    assert result["decision"] == "observe" and "next_skill" not in result
    latest["facts"]["protected_stationary"] = False
    assert review_borrow(rows)["decision"] == "pause"


@pytest.mark.parametrize("role,change", [
    ("left", dict(instance_id="other-blue")), ("left", dict(empty=False)),
    ("left", dict(interior_visible=False)), ("bowl", dict(position="side")),
    ("bowl", dict(instance_id="different-bowl")), ("right", dict(motion_detected=True))])
def test_same_frame_inventory_can_veto_an_otherwise_positive_review(role, change):
    rows = borrow_rows()
    before = role == "left"
    row = rows[2] if before else rows[-1]
    item = row["facts"]["bowl"] if role == "bowl" else row["facts"]["cups"][role]
    row["data"]["objects"][item["object_id"]].update(change)
    verdict = review_borrow(rows[:3] if before else rows)
    assert verdict["decision"] == ("clarify" if before else "pause")
    assert len(verdict["confirmed"]) == (0 if before else 2) and "next_skill" not in verdict


@pytest.mark.parametrize("index,change", [
    (0, dict(source_kind="executor")), (1, dict(direction_verified=False)),
    (2, dict(upright=False)), (3, dict(released=False))])
def test_named_event_cannot_override_executor_origin_or_negative_process_evidence(index, change):
    rows = borrow_rows(centered=True)
    rows[-1]["facts"]["process"][index].update(change)
    verdict = review_borrow(rows)
    assert verdict["decision"] in ("pause", "observe")
    assert verdict["confirmed"] == [rows[3]["action"]["call_id"]]
