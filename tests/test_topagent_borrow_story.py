"""Controlled 619 borrowed-cup histories, including independent process records."""
import pytest

from scene_memory.topagent_borrow_story import review_borrow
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


def borrow_rows(*, color="blue", found_long=False):
    rows = []
    other = "white" if color == "blue" else "blue"
    home = dict(left="blue", right="white")
    departure = {slot: cup for slot, cup in home.items() if cup == other}
    _borrow_row(rows, "home", departure, bowl="side")
    _borrow_row(rows, "long", {"left": color} if found_long else {})
    if found_long:
        return rows
    _borrow_row(rows, "small", {"left": color})
    _borrow_row(rows, "home", home, bowl="side", skill="retrieve_cup", color=color)
    _borrow_row(rows, "home", home, bowl="side")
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
