from hashlib import sha256

import pytest

from scene_memory.topagent_guest_story import review_guest


def _row(index, stage, station, old_station=None):
    exposure = index * 100
    data = dict(source_kind="coral", synthetic=False, frame_id=index, source_id="camera", camera_session="session",
                evidence_ref=f"coral:camera:session:{index}", timestamp_source="exposure", clock_id="clock",
                exposure_ns=exposure, device_timestamp_ms=float(index), run_id="run", task_id="task",
                scene_version=index, observation_call_id=f"observe{index}", map_version="map",
                image_sha256=sha256(str(index).encode()).hexdigest(), after_call_id=None, objects={})
    row = dict(observation_id=f"view{index}", seq=index, stage=stage, station_id=station, data=data, action=None,
               facts=dict(method="independent_observation", source_ref=f"review-{index}"))
    if old_station is not None:
        row["navigation"] = dict(station_id=station, from_station=old_station, clock_id="clock",
                                 navigation_call_id=f"nav-{index}", arrived_ns=exposure - 45,
                                 standstill_ns=exposure - 30, run_id="run", task_id="task", map_version="map",
                                 arrival_ref=f"arrival-{index}", stop_ref=f"stop-{index}")
    return row


def _action(row, action_id, skill, args, *, step=None):
    at = row["data"]["exposure_ns"]
    row["data"]["after_call_id"] = action_id
    row["action"] = dict(skill=skill, args=args, call_id=action_id, step_id=step or f"step-{action_id}",
                         verified=False, reason=None, control=dict(clock_id="clock", operation_start_ns=at - 90,
                         execution_ended_ns=at - 45, control_release_ns=at - 25, standstill_ns=at - 10,
                         control_returned=True))


def _prop(row, uid, noun, **fields):
    local = f"{uid}-in-{row['observation_id']}"
    row["data"]["objects"][local] = dict(id=local, noun=noun)
    return dict(id=uid, object_id=local, identity_method="physical_marker", identity_ref=f"marker-{uid}",
                occluded=False, **fields)


def _chairs(row, count):
    return [_prop(row, f"chair-{i}", "chair", color="black", empty=True, wheeled=True, stable=True,
                  faces="screen-1", slot=f"seat-{i}" if i <= count else "staging", rear_access_clear=True,
                  aligned_behind=True) for i in range(1, 4)]


def _drinks(row, count, drink_kind):
    return [_prop(row, f"bottle-{i}", "water bottle" if drink_kind == "water_bottle" else "cup",
                  kind=drink_kind, potable_verified=True, contents_ref=f"label-{i}", upright=True, stable=True,
                  slot=f"edge-{i}" if i <= count else "supply", region_id="seat-side") for i in range(1, 4)]


def guest_rows(*, clarify=False, drink_kind="water_bottle"):
    """One already suitable seat, blocked access after the final chair, two moves."""
    from_sofa = _row(1, "seats", "sofa")
    from_sofa["facts"].update(chairs=_chairs(from_sofa, 1), seats_visible=True, layout=dict(
        sofa_id="sofa", desk_id="brown", entry_id="entry", screen_ids=["screen-1", "screen-2"],
        seat_slots=["seat-1", "seat-2", "seat-3"], edge_slots=["edge-1", "edge-2", "edge-3"],
        drink_kind=drink_kind))
    chair_two = _row(2, "seats", "sofa")
    chair_two["facts"].update(chairs=_chairs(chair_two, 2), seats_visible=True, path_to_table_clear=True,
                              table_access_after_last=False, protected_stationary=True, hands_clear=True)
    _action(chair_two, "chair-two", "place_seat", dict(chair_id="chair-2-in-view1", destination="seat-2"))
    rows = [from_sofa, chair_two]
    if clarify:
        missing = _row(len(rows) + 1, "drinks", "brown", "sofa")
        missing["facts"].update(drinks=_drinks(missing, 0, drink_kind), drinks_visible=True, center_clear=True,
                                protected_stationary=True, pickup_clear=True, withdrawal_clear=True,
                                free_edge_slots=["edge-1", "edge-2", "edge-3"])
        rows.append(missing)
    for count in range(4):
        previous = rows[-1]
        row = _row(len(rows) + 1, "drinks", "brown", None if previous["station_id"] == "brown" else "sofa")
        row["facts"].update(drinks=_drinks(row, count, drink_kind), drinks_visible=True, water_region="seat-side",
                            protected_stationary=True, hands_clear=True, pickup_clear=True, withdrawal_clear=True,
                            free_edge_slots=[f"edge-{j}" for j in range(count + 1, 4)], center_clear=True,
                            path_back_clear=True)
        if count:
            _action(row, f"water-{count}", "place_water", dict(water_id=f"bottle-{count}-in-{previous['observation_id']}",
                                                              destination=f"edge-{count}", region="seat-side"))
        rows.append(row)
    back = _row(len(rows) + 1, "seats", "sofa", "brown")
    back["facts"].update(chairs=_chairs(back, 2), seats_visible=True, protected_stationary=True)
    rows.append(back)
    last_chair = _row(len(rows) + 1, "seats", "sofa")
    last_chair["facts"].update(chairs=_chairs(last_chair, 3), seats_visible=True, protected_stationary=True,
                              hands_clear=True)
    _action(last_chair, "chair-three", "place_seat", dict(chair_id=f"chair-3-in-{back['observation_id']}",
                                                        destination="seat-3"))
    rows.append(last_chair)
    entry = _row(len(rows) + 1, "entry", "entry", "sofa")
    entry["facts"].update(chairs=_chairs(entry, 3), drinks=_drinks(entry, 3, drink_kind), seats_visible=True,
                          drinks_visible=True, protected_stationary=True, center_clear=True, entry_clear=True)
    rows.append(entry)
    return rows


def test_credits_existing_seat_finishes_water_before_last_chair_and_rechecks_entry():
    rows = guest_rows()
    assert review_guest(rows[:1])["target"] == "chair-2"
    assert review_guest(rows[:2])["station_id"] == "brown"
    assert review_guest(rows[:3])["next_skill"] == "place_water"
    assert review_guest(rows[:-1])["station_id"] == "entry"
    result = review_guest(rows)
    assert result["decision"] == "complete"
    assert result["confirmed"] == ["chair-two", "water-1", "water-2", "water-3", "chair-three"]
    assert len(result["seats"]) == len(result["drinks"]) == 3


def test_clarification_is_linked_and_requires_a_new_view_of_the_placement_region():
    rows = guest_rows(clarify=True)
    waiting = review_guest(rows[:3])
    assert waiting["decision"] == "clarify" and waiting["confirmed"] == ["chair-two"]
    answer = dict(waiting["question"], region_id="seat-side")
    assert review_guest(rows[:3], clarification=answer)["reason"] == "fresh_view_after_water_clarification"
    assert review_guest(rows, clarification=answer)["decision"] == "complete"
    unrelated = dict(answer, observation_id="other-run-view")
    assert review_guest(rows, clarification=unrelated)["reason"] == "water_clarification_scope_conflict"
    rows[3]["facts"]["water_region"] = "other-region"
    assert review_guest(rows, clarification=answer)["reason"] == "clarified_water_region_conflict"


def test_drink_color_or_generic_bottle_is_neither_water_proof_nor_another_instance():
    rows = guest_rows()
    rows[2]["facts"]["drinks"][0].pop("contents_ref")
    result = review_guest(rows[:3])
    assert result["decision"] == "observe" and result["reason"] == "insufficient_confirmed_drinks"
    rows = guest_rows()
    rows[4]["facts"]["drinks"][1]["id"] = "bottle-1"
    result = review_guest(rows[:5])
    assert result["decision"] == "pause" and result["confirmed"] == ["chair-two", "water-1"]
    assert result["reason"] == "duplicate_object" and result["failure"]


def test_fresh_passive_view_can_resolve_a_missing_water_label():
    rows = guest_rows()
    rows[2]["facts"]["drinks"][0].pop("contents_ref")
    fresh = _row(4, "drinks_label_recheck", "brown")
    fresh["facts"].update(rows[2]["facts"], drinks=_drinks(fresh, 0, "water_bottle"), source_ref="fresh-labels")
    result = review_guest([*rows[:3], fresh])
    assert result["decision"] == "review_action" and result["confirmed"] == ["chair-two"]
    assert result["bindings"]["water_id"] == "bottle-1-in-view4"
    stale = review_guest(rows[:4])
    assert stale["reason"] == "guest_action_binding_conflict" and stale["confirmed"] == ["chair-two"]


@pytest.mark.parametrize("key", ["entry_clear", "center_clear"])
def test_final_safety_recheck_keeps_verified_placements(key):
    rows = guest_rows()
    rows[-1]["facts"][key] = False
    result = review_guest(rows)
    assert result["decision"] == "pause" and len(result["confirmed"]) == 5


def test_cup_substitution_is_explicit_configuration():
    rows = guest_rows(drink_kind="cup")
    assert review_guest(rows)["reason"] == "guest_goal_configuration_conflict"
    result = review_guest(rows, drink_kind="cup")
    assert result["decision"] == "complete" and result["substitution"] is True
