import pytest

from scene_memory.v6_chains import review


def _request(scope, version, call_id, kind, **fields):
    return dict(event="request", subgoal=scope, scene_version=version,
                request=dict(kind=kind, call_id=call_id, **fields))


def _observe(scope, version, call_id, observed, *, after=None, fields=None):
    kind = "verify_effect" if after else "observe"
    return [
        _request(scope, version, call_id, kind, fields=list(observed) if fields is None else fields,
                 after_call=after),
        dict(event="observation", subgoal=scope, scene_version=version, call_id=call_id,
             observed=observed),
    ]


def _action(scope, version, call_id, skill, target, **parameters):
    return _request(scope, version, call_id, "skill_preview", skill=skill, target=target,
                    parameters=parameters)


def _advance(scope, version):
    return dict(event="invalidate", subgoal=scope, scene_version=version, keys=[])


def _statuses(task, events):
    return {(finding["code"], finding["call_id"]): finding["status"] for finding in review(task, events)}


def test_already_arranged_seats_are_preserved_and_counts_exclude_bools():
    data = dict(seated=3, waters=0, center_clear=True, aisle_clear=True, faces_screen=True,
                free_chair=True)
    events = _observe("seats", 0, "o", data)
    assert _statuses("01", events)["preserve_seats", "o"] == "supported"
    events.append(_action("seats", 0, "chair", "place_seat", "available_chair", facing="screen",
                          region="in_front_of_white_sofa"))
    assert _statuses("01", events)["preserve_seats", "chair"] == "conflict"
    assert _statuses("01", events)["seat_preconditions", "chair"] == "conflict"
    data["seated"] = True
    assert _statuses("01", events)["seat_preconditions", "chair"] == "unknown"


def test_future_water_region_cannot_validate_an_earlier_preview():
    data = dict(seated=3, waters=0, center_clear=True, aisle_clear=True, faces_screen=True,
                water_available=True, water_space_free=True)
    events = _observe("seats", 0, "early", data)
    events.append(_action("water", 0, "water", "place_water", "bottled_water", region="zone-A"))
    events += _observe("seats", 0, "later", dict(data, water_region="zone-A"))
    result = _statuses("01", events)
    assert result["water_region_stop", "water"] == "conflict"
    assert result["water_preconditions", "water"] == "unknown"


def test_last_seat_waits_for_water_and_wrong_count_is_a_conflict():
    data = dict(seated=2, waters=2, center_clear=True, aisle_clear=True, faces_screen=True,
                free_chair=True, last_blocks_water=True)
    events = _observe("seats", 0, "o", data)
    events.append(_action("seats", 0, "chair", "place_seat", "available_chair", facing="screen",
                          region="in_front_of_white_sofa"))
    events += [_advance("seats", 1)] + _observe("seats", 1, "effect", dict(data, seated=4, seat_stable=True),
                                               after="chair")
    result = _statuses("01", events)
    assert result["water_before_last_seat", "chair"] == "conflict"
    assert result["seat_effect", "effect"] == "conflict"


@pytest.mark.parametrize("left,right", [("blue", "white"), ("white", "blue")])
def test_first_swap_uses_actual_other_pair_not_a_hardcoded_cup(left, right):
    data = dict(reference_slots=[left, None, right], demo_slots=[right, None, left],
                same_viewpoint=True, distinct_tables=True, reach_clear=True)
    events = _observe("layout", 0, "o", data)
    valid = _action("layout", 0, "move", "move_slot", f"brown.{right}", src=0, dst=1)
    wrong = _action("layout", 0, "move", "move_slot", f"brown.{left}", src=0, dst=1)
    assert _statuses("02", events + [valid])["swap_step", "move"] == "supported"
    assert _statuses("02", events + [wrong])["swap_step", "move"] == "conflict"
    data["demo_slots"][1] = "blocked"
    assert _statuses("02", events)["buffer_wait", "o"] == "supported"
    assert _statuses("02", events + [valid])["buffer_wait", "move"] == "conflict"
    fresh = _observe("layout", 0, "clear", dict(data, demo_slots=[right, None, left]))
    assert _statuses("02", events + fresh + [valid])["swap_step", "move"] == "supported"


def test_wait_for_long_table_and_require_new_observation_before_storing():
    slots = ["blue", None, "white"]
    events = _observe("layout", 0, "layout", dict(reference_slots=slots, demo_slots=slots,
                                                   same_viewpoint=True, distinct_tables=True, reach_clear=True,
                                                   demo_ready=True))
    data = dict(demo_slots=slots, demo_ready=True, old_in_use=True, old_cups=["blue", "white"],
                storage_free=True)
    events += _observe("clear", 0, "busy", data)
    store = _action("clear", 0, "store", "store_old_cup", "long.blue")
    assert _statuses("02", events)["long_table_wait", "busy"] == "supported"
    assert _statuses("02", events + [store])["long_table_wait", "store"] == "conflict"
    events += _observe("clear", 0, "free", dict(data, old_in_use=False))
    assert _statuses("02", events + [store])["store_preconditions", "store"] == "supported"


def test_clear_stage_cannot_invent_a_successful_cup_swap():
    slots = ["blue", None, "white"]
    data = dict(reference_slots=slots, demo_slots=["white", None, "blue"], same_viewpoint=True,
                distinct_tables=True, reach_clear=True)
    events = _observe("layout", 0, "reverse", data)
    events += _observe("layout", 0, "jump", dict(data, demo_slots=slots, demo_ready=True))
    events += _observe("clear", 0, "free", dict(demo_ready=True, old_in_use=False, demo_slots=slots,
                                               old_cups=["blue", "white"], storage_free=True))
    events.append(_action("clear", 0, "store", "store_old_cup", "long.blue"))
    result = _statuses("02", events)
    assert result["matching_cups", "jump"] == "conflict"
    assert result["store_preconditions", "store"] == "conflict"


def test_carton_end_does_not_fill_unrequested_pedal_history_or_box_and_desk_evidence():
    events = [_action("discard", 0, "carton", "discard_white_carton", "white_carton"), _advance("discard", 1)]
    facts = dict(carton_in_bin=True, lid_closed=True, large_box_kept=True,
                 phases=["grasped", "turned", "pedal_down", "lid_open", "carton_released", "pedal_up",
                         "lid_closed", "balanced"], carton_intact=True, pedal_released=True, stance_stable=True)
    permitted_fields = ["carton_in_bin", "lid_closed", "large_box_kept"]
    result = _statuses("03", events + _observe("discard", 1, "effect", facts, after="carton",
                                               fields=permitted_fields))
    assert result["discard_end", "effect"] == "supported"
    assert result["pedal_order", "effect"] == "unknown"
    result = _statuses("03", events + _observe("discard", 1, "effect", facts, after="carton"))
    assert result["pedal_order", "effect"] == "supported"
    facts["phases"][4], facts["phases"][5] = facts["phases"][5], facts["phases"][4]
    result = _statuses("03", events + _observe("discard", 1, "effect", facts, after="carton"))
    assert result["pedal_order", "effect"] == "conflict"


def test_loaded_box_and_final_flags_have_different_evidentiary_meaning():
    data = dict(box_bound=True, box_empty=False, mat_free=True, control_accepted=True)
    events = _observe("box", 0, "loaded", data)
    move = _action("box", 0, "move", "move_box", "empty_box", destination="mat")
    assert _statuses("03", events)["loaded_box_stop", "loaded"] == "supported"
    assert _statuses("03", events + [move])["loaded_box_stop", "move"] == "conflict"
    events += [move, _advance("box", 1)] + _observe("box", 1, "after", dict(
        box_off_table=True, released=True, withdrawn=True, stable=True, inside_mat=True,
        pedal_clear=True, workspace_clear=True, all_other_unchanged=True), after="move")
    result = _statuses("03", events)
    assert result["box_on_mat", "after"] == "supported"
    assert result["box_handling", "after"] == "unknown"
    assert result["desk_return", "after"] == "unknown"
