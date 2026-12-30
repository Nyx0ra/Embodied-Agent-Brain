"""Controlled native-format observations for the 619 table-transfer story."""
from hashlib import sha256

import pytest

from scene_memory.topagent_table_story import review_table


def _journal_row(rows, station, facts, objects, *, skill=None, args=None, p0=False):
    n = len(rows) + 1
    observation = f"task:o{n:04d}"
    time = n * 1000
    scope = dict(run_id="run", task_id="task", map_version="map")
    action, navigation = None, None
    if skill:
        action = dict(skill=skill, call_id=f"action-{n}", step_id=f"step-{n}", args=args,
                      verified=p0, reason="single_cup_placement_confirmed" if p0 else None,
                      control=dict(clock_id="shared", operation_start_ns=time - 900,
                                   execution_ended_ns=time - 200, control_release_ns=time - 150,
                                   standstill_ns=time - 100))
    if rows and rows[-1]["station_id"] != station:
        navigation = dict(scope, station_id=station, navigation_call_id=f"nav-{n}", clock_id="shared",
                          arrived_ns=time - 550, standstill_ns=time - 500, from_station=rows[-1]["station_id"],
                          arrival_ref=f"arrival-{n}", stop_ref=f"stop-{n}")
    data = dict(scope, source_kind="coral", source_id="camera", camera_session="capture",
                device_timestamp_ms=float(n), frame_id=n, clock_id="shared", exposure_ns=time,
                timestamp_source="exposure", image_sha256=sha256(observation.encode()).hexdigest(),
                evidence_ref=f"coral:camera:capture:{n}", observation_call_id=f"observe-{n}",
                after_call_id=action["call_id"] if action else None, scene_version=n,
                robot_station=station, synthetic=False, objects=objects, held=None)
    row = dict(observation_id=observation, seq=n * 10, stage=station, station_id=station,
               facts=facts, data=data, action=action, navigation=navigation,
               review_ref=f"review-{n}", source_kind="visual_review")
    rows.append(row)
    return row


def _table_row(rows, station, positions, *, anchor=None, skill=None, src=None, dst=None,
               busy=False, p0=False):
    n = len(rows) + 1
    table = f"{station}-table"
    objects = {table: dict(noun="table", color="brown" if station == "brown" else "white")}
    slots = dict.fromkeys(["left", "center", "right"] + (["store1", "store2"] if station == "long" else []))
    for slot, color in positions.items():
        local = f"{station}-{color}-{n}"
        objects[local] = dict(noun="cup", color=color, on=table, placement_status="direct")
        slots[slot] = dict(object_id=local, instance_id=f"{station}-{color}-instance", stable=True,
                           identity_method="physical_marker", identity_verified=True, identity_ref=f"tag-{local}")
    facts = dict(table_id=table, table_instance_id=f"{table}-instance", viewpoint="demo_left_to_right",
                 cup_area_visibility="full", slots=slots, hands_clear=True, path_clear=True, same_surface=True,
                 buffer_clear=True, bypass_clear=True, regrasp_clear=True, axis_verified=True,
                 slot_axis_m=[.08, 0., -.08], axis_in_plan=[0., 1., 0.],
                 axis_frame_id="base", measurement_ref=f"measured-{station}-{n}",
                 grasp_clear=True, storage_clear=True, in_use=busy, signup_clear=True)
    args = None
    if anchor is not None:
        facts.update({"brown_unchanged_since" if station == "long" else "long_unchanged_since": anchor},
                     other_table_unchanged=True)
    if skill:
        prior = rows[-1]["facts"]["slots"][src]
        args = dict(cup_id=prior["object_id"])
        if skill == "move_slot":
            indices = {"left": 0, "center": 1, "right": 2}
            args.update(src=indices[src], dst=indices[dst])
            axis = rows[-1]["facts"]["slot_axis_m"]
            facts["final_plan_offset_m"] = rows[-1]["facts"]["offset_m"] = axis[args["dst"]] - axis[args["src"]]
        else:
            args["destination"] = dst
        facts.update(moved_object_ids=[prior["instance_id"]], released=True, protected_stationary=True,
                     bypassed_protected_cup=True, regrasp_observed=True)
    return _journal_row(rows, station, facts, objects, skill=skill, args=args, p0=p0)


def table_rows(*, color="blue", same_order=False, wait=True):
    """Three moves (or none), separate checks, two stores, and final brown view."""
    rows = []
    other = "white" if color == "blue" else "blue"
    before = dict(left=other, right=color)
    reference = _table_row(rows, "long", before, busy=True)["observation_id"]
    initial = dict(before) if same_order else dict(left=color, right=other)
    _table_row(rows, "brown", initial, anchor=reference)
    if not same_order:
        for src, dst in (("left", "center"), ("right", "left"), ("center", "right")):
            initial[dst] = initial.pop(src)
            _table_row(rows, "brown", initial, anchor=reference, skill="move_slot", src=src, dst=dst, p0=True)
            _table_row(rows, "brown", initial, anchor=reference)
    demo = rows[-1]["observation_id"]
    if wait:
        _table_row(rows, "long", before, anchor=demo, busy=True)
    _table_row(rows, "long", before, anchor=demo)
    for src, dst in (("left", "store1"), ("right", "store2")):
        before[dst] = before.pop(src)
        _table_row(rows, "long", before, anchor=demo, skill="store_old_cup", src=src, dst=dst)
        _table_row(rows, "long", before, anchor=demo)
    signup = rows[-1]["observation_id"]
    _table_row(rows, "brown", initial, anchor=signup)
    return rows


@pytest.mark.parametrize("color", ["blue", "white"])
@pytest.mark.parametrize("same_order", [True, False])
def test_complete_table_story_selects_from_reference_in_both_mirrors(color, same_order):
    rows = table_rows(color=color, same_order=same_order)
    # Long table occupancy is irrelevant to the first approved demo-stage move.
    first = review_table(rows[:2])
    if same_order:
        assert first["reason"] == "long_table_availability_required"
    else:
        assert first["target"] == f"brown-{color}-instance"
        assert first["bindings"]["src"] == 0 and first["bindings"]["dst"] == 1
        post = review_table(rows[:3])
        assert post["decision"] == "observe" and post["confirmed"] == [rows[2]["action"]["call_id"]]
        assert review_table(rows[:4])["reason"] == "bypass_clear"
    result = review_table(rows)
    assert result["decision"] == "complete"
    assert len(result["confirmed"]) == (2 if same_order else 5)


def test_fixed_slot_geometry_follows_buffer_bypass_and_regrasp():
    from types import SimpleNamespace
    from scene_memory.topagent_story_host import _same_cup_plan

    rows = table_rows()
    for i, stage in ((1, "buffer_clear"), (3, "bypass_clear"), (5, "regrasp_clear")):
        facts = rows[i]["facts"]
        facts.update(axis_frame_id="torso", slot_tolerance_m=.01,
                     slot_centers_torso_m=[[.4, .08, .1], [.4, .0, .1], [.4, -.08, .1]])
        report = review_table(rows[:i+1])
        assert report["reason"] == stage and report["slot_centers_torso_m"] == facts["slot_centers_torso_m"]
        pre = dict(facts, decision="review_plan", place="fixed_slot", instance_id=report["target"],
                   slot_objects=[facts["slots"][k] for k in ("left", "center", "right")])
        ctx = SimpleNamespace(skill="move_slot", step_id="s")
        session = SimpleNamespace(audit=[dict(event="skill_io", stage="step_review", action_step="s", proposal=pre)])
        assert _same_cup_plan(session, ctx, report)
        assert not _same_cup_plan(session, ctx, dict(report, slot_tolerance_m=.02))
    assert review_table(rows)["decision"] == "complete"
    rows[5]["facts"]["slot_tolerance_m"] = .05
    assert review_table(rows[:6])["reason"] == "ambiguous_fixed_slot_geometry"


def test_busy_table_waits_and_concealed_same_color_replacement_blocks_resume():
    rows = table_rows()
    busy = next(i for i, row in enumerate(rows[1:], 1) if row["facts"]["in_use"])
    waiting = review_table(rows[:busy + 1])
    assert waiting["decision"] == "wait" and len(waiting["confirmed"]) == 3
    rows[busy + 1]["facts"]["slots"]["left"]["instance_id"] = "replacement-white"
    changed = review_table(rows)
    assert changed["decision"] == "clarify"
    assert changed["reason"] == "table_or_cup_identity_changed"
    assert changed["confirmed"] == waiting["confirmed"]


@pytest.mark.parametrize("flag,decision", [("in_use", "wait"), ("estimated_depth", "observe")])
def test_busy_brown_table_or_estimated_geometry_prevents_the_first_move(flag, decision):
    rows = table_rows()
    assert rows[0]["facts"]["in_use"] and review_table(rows[:2])["decision"] == "review_action"
    rows[1]["facts"][flag] = True
    assert review_table(rows[:2])["decision"] == decision
    assert review_table(rows)["confirmed"] == []


def test_new_reference_before_arrival_changes_the_required_order_and_anchor_together():
    rows = []
    first = _table_row(rows, "long", dict(left="white", right="blue"), busy=True)
    latest = _table_row(rows, "long", dict(left="blue", right="white"), busy=True)
    brown = _table_row(rows, "brown", dict(left="blue", right="white"), anchor=first["observation_id"])
    brown["facts"]["offset_m"] = -.08
    assert review_table(rows)["reason"] == "other_table_continuity_required"
    brown["facts"]["long_unchanged_since"] = latest["observation_id"]
    assert review_table(rows)["reason"] == "long_table_availability_required"
    latest["facts"]["slots"]["left"]["instance_id"] = "replacement"
    assert review_table(rows)["reason"] == "table_or_cup_identity_changed"


def test_repeat_sign_in_check_supersedes_clearance_and_storage_before_the_final_brown_view():
    rows = table_rows()[:-1]
    original = rows[-1]
    latest = _table_row(rows, "long", dict(store1="white", store2="blue"),
                        anchor=original["facts"]["brown_unchanged_since"])
    final = _table_row(rows, "brown", dict(left="white", right="blue"), anchor=original["observation_id"])
    assert review_table(rows)["reason"] == "other_table_continuity_required"
    final["facts"]["long_unchanged_since"] = latest["observation_id"]
    assert review_table(rows)["decision"] == "complete"
    latest["facts"]["signup_clear"] = False
    assert review_table(rows)["reason"] == "sign_in_clearance_required"
    refreshed = _table_row(rows, "long", dict(store1="white", store2="blue"),
                           anchor=original["facts"]["brown_unchanged_since"])
    _table_row(rows, "brown", dict(left="white", right="blue"), anchor=refreshed["observation_id"])
    assert review_table(rows)["decision"] == "complete"
    slots = latest["facts"]["slots"]
    slots["store1"], slots["store2"] = slots["store2"], slots["store1"]
    assert review_table(rows)["reason"] == "unrequested_table_change"


def test_wrong_attempt_cannot_accept_same_color_in_storage_and_keeps_progress():
    rows = table_rows(same_order=True)
    store = next(i for i, row in enumerate(rows) if (row["action"] or {}).get("skill") == "store_old_cup")
    rows[store]["facts"]["slots"]["store1"]["instance_id"] = "replacement-white"
    outcome = review_table(rows)
    assert outcome["failure"] and outcome["reason"] == "table_or_cup_identity_changed"
    assert not outcome["confirmed"]


def test_explicit_bypass_failure_stops_and_missing_regrasp_cannot_complete_move():
    rows = table_rows()
    rows[3]["facts"]["bypass_clear"] = False
    assert review_table(rows[:4])["decision"] == "pause"
    rows[3]["facts"]["bypass_clear"] = True
    rows[6]["facts"].pop("regrasp_observed")
    outcome = review_table(rows)
    assert outcome["decision"] == "observe" and len(outcome["confirmed"]) == 2


def test_second_move_rejects_a_disagreeing_measured_direction_at_final_attempt():
    rows = table_rows()
    rows[4]["facts"]["final_plan_offset_m"] = -.12
    result = review_table(rows)
    assert result["reason"] == "final_plan_offset_conflict" and result["failure"]
    assert len(result["confirmed"]) == 1


def test_only_the_original_sample_changes_the_decision_on_the_same_brown_table():
    swapped = table_rows(color="blue")
    matched = table_rows(color="white", same_order=True)
    assert swapped[1]["data"]["objects"] == matched[1]["data"]["objects"]
    assert swapped[0]["facts"]["slots"] != matched[0]["facts"]["slots"]
    assert review_table(matched[:2])["reason"] == "long_table_availability_required"
    assert [review_table(swapped[:end])["offset_m"] for end in (2, 4, 6)] == [-.08, .16, -.08]
    assert len(review_table(swapped)["confirmed"]) - len(review_table(matched)["confirmed"]) == 3


@pytest.mark.parametrize("change", [
    dict(offset_m=.08), dict(slot_axis_m=[.08, -.08, 0.]), dict(slot_axis_m=[.08, 0., 0.]),
    dict(axis_frame_id=""), dict(axis_in_plan=[0, 0, 2]), dict(unit="cm"), dict(measurement_ref=""),
    dict(bypass_clear=False), dict(regrasp_clear=None),
])
def test_do_not_strand_the_first_cup_with_a_known_path_or_geometry_gap(change):
    rows = table_rows()
    rows[1]["facts"].update(change)
    assert review_table(rows[:2])["decision"] in ("pause", "observe")


def test_scalar_or_estimate_is_not_an_original_plan_but_keeps_confirmed_moves():
    rows = table_rows()
    rows[4]["action"]["verified"] = False
    result = review_table(rows)
    assert result["reason"] == "independent_cup_step_and_final_plan_required"
    assert result["confirmed"] == [rows[2]["action"]["call_id"]]
    rows[4]["facts"]["estimated_depth"] = True
    assert review_table(rows)["reason"] == "estimated_geometry_not_final_plan"


def test_ambiguous_endpoint_or_unknown_third_cup_does_not_authorize_first_move():
    rows = table_rows()[:2]
    slots, items = rows[1]["facts"]["slots"], rows[1]["data"]["objects"]
    items["unknown"] = dict(noun="cup")
    assert review_table(rows)["decision"] == "observe"
    del items["unknown"]
    slots["left"]["instance_id"] = rows[0]["facts"]["table_instance_id"]
    assert review_table(rows)["decision"] == "clarify"


def test_newer_terminal_counterevidence_revokes_the_two_table_verdict():
    rows = table_rows(same_order=True)
    assert review_table(rows)["decision"] == "complete"
    _table_row(rows, "brown", dict(left="white", right="blue"), anchor=rows[-2]["observation_id"])
    rows[-1]["facts"]["other_table_unchanged"] = False
    result = review_table(rows)
    assert result["reason"] == "other_table_changed" and len(result["confirmed"]) == 2


@pytest.mark.parametrize("fault,reason", [
    ("held", "cup_still_in_use"), ("changed", "table_or_cup_identity_changed"),
    ("occupied", "table_slot_occupancy_conflict"), ("archive", "independent_table_evidence_required"),
    ("table", "table_or_cup_identity_changed"), ("hidden", "current_two_cup_inventory_required"),
])
def test_current_slot_review_cannot_mask_an_object_or_frame_conflict(fault, reason):
    rows = table_rows()[:2]
    data, facts = rows[-1]["data"], rows[-1]["facts"]
    cup = facts["slots"]["left"]
    if fault == "held":
        cup["held_by"] = "visitor"
    elif fault == "changed":
        data["objects"][cup["object_id"]]["instance_id"] = "replacement-same-color"
    elif fault == "occupied":
        data["objects"]["box"] = dict(noun="box", on=facts["table_id"], slot="center")
    elif fault == "archive":
        data["archived"] = True
    elif fault == "table":
        data["objects"][facts["table_id"]]["instance_id"] = "unrelated-table"
    else:
        cup["visible"] = False
    result = review_table(rows)
    assert result["reason"] == reason and result["decision"] != "review_action"


def test_storage_cannot_be_confirmed_while_another_person_holds_the_next_cup():
    rows = table_rows(same_order=True)
    first = next(r for r in rows if r["action"])
    first["facts"]["slots"]["right"]["held_by"] = "visitor"
    result = review_table(rows)
    assert result["decision"] == "pause" and result["failure"] and not result["confirmed"]
