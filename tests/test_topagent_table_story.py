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
                 buffer_clear=True, bypass_clear=True, regrasp_clear=True, axis_verified=True, offset_m=.12,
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
        else:
            args["destination"] = dst
        facts.update(moved_object_ids=[prior["instance_id"]], released=True, protected_stationary=True,
                     final_plan_offset_m=.12, bypassed_protected_cup=True, regrasp_observed=True)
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
        for index, (src, dst) in enumerate((("left", "center"), ("right", "left"), ("center", "right"))):
            initial[dst] = initial.pop(src)
            _table_row(rows, "brown", initial, anchor=reference, skill="move_slot", src=src, dst=dst, p0=index == 0)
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
