"""Synthetic transfer evidence, with no skill executor or physical claims."""
from copy import deepcopy

import pytest

from scene_memory.table_transfer import review_transfer
from scripts.fixture_619_transfer import transfer_attempt, transfer_cases


@pytest.mark.parametrize("name,data", list(transfer_cases()))
def test_each_prefix_is_replayable_and_does_not_mutate_the_inputs(name, data):
    checkpoint, rows = data
    before = deepcopy(data)
    for index, row in enumerate(rows):
        result = review_transfer(checkpoint, rows[:index])
        assert result["real_dispatch_authorized"] is result["physical_result_verified"] is False
        if row["event"] == "action":
            assert result["status"] == "candidate"
            assert result["action"] == {k: row[k] for k in ("skill", "item_id", "destination_id")}
        else:
            assert result["status"] in ("needs_observation", "waiting")
            assert result["observation_request"]["allows_motion"] is False
    final = review_transfer(checkpoint, rows)
    if name == "bypass_blocked":
        assert final["status"] == "blocked" and final["state"]["brown_moves"] == 1
        assert final["state"]["stored"] == 0
    else:
        assert final["status"] == "effect_verified" and final["pending_call_id"] is None
        assert final["state"]["brown_moves"] == (3 if name == "reversed_order" else 0)
        assert final["state"]["stored"] == 2
        assert final["state"]["long"] == {"store1": "L1", "store2": "L2"}
        assert final["verified_subgoal_ids"][-1] == "both_tables"
    assert final["candidate_id"] is None and data == before


def test_only_the_long_table_order_changes_the_decision_on_the_same_brown_table():
    cp, reversed_rows = transfer_attempt()
    same_cp, same_rows = transfer_attempt(same=True)
    assert cp == same_cp and same_rows[1] == reversed_rows[1]
    first = review_transfer(cp, reversed_rows[:2])
    assert first["state"]["reference_order"] == ["white", "blue"]
    assert first["action"]["item_id"] == "B1"
    assert first["action"]["destination_id"] == "B:center"
    second = review_transfer(cp, same_rows[:2])
    assert second["state"]["reference_order"] == ["blue", "white"]
    assert second["candidate_id"] is None and "demo" in second["verified_subgoal_ids"]


def test_orders_are_observed_instead_of_assumed():
    cp, rows = transfer_attempt()
    for row in rows:
        for obj in row.get("slots", {}).values():
            if obj:
                obj["color"] = {"white": "blue", "blue": "white"}[obj["color"]]
                obj["id"] += "-other"
        if row["event"] == "action":
            row["item_id"] += "-other"
    final = review_transfer(cp, rows)
    assert final["status"] == "effect_verified"
    assert final["state"]["reference_order"] == ["blue", "white"]
    assert final["state"]["brown"] == {"left": "B2-other", "right": "B1-other"}


@pytest.mark.parametrize("index,field,value", [
    (0, "desk_id", "B"), (0, "full_view", 1), (0, "perspective", "opposite"),
    (1, "desk_id", "L"), (1, "hands_clear", False), (1, "perspective", None),
    (1, "buffer_clear", False), (1, "buffer_clear", None), (3, "bypass_clear", 1),
    (5, "regrasp_clear", False), (7, "grasp_clear", None), (7, "grasp_clear", False),
    (8, "brown_unchanged_since", "old"), (8, "in_use", None), (8, "storage_clear", False),
    (10, "in_use", True), (10, "storage_clear", None), (10, "brown_unchanged_since", None),
    (12, "signup_clear", False), (12, "brown_unchanged_since", "unrelated"), (12, "in_use", True),
    (5, "protected_stationary", False),
    (13, "long_unchanged_since", "old"), (13, "grasp_clear", False), (13, "perspective", "opposite"),
])
def test_uncertain_or_unsafe_view_prohibits_action_and_completion(index, field, value):
    cp, rows = transfer_attempt()
    rows[index][field] = value
    result = review_transfer(cp, rows[:index+1])
    assert result["status"] in ("needs_observation", "waiting", "blocked")
    assert result["action"] is None
    assert review_transfer(cp, rows)["status"] != "effect_verified"


@pytest.mark.parametrize("index,slot,change", [
    (0, "left", dict(color="blue")), (0, "right", dict(id="L1")),
    (1, "left", dict(id="L2")), (1, "right", dict(kind="bowl")),
    (3, "center", dict(id="replacement")), (3, "right", dict(stable=False)),
    (5, "left", dict(id="L1")), (5, "center", dict(occluded=True)),
    (7, "right", dict(color="white")), (8, "left", dict(id="B1")),
    (10, "store1", dict(id="L2")), (12, "store2", dict(stable=False)),
    (13, "left", dict(id="B1")),
])
def test_identity_and_stability_at_each_step(index, slot, change):
    cp, rows = transfer_attempt()
    rows[index]["slots"][slot].update(change)
    result = review_transfer(cp, rows[:index+1])
    assert result["status"] in ("blocked", "needs_observation")
    assert result["candidate_id"] is None


def test_post_move_slot_must_be_explicitly_observed_before_next_move():
    cp, rows = transfer_attempt()
    receipt, complete = rows[2:4]
    incomplete = deepcopy(complete)
    del incomplete["slots"]["left"]
    pending = review_transfer(cp, rows[:3] + [incomplete])
    assert pending["status"] == "needs_observation"
    assert pending["pending_call_id"] == receipt["call_id"] and pending["state"]["brown_moves"] == 0
    fresh = dict(complete, seq=9, call_id="again", frame_ref="fresh")
    checked = review_transfer(cp, rows[:3] + [incomplete, fresh])
    assert checked["candidate_id"] == "B2" and checked["state"]["brown_moves"] == 1
    early = dict(rows[4], related_call_id=receipt["call_id"])
    assert review_transfer(cp, rows[:3] + [incomplete, early])["status"] == "blocked"
    failed = dict(complete, slots=rows[1]["slots"])
    assert review_transfer(cp, rows[:3] + [failed])["status"] == "blocked"


def test_wait_for_free_long_table_requires_new_evidence_never_force_cleanup():
    cp, rows = transfer_attempt(same=True, wait=True)
    waiting = review_transfer(cp, rows[:3])
    assert waiting["status"] == "waiting" and waiting["state"]["stored"] == 0
    assert review_transfer(cp, rows[:4])["candidate_id"] == "L1"
    early_action = dict(rows[4], related_call_id=rows[2]["call_id"])
    assert review_transfer(cp, rows[:3] + [early_action])["status"] == "blocked"
    rows[3]["frame_ref"] = rows[2]["frame_ref"]
    assert review_transfer(cp, rows)["status"] == "paused"


def test_cannot_clear_reference_early_or_treat_action_ack_as_effect():
    cp, rows = transfer_attempt()
    early = dict(rows[9], related_call_id=rows[1]["call_id"])
    assert review_transfer(cp, rows[:2] + [early])["status"] == "blocked"
    rows[11]["status"] = "timeout"
    result = review_transfer(cp, rows)
    assert result["status"] == "paused" and result["state"]["stored"] == 1
    assert result["pending_call_id"] == rows[11]["call_id"]


def test_recorded_collateral_motion_cannot_be_hidden_by_matching_slots():
    cp, rows = transfer_attempt()
    rows[2]["moved_object_ids"] = ["B1", "L1"]
    assert review_transfer(cp, rows)["status"] == "blocked"
