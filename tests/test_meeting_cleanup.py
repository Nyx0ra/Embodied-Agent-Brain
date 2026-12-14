"""Evidence and continuation checks for synthetic task 03 only."""
from copy import deepcopy

import pytest

from scene_memory.box_outcome import BOX_CHECKS
from scene_memory.meeting_cleanup import review_cleanup
from scripts.fixture_619_cleanup import cleanup_attempt, cleanup_cases


@pytest.mark.parametrize("name,attempt", list(cleanup_cases()))
def test_branch_progress_never_credits_a_receipt_alone(name, attempt):
    cp, rows = attempt
    before = deepcopy(attempt)
    offered = []
    for i, row in enumerate(rows):
        result = review_cleanup(cp, rows[:i])
        assert result["physical_result_verified"] is result["real_dispatch_authorized"] is False
        if row["event"] == "action":
            assert result["status"] == "candidate"
            assert all(result["action"][k] == row[k] for k in ("skill", "item_id", "destination_id"))
            offered.append(row["skill"])
            pending = review_cleanup(cp, rows[:i+1])
            assert pending["verified_subgoal_ids"] == result["verified_subgoal_ids"]
            assert pending["observation_request"]["related_call_id"] == row["call_id"]
            assert pending["candidate_id"] is None
    final = review_cleanup(cp, rows)
    assert final["candidate_id"] is None and final["observation_request"] is None
    assert final["state"]["assistance"] == ("manual_open" if name == "manual_open" else None)
    assert final["state"]["drawer_origin"] == {
        "manual_open": "human", "robot_open": "robot"}.get(name, "already_open")
    expected = ["store_bowl", "close_drawer", "discard_carton"]
    if name == "box_not_empty":
        assert final["status"] == "blocked" and final["reason"] == "box_not_empty"
        assert final["verified_subgoal_ids"] == ["drawer", "carton"]
        assert final["state"]["desk_clear"] is None
    else:
        assert final["status"] == "effect_verified"
        assert final["verified_subgoal_ids"] == ["drawer", "carton", "box", "desk"]
        assert final["state"]["desk_clear"] is True
        if name == "robot_open":
            expected.insert(0, "open_drawer")
        expected.append("move_box")
    assert offered == expected and attempt == before


@pytest.mark.parametrize("change", [
    {"id": "box-1"}, {"id": "drawer-1"}, {"kind": "box"}, {"size": "large"}, {"color": "brown"},
])
def test_cannot_bind_disposal_by_inventory_order_or_ambiguous_identity(change):
    cp, rows = cleanup_attempt()
    rows[0]["inventory"][1].update(change)
    assert review_cleanup(cp, rows[:1])["candidate_id"] is None
    cp, rows = cleanup_attempt()
    rows[0]["inventory"].reverse()
    assert review_cleanup(cp, rows)["status"] == "effect_verified"


def test_human_open_must_be_attributed_without_bypassing_pending_call():
    cp, rows = cleanup_attempt(drawer="manual")
    del rows[1]["assistance"]
    assert review_cleanup(cp, rows)["reason"] == "unattributed_drawer_open"
    cp, rows = cleanup_attempt(drawer="closed")
    rows[2]["assistance"] = "manual_open"
    assert review_cleanup(cp, rows)["status"] == "blocked"
    rows[1]["status"] = "timeout"
    assert review_cleanup(cp, rows)["status"] == "paused"


@pytest.mark.parametrize("index,change", [
    (0, dict(drawer_id="other")), (0, dict(space_for_bowl=False)), (0, dict(occluded_by="carton-1")),
    (1, dict(item_id="carton-1")), (2, dict(bowl_inside=False)), (2, dict(bowl_stable=False)),
    (2, dict(hands_clear=False)), (2, dict(drawer_open=False)), (2, dict(bowl_id="new")),
    (3, dict(skill="discard_carton")), (4, dict(drawer_open=True)), (4, dict(bowl_retained=False)),
    (5, dict(pedal_reachable=False)), (5, dict(box_on_table=False)), (5, dict(turn_clear=False)),
    (5, dict(carton=dict(id="box-1", kind="carton", size="small", color="white"))),
    (5, dict(carton=dict(id="carton-1", kind="carton", size="large", color="white"))),
    (6, dict(item_id="box-1")), (6, dict(destination_id="mat-1")),
    (6, dict(moved_object_ids=["carton-1", "box-1"])), (7, dict(carton_id="box-1")),
    (7, dict(carton_in_bin=False)), (7, dict(lid_closed=False)), (7, dict(pedal_released=False)),
    (7, dict(stance_stable=False)), (7, dict(carton_intact=False)), (7, dict(box_on_table=False)),
    (8, dict(mat_clear=False)), (8, dict(mat_fits=False)), (8, dict(pedal_outside_landing=False)),
    (8, dict(box=dict(id="box-1", kind="carton", size="large"))),
    (9, dict(item_id="carton-1")), (10, dict(mat_id="other")), (10, dict(pedal_clear=False)),
    (10, dict(held_with_both_hands=False)), (10, dict(stable_before_release=False)),
    (11, dict(bowl_retained=False)), (11, dict(bowl_id="other")), (11, dict(equipment_reference="stale")),
    (10, dict(box_id="other")), (11, dict(previously_occluded_by="other")), (11, dict(drawer_open=True)),
    (11, dict(zone_id="other")), (11, dict(box_on_mat=False)), (11, dict(returned_and_settled=False)),
    (11, dict(desk_clear=False)), (11, dict(equipment_unchanged={"monitor-1": False})),
    (5, dict(equipment_unchanged={"keyboard-1": False})),
])
def test_observed_conflict_cannot_be_repaired_by_unrelated_later_steps(index, change):
    cp, rows = cleanup_attempt()
    rows[index].update(change)
    result = review_cleanup(cp, rows)
    assert result["status"] == "blocked" and result["candidate_id"] is None
    assert "desk" not in result["verified_subgoal_ids"]


@pytest.mark.parametrize("index,change", [
    (0, dict(drawer_open=1)), (0, dict(inventory_visible=False)), (2, dict(hands_clear=None)),
    (4, dict(bowl_retained=None)), (7, dict(phases=None)), (7, dict(pedal_released=1)),
    (8, dict(box_empty=None)), (8, dict(contents_visible=False)), (8, dict(pedal_outside_landing=None)),
    (11, dict(zone_visible=False)), (11, dict(equipment_unchanged={"monitor-1": True})),
])
def test_unknown_stops_before_next_action(index, change):
    cp, rows = cleanup_attempt()
    rows[index].update(change)
    result = review_cleanup(cp, rows[:index+1])
    assert result["status"] == "needs_observation" and result["candidate_id"] is None
    assert result["observation_request"]["allows_motion"] is False


@pytest.mark.parametrize("check", BOX_CHECKS)
def test_box_outcome_preserves_prior_goals_and_can_reinspect_same_attempt(check):
    cp, rows = cleanup_attempt()
    view = rows[10]
    recheck = dict(view, seq=20, call_id="retry", frame_ref="second-view")
    view[check] = None
    pending = review_cleanup(cp, rows[:11])
    assert pending["verified_subgoal_ids"] == ["drawer", "carton"]
    assert pending["pending_call_id"] == rows[9]["call_id"]
    retry = review_cleanup(cp, rows[:11]+[recheck])
    assert retry["verified_subgoal_ids"] == ["drawer", "carton", "box"]
    assert retry["pending_call_id"] is None and retry["state"]["desk_clear"] is None
    assert retry["state"]["invalidated_by"] == rows[9]["call_id"]
    view[check] = False
    assert review_cleanup(cp, rows[:11]+[recheck])["status"] == "blocked"


def test_bin_terminal_pose_cannot_prove_order_of_pedal_disposal():
    cp, rows = cleanup_attempt()
    phases = rows[7]["phases"]
    phases[3], phases[4] = phases[4], phases[3]
    result = review_cleanup(cp, rows)
    assert result["reason"] == "pedal_order_conflict"
    assert result["verified_subgoal_ids"] == ["drawer"]


def test_exposed_desk_needs_a_fresh_return_frame_even_if_prior_view_claims_clear():
    cp, rows = cleanup_attempt()
    rows[0]["desk_clear"] = True
    pending = review_cleanup(cp, rows[:-1])
    assert pending["status"] == "needs_observation" and pending["state"]["desk_clear"] is None
    rows[-1]["frame_ref"] = rows[0]["frame_ref"]
    assert review_cleanup(cp, rows)["status"] == "paused"
