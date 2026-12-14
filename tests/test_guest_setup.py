"""Task 01 facts and order, independent of a planner or physical action."""
from copy import deepcopy

import pytest

from scene_memory.guest_setup import review_guest
from scripts.fixture_619_guest import guest_attempt, guest_cases


@pytest.mark.parametrize("ready", [0, 1, 2, 3])
@pytest.mark.parametrize("water_first", [False, True])
def test_candidates_and_receipts_at_every_prefix(ready, water_first):
    cp, rows = guest_attempt(ready=ready, water_first=water_first and ready < 3)
    before = deepcopy((cp, rows))
    pushes, drinks = [], []
    for index, row in enumerate(rows):
        result = review_guest(cp, rows[:index])
        assert result["real_dispatch_authorized"] is result["physical_result_verified"] is False
        if row["event"] == "action":
            assert result["status"] == "candidate"
            assert result["action"] == {k: row[k] for k in ("skill", "item_id", "destination_id")}
            (pushes if row["skill"] == "push_chair" else drinks).append(row["destination_id"])
        else:
            assert result["status"] == "needs_observation"
            assert result["candidate_id"] is None
            assert result["observation_request"]["related_call_id"] == row["related_call_id"]
            if index and rows[index - 1]["event"] == "action":
                assert result["pending_call_id"] == row["related_call_id"]
                assert rows[index - 1]["destination_id"] not in result["verified_subgoal_ids"]
    assert pushes == cp["seat_slots"][ready:] and drinks == cp["edge_slots"]
    final = review_guest(cp, rows)
    assert final["status"] == "effect_verified" and final["candidate_id"] is None
    assert final["verified_subgoal_ids"] == cp["seat_slots"] + cp["edge_slots"] + ["entry"]
    assert (cp, rows) == before


def test_route_forecast_changes_the_next_candidate_only_when_last_seat_matters():
    cp, rows = guest_attempt()
    assert review_guest(cp, rows[:5])["action"]["item_id"] == "chair-2"
    rows[4]["table_access_after_last"] = None
    assert review_guest(cp, rows[:5])["status"] == "needs_observation"
    rows[4]["table_access_after_last"] = False
    result = review_guest(cp, rows[:5])
    assert result["station_id"] == "brown" and result["candidate_id"] is None
    assert review_guest(cp, rows[:6])["status"] == "blocked"
    rows[4]["path_to_table_clear"] = False
    assert review_guest(cp, rows[:5])["status"] == "blocked"
    cp, rows = guest_attempt(water_first=True)
    assert [r["skill"] for r in rows if r["event"] == "action"] == [
        "push_chair", "push_chair", "place_drink", "place_drink", "place_drink", "push_chair"]
    rows[-5]["path_back_clear"] = False
    assert review_guest(cp, rows)["status"] == "blocked"


def test_substitute_required_explicitly_and_reported():
    cp, rows = guest_attempt(substitute=True)
    result = review_guest(cp, rows)
    assert result["state"]["substitute"] is True and result["reason"] == "substitute_setup"
    cp["drink_kind"] = "water_bottle"
    assert review_guest(cp, rows)["status"] != "effect_verified"
    assert [review_guest(*case)["status"] for _, case in guest_cases()] == ["effect_verified"] * 4 + ["blocked"]


@pytest.mark.parametrize("change", [
    dict(seat_slots=["only"]), dict(edge_slots=["a", "a", "b"]), dict(screen_ids=["A", "A"]),
    dict(drink_kind="any"), dict(sofa_id="brown"), dict(entry_id=[]),
])
def test_unknown_layout(change):
    cp, rows = guest_attempt()
    assert review_guest(dict(cp, **change), rows)["status"] == "blocked"


@pytest.mark.parametrize("index,kind,item,change", [
    (0, "chairs", 0, dict(color="white")), (0, "chairs", 0, dict(empty=False)),
    (0, "chairs", 0, dict(wheeled=False)), (0, "chairs", 0, dict(aligned_behind=1)),
    (2, "chairs", 0, dict(faces="wall")), (2, "chairs", 0, dict(stable=False)),
    (2, "chairs", 0, dict(color="blue")), (2, "chairs", 0, dict(wheeled=False)),
    (2, "chairs", 0, dict(empty=False)), (4, "chairs", 0, dict(color="blue")),
    (2, "chairs", 0, dict(slot="outer")), (2, "chairs", 1, dict(rear_access_clear=False)),
    (4, "chairs", 0, dict(slot="staging")), (4, "chairs", 0, dict(faces=None)),
    (4, "chairs", 2, dict(id="chair-1")), (7, "drinks", 0, dict(id="chair-0")),
    (7, "drinks", 1, dict(kind="cup")), (9, "drinks", 0, dict(occluded=True)),
    (9, "drinks", 0, dict(stable=False)), (11, "drinks", 0, dict(upright=False)),
    (13, "drinks", 0, dict(slot="supply")), (-1, "drinks", 1, dict(id="drink-2")),
    (-1, "chairs", 1, dict(empty=False)), (-1, "drinks", 2, dict(stable=None)),
])
def test_identity_route_and_protection_fail_closed(index, kind, item, change):
    cp, rows = guest_attempt()
    rows[index][kind][item].update(change)
    result = review_guest(cp, rows[:index + 1] if index >= 0 else rows)
    assert result["status"] in ("needs_observation", "blocked")
    assert result["candidate_id"] is None
    if index >= 0:
        assert result.get("station_id") is None


@pytest.mark.parametrize("index,change", [
    (0, dict(station_id="door")), (1, dict(moved_object_ids=["chair-0", "chair-1"])),
    (2, dict(hands_clear=False)), (2, dict(protected_stationary=False)),
    (3, dict(status="timeout")), (4, dict(seats_visible=1)), (6, dict(path_to_table_clear=False)),
    (7, dict(free_edge_slots=["edge-1"])), (9, dict(free_edge_slots=["edge-2"])),
    (7, dict(center_clear=False)), (9, dict(withdrawal_clear=False)), (11, dict(pickup_clear=None)),
    (10, dict(item_id="drink-0")), (11, dict(station_id="other")),
    (13, dict(center_clear=False)), (13, dict(hands_clear=None)),
    (-1, dict(entry_clear=False)), (-1, dict(entry_clear=None)), (-1, dict(center_clear=False)),
    (-1, dict(drinks_visible=False)), (-1, dict(protected_stationary=None)),
])
def test_incomplete_effects_do_not_release_next_action(index, change):
    cp, rows = guest_attempt()
    rows[index].update(change)
    result = review_guest(cp, rows[:index + 1] if index >= 0 else rows)
    assert result["status"] in ("blocked", "paused", "needs_observation")
    assert result["candidate_id"] is None


def test_fresh_recheck_confirms_once_and_reuses_the_pending_receipt():
    cp, rows = guest_attempt()
    hidden = dict(rows[2], seats_visible=False)
    result = review_guest(cp, rows[:2] + [hidden])
    assert result["pending_call_id"] == rows[1]["call_id"]
    assert result["verified_subgoal_ids"] == []
    fresh = dict(rows[2], seq=10, call_id="again", frame_ref="new")
    result = review_guest(cp, rows[:2] + [hidden, fresh])
    assert result["verified_subgoal_ids"] == ["inner"]
    assert result["candidate_id"] == "chair-1"


def test_new_inventory_observed_after_incomplete_supply_sweep():
    cp, rows = guest_attempt()
    partial = dict(rows[7], drinks=rows[7]["drinks"][:2])
    result = review_guest(cp, rows[:7] + [partial])
    assert result["status"] == "needs_observation" and result["candidate_id"] is None
    fresh = dict(rows[7], seq=20, call_id="sweep", frame_ref="new", related_call_id=partial["call_id"])
    assert review_guest(cp, rows[:7] + [partial, fresh])["candidate_id"] == "drink-0"


def test_preexisting_seat_need_not_have_wheels():
    cp, rows = guest_attempt(ready=1)
    for row in rows:
        if "chairs" in row:
            row["chairs"][0].update(color="brown", wheeled=False)
    assert review_guest(cp, rows)["status"] == "effect_verified"
