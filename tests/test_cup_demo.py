"""Offline contrasts for the borrowed cup, including the assisted demo."""
from copy import deepcopy

import pytest

from scene_memory.cup_demo import review_demo
from scripts.fixture_619_effects import cup_attempt as sample


@pytest.mark.parametrize("manual", [True, False])
@pytest.mark.parametrize("white", [True, False])
def test_synthetic_effect_keeps_assistance_and_identity_limits(manual, white):
    state, rows, events = sample(manual=manual, white=white)
    before = deepcopy((state, rows, events))
    ready = review_demo(state, rows, events[:-2])
    assert ready["status"] == "pour_candidate" and ready["candidate_id"] == ("cup-2" if white else "cup-1")
    assert ready["receiver_id"] == "bowl-1" and ready["protected_object_ids"] == ["cup-1" if white else "cup-2"]
    pending = review_demo(state, rows, events[:-1])
    assert pending["status"] == "needs_observation" and pending["candidate_id"] is None
    assert pending["observation_request"]["related_call_id"] == "p"
    result = review_demo(state, rows, events)
    assert result["status"] == "effect_verified" and result["candidate_id"] is None
    assert result["return_verified"] is (not manual)
    assert result["assistance"] == ("manual_return" if manual else None)
    assert result["physical_identity"] == "unknown"
    assert result["physical_result_verified"] is result["real_dispatch_authorized"] is False
    assert before == (state, rows, events)


def test_return_receipt_requires_fresh_home_evidence_and_no_long_desk_bypass():
    state, rows, events = sample()
    result = review_demo(state, rows, events[:1])
    assert result["status"] == "needs_observation" and not result["return_verified"]
    assert result["observation_request"]["related_call_id"] == "r"
    assert review_demo(state, rows, events[1:])["status"] == "blocked"
    rows[0]["observed"] = rows[1]["observed"]
    result = review_demo(state, rows, events)
    assert result["status"] == "report_location" and result["candidate_id"] is None
    assert not result["return_verified"]


@pytest.mark.parametrize("index", [0, 2])
@pytest.mark.parametrize("change", [
    {"status": "timeout"}, {"status": "unknown"}, {"control_released": False},
    {"receiver_accepted": None}, {"stopped": 1},
])
def test_unsettled_receipt_pauses_even_with_good_followups(index, change):
    state, rows, events = sample()
    events[index].update(change)
    result = review_demo(state, rows, events)
    assert result["status"] == "paused"
    assert result["candidate_id"] is result["observation_request"] is None


@pytest.mark.parametrize("index,change", [
    (0, {"held_in_transit": False}), (0, {"grasped_before_walk": 1}),
    (0, {"settled_before_release": None}), (0, {"released": False}),
    (0, {"from_desk_id": "L"}), (0, {"item_id": "cup-2"}), (0, {"related_call_id": "o2"}),
    (1, {"related_call_id": "o3"}), (1, {"pour_space_clear": False}), (1, {"assistance": "manual_return"}),
    (1, {"independent_of_executor": False}), (1, {"protected_stationary": False}),
    (2, {"receiver_id": "cup-2"}), (2, {"item_id": "cup-2"}), (2, {"related_call_id": "r"}),
    (3, {"tilt_toward_id": "cup-2"}), (3, {"tilted_item_id": "cup-2"}),
    (3, {"tilt_seq": 6}), (3, {"tilt_seq": 8}), (3, {"tilt_seq": 7.0}),
    (3, {"tilt_frame_ref": "end"}), (3, {"frame_ref": "after-return"}),
    (3, {"protected_stationary": False}), (3, {"upright": False}), (3, {"hands_clear": False}),
    (3, {"stable": False}), (3, {"fresh_after_settle": False}), (3, {"independent_of_executor": 1}),
    (3, {"related_call_id": "r"}), (3, {"task_id": "x"}), (3, {"scene_version": "new"}),
    (3, {"desk_id": "S"}), (3, {"real_dispatch_authorized": True}),
])
def test_invalid_record_cannot_verify(index, change):
    state, rows, events = sample()
    events[index].update(change)
    result = review_demo(state, rows, events)
    assert result["status"] not in {"effect_verified", "pour_candidate"}
    assert result["candidate_id"] is None


@pytest.mark.parametrize("index", [1, 3])
@pytest.mark.parametrize("obj,change", [
    (0, {"id": "replacement"}), (0, {"label": "white cup"}), (0, {"position": "center"}),
    (0, {"empty": False}), (1, {"id": "replacement"}), (1, {"position": "left"}),
    (2, {"id": "wrong-bowl"}), (2, {"position": "right"}), (2, {"label": "blue bowl"}),
])
def test_roles_and_home_slots_verified_before_and_after(index, obj, change):
    state, rows, events = sample()
    events[index]["observed"][obj].update(change)
    assert review_demo(state, rows, events[:index+1])["status"] not in {"effect_verified", "pour_candidate"}


def test_recheck_after_occlusion_needs_new_frame_and_latest_link():
    state, rows, events = sample()
    obscured = dict(events[1], cup_area_visibility="partial")
    fresh = dict(events[1], call_id="v2", seq=6, frame_ref="new")
    prefix = [events[0], obscured]
    assert review_demo(state, rows, prefix)["status"] == "needs_observation"
    assert review_demo(state, rows, prefix+[fresh])["status"] == "pour_candidate"
    stale = dict(events[2], seq=7)
    assert review_demo(state, rows, prefix+[fresh, stale])["status"] == "blocked"
    final = dict(events[3], seq=9, tilt_seq=8)
    assert review_demo(state, rows, prefix+[fresh, dict(stale, related_call_id="v2"), final])["status"] == "effect_verified"


def test_missing_motion_evidence_cannot_be_inferred_from_a_static_cup():
    state, rows, events = sample()
    del events[3]["tilt_frame_ref"]
    assert review_demo(state, rows, events)["status"] == "needs_observation"


def test_protected_cup_displaced_then_restored_stays_blocked():
    state, rows, events = sample()
    moved = dict(events[3], protected_stationary=False)
    later = dict(events[3], seq=10, tilt_seq=9, frame_ref="later", tilt_frame_ref="tilt2", call_id="later")
    assert review_demo(state, rows, events[:3]+[moved, later])["status"] == "blocked"


@pytest.mark.parametrize("change", [{"id": "cup-2"}, {"id": "different"}, {"position": "right"}, {"position": None}])
def test_slot_contradictions_prevent_return_verification(change):
    state, rows, events = sample()
    state["cup_slots"]["blue"].update(change)
    assert review_demo(state, rows, events)["status"] == "blocked"


def test_only_departure_differs_for_manually_restored_views():
    a, b = [sample(manual=True, white=w) for w in (False, True)]
    assert a[1] == b[1] and a[2][0] == b[2][0]
    assert {k for k in a[0] if a[0][k] != b[0][k]} == {"visible_cups"}
    assert review_demo(a[0], a[1], b[2])["status"] == "blocked"


def test_return_progress_does_not_depend_on_bowl_position():
    state, rows, events = sample()
    before = deepcopy(events[1])
    before["observed"][2]["position"] = "side"
    first = [events[0], before]
    result = review_demo(state, rows, first)
    assert result["status"] == "needs_observation" and result["reason"] == "bowl_not_centered"
    assert result["return_verified"] and result["location"] == state["desk_id"]
    assert result["candidate_id"] is None and result["observation_request"]["event"] == "cup_view"
    assert review_demo(state, rows, first+events[2:])["status"] == "blocked"
    fresh = dict(events[1], call_id="v2", seq=6, frame_ref="centered")
    assert review_demo(state, rows, first+[fresh])["status"] == "pour_candidate"


@pytest.mark.parametrize("clear,expected", [(False, "blocked"), (None, "needs_observation")])
def test_space_conflicts_with_pour_but_preserves_return(clear, expected):
    state, rows, events = sample()
    events[1]["pour_space_clear"] = clear
    result = review_demo(state, rows, events[:2])
    assert result["return_verified"] and result["candidate_id"] is None
    assert result["status"] == expected


def test_terminal_recheck_reuses_tilt_evidence_without_repeating_pour():
    state, rows, events = sample()
    events[3]["cup_area_visibility"] = "partial"
    result = review_demo(state, rows, events)
    assert result["status"] == "needs_observation" and result["candidate_id"] is None
    assert result["observation_request"]["related_call_id"] == "p"
    later = dict(events[3], seq=9, call_id="post", frame_ref="later", cup_area_visibility="full")
    for key in ("tilt_frame_ref", "tilt_seq", "tilted_item_id", "tilt_toward_id"):
        del later[key]
    result = review_demo(state, rows, events+[later])
    assert result["status"] == "effect_verified" and result["tilt_frame_ref"] == "tilt"
    assert review_demo(state, rows, events[:3]+[later])["status"] == "needs_observation"
