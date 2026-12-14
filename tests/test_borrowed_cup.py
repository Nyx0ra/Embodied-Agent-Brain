from copy import deepcopy

import pytest

from scripts.fixture_619_objects import cup_history
from scene_memory.borrowed_cup import review_cup


@pytest.fixture
def inputs():
    return cup_history("请找回借走的杯子，演示往碗里倒水。另一只杯子留在原处。")


def test_same_current_observation_depends_on_departure(inputs):
    history, current = inputs
    before = deepcopy(inputs)
    white_left, blue_left, unknown = [review_cup(row, [current]) for row in history]
    assert inputs == before
    for result, target, other, color, protected in (
        (white_left, "cup-1", "cup-2", "blue", "white"),
        (blue_left, "cup-2", "cup-1", "white", "blue"),
    ):
        assert result["status"] == "candidate"
        assert result["target_color"] == color
        assert result["candidate_id"] == target
        assert result["protected_color"] == protected
        assert result["protected_object_ids"] == [other]
        assert result["observation_request"] is None
    assert unknown["status"] == "needs_clarification"
    assert unknown["candidate_id"] is unknown["target_color"] is None
    for result in (white_left, blue_left, unknown):
        assert result["receiver_id"] == "bowl-1"
        assert result["assistance"] == "manual_return"
        assert result["physical_identity"] == "unknown"
        assert result["real_dispatch_authorized"] is False
        assert [e["call_id"] for e in result["evidence"]] == ["o1", "o2"]


def test_departure_alone_is_a_description_not_an_object_id(inputs):
    history, _ = inputs
    result = review_cup(history[0], [])
    assert result["status"] == "needs_observation"
    assert result["candidate_id"] is None
    assert result["target_color"] == "blue"
    assert result["observation_request"]["desk_id"] == "desk-1"


@pytest.mark.parametrize("change", [
    {"original_cups": ["blue", "blue"]}, {"original_cups": ["white"]},
    {"visible_cups": ["green"]}, {"visible_cups": []},
    {"visible_cups": ["blue", "white"]}, {"visible_cups": ["white", "white"]},
    {"cup_area_visibility": "occluded"}, {"cup_area_visibility": None},
])
def test_cannot_reconstruct_missing_history_from_return(inputs, change):
    history, current = inputs
    result = review_cup({**history[0], **change}, [current])
    assert result["status"] == "needs_clarification"
    assert result["target_color"] is result["candidate_id"] is None


@pytest.mark.parametrize("change", [
    {"task_id": "other"}, {"scene_version": "map-2"}, {"desk_id": "desk-2"},
    {"call_id": "o1"}, {"seq": 1}, {"seq": True}, {"seq": 2.5},
    {"source": "human_review"}, {"synthetic": 1}, {"real_dispatch_authorized": True},
    {"subgoal_id": "g1"}, {"assistance": "automatic"}, {"assistance": None},
    {"related_call_id": "unrelated"},
])
def test_foreign_or_unscoped_observation_cannot_bind(inputs, change):
    history, current = inputs
    result = review_cup(history[0], [{**current, **change}])
    assert result["status"] == "blocked"
    assert result["candidate_id"] is result["receiver_id"] is None


def test_binding_does_not_depend_on_order_position_or_fixture_id(inputs):
    history, current = inputs
    blue, white, bowl = current["observed"]
    current["observed"] = [bowl, dict(white, position="left"), dict(blue, position="right", id="x")]
    result = review_cup(history[0], [current])
    assert result["candidate_id"] == "x"
    assert result["protected_object_ids"] == ["cup-2"]


@pytest.mark.parametrize("change", [
    lambda a, b, c: [a, b, c, dict(a, id="another")],
    lambda a, b, c: [a, b, c, dict(b, id="another")],
    lambda a, b, c: [a, b, c, dict(c, id="another")],
    lambda a, b, c: [a, dict(b, id=a["id"]), c],
    lambda a, b, c: [a, b, dict(c, id="")],
    lambda a, b, c: [dict(a, empty=1), b, c],
    lambda a, b, c: [dict(a, empty=False), b, c],
    lambda a, b, c: [dict(a, label="possibly blue cup"), b, c],
    lambda a, b, c: [a, b, dict(c, position="left")],
    lambda a, b, c: [a, b, dict(c, label="green bowl")],
    lambda a, b, c: [a, c],
    lambda a, b, c: [a, b],
    lambda a, b, c: [None],
    lambda a, b, c: None,
])
def test_unconfirmed_return_does_not_leak_a_candidate(inputs, change):
    history, current = inputs
    current["observed"] = change(*current["observed"])
    result = review_cup(history[0], [current])
    assert result["candidate_id"] is None
    assert result["status"] != "candidate"


def test_new_occlusion_revokes_binding_until_fresh_observation(inputs):
    history, current = inputs
    hidden = dict(current, seq=3, call_id="o3", cup_area_visibility="partial")
    result = review_cup(history[0], [current, hidden])
    assert result["candidate_id"] is None
    assert result["protected_object_ids"] == ["cup-2"]
    missing = dict(hidden, cup_area_visibility="full", observed=current["observed"][::2])
    assert review_cup(history[0], [current, missing])["candidate_id"] is None
    assert result["status"] == "needs_observation"
    assert result["observation_request"]["desk_id"] == "desk-1"
    assert review_cup(history[0], [current, hidden, current])["status"] == "blocked"
    again = dict(current, seq=4, call_id="o4")
    assert review_cup(history[0], [current, hidden, again])["candidate_id"] == "cup-1"


@pytest.fixture
def search(inputs):
    history, current = inputs
    start = dict(history[0], search_desks={"long": "desk-2", "small": "desk-3"})
    long = dict(current, desk_id="desk-2", subgoal_id="search", observed=[])
    del long["assistance"]
    small = dict(long, seq=3, call_id="o3", desk_id="desk-3", observed=[current["observed"][0]])
    return start, long, small, dict(current, seq=4, call_id="o4")


def test_search_requires_known_exclusion_at_long_desk(search):
    start, long, small, current = search
    assert review_cup(start, [])["observation_request"]["desk_id"] == "desk-2"
    assert review_cup(start, [long])["observation_request"]["desk_id"] == "desk-3"
    assert review_cup(start, [small])["status"] == "blocked"
    assert review_cup(start, [long, current])["status"] == "blocked"
    for incomplete in (dict(long, observed=None), dict(long, cup_area_visibility="partial")):
        assert review_cup(start, [incomplete])["observation_request"]["desk_id"] == "desk-2"
        assert review_cup(start, [incomplete, small])["status"] == "blocked"
    empty = dict(small, observed=[])
    assert review_cup(start, [long, empty])["status"] == "needs_clarification"


def test_long_desk_report_stays_paused_despite_further_observations(search):
    start, long, small, current = search
    found = dict(long, observed=small["observed"])
    result = review_cup(start, [found])
    assert result["status"] == "report_location"
    assert result["location"] == "desk-2"
    assert result["reported_object_id"] == "cup-1"
    assert result["candidate_id"] is None
    assert review_cup(start, [found, small, current]) == result


def test_small_desk_reacquisition_checks_id_even_for_same_color(search):
    start, long, small, current = search
    result = review_cup(start, [long, small])
    assert result["status"] == "retrieval_candidate"
    assert result["candidate_id"] == "cup-1"
    assert result["assistance"] is None
    result = review_cup(start, [long, small, current])
    assert result["status"] == "candidate"
    assert result["assistance"] == "manual_return"
    replaced = dict(small, observed=[dict(small["observed"][0], id="replacement")])
    result = review_cup(start, [long, replaced, current])
    assert result["status"] == "needs_clarification"
    assert result["candidate_id"] is None


@pytest.mark.parametrize("desk_index", [0, 1])
def test_protected_color_away_from_home_contradicts_search(search, desk_index):
    start, long, small, current = search
    views = [long, small, current]
    views[desk_index]["observed"].append(dict(current["observed"][1], id="another"))
    result = review_cup(start, views)
    assert result["reason"] == "protected_color_away_from_home"
    assert result["candidate_id"] is None


@pytest.mark.parametrize("object_id", ["cup-1", "cup-2"])
def test_search_desk_id_cannot_change_roles(search, object_id):
    start, long, small, current = search
    long["observed"] = [dict(current["observed"][2], id=object_id)]
    result = review_cup(start, [long, small, current])
    assert result["reason"] == "object_identity_conflict"
    assert result["candidate_id"] is None


def test_reused_frame_cannot_prove_reacquisition(search):
    start, long, small, current = search
    small["frame_ref"] = current["frame_ref"] = "frame-3"
    result = review_cup(start, [long, small, current])
    assert result["status"] == "blocked"
    assert result["candidate_id"] is None
    current["frame_ref"] = "frame-4"
    assert review_cup(start, [long, small, current])["candidate_id"] == "cup-1"


def test_small_desk_recheck_must_confirm_the_same_candidate(search):
    start, long, small, _ = search
    unknown = dict(small, observed=[dict(small["observed"][0], empty=None)])
    result = review_cup(start, [long, unknown])
    assert result["observation_request"]["desk_id"] == "desk-3"
    recheck = dict(small, seq=4, call_id="o4")
    assert review_cup(start, [long, unknown, recheck])["candidate_id"] == "cup-1"
    recheck["observed"][0]["id"] = "replacement"
    assert review_cup(start, [long, unknown, recheck])["candidate_id"] is None
