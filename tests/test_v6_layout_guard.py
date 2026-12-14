"""Independent structured observations for the V6 table transfer guard."""
from copy import deepcopy

import pytest

from scene_memory.v6_layout_guard import check, fields


LONG = {"blue": "L-B", "white": "L-W"}
DEMO = {"blue": "D-B", "white": "D-W"}
BASE = dict(long_ids=LONG, demo_ids=DEMO, viewpoint_id="screen-facing")
ORDER = ["blue", None, "white"]
START = dict(BASE, reference_slots=ORDER, demo_slots=ORDER[::-1], reach_clear=True,
             distinct_tables=True, same_viewpoint=True)
READY = dict(START, demo_slots=ORDER, demo_ready=True)
CLEAR = dict(BASE, demo_ready=True, old_cups=["blue", "white"], storage_free=True,
             old_in_use=False, sign_in_ready=False, demo_slots=ORDER, independent_of_executor=True,
             demo_unchanged=True, demo_unchanged_since="t.1")
SWAPPED = dict(BASE, reference_slots=ORDER, demo_slots=[None, "white", "blue"], moved_cup="white",
               moved_object_ids=["D-W"], independent_of_executor=True)
STORED = dict(BASE, demo_ready=True, old_cups=["white"], long_ids={"white": "L-W"},
              demo_slots=ORDER, moved_object_ids=["L-B"], independent_of_executor=True, stored_cup="blue")


class Journal:
    def __init__(self):
        self.state = dict(log=[], after_call=None, actions_verified=[], frame_id=None, scene_version=0)
        self.n = 0

    def request(self, goal, kind, **details):
        self.n += 1
        req = dict(kind=kind, subgoal_id=goal, scene_version=self.state["scene_version"],
                   after_call=self.state["after_call"], call_id=f"t.{self.n}", **details)
        self.state["log"].append(dict(event="request", request=req, input_frame=self.state["frame_id"]))
        return req["call_id"]

    def see(self, goal, data, effect=False):
        call = self.request(goal, "verify_effect" if effect else "observe", fields=list(data))
        state = self.state
        frame = state["frame_id"] = "image-" + call
        state["log"].append(dict(event="observation", frame_id=frame, subgoal=goal, call_id=call,
                                 after_call=state["after_call"], scene_version=state["scene_version"],
                                 observed=deepcopy(data)))
        if effect:
            state["log"].append(dict(event="verification", verdict="passed", action_id=state["after_call"],
                                     evidence_id=call, frame_id=frame))
            state["actions_verified"].append(state["after_call"])
        return check(goal, "observe", state, data)[0] if not effect else None

    def action(self, goal, target, **params):
        call = self.request(goal, "skill_preview", skill="move_slot" if goal == "layout" else "store_old_cup",
                            target=target, parameters=params)
        self.state.update(after_call=call, frame_id=None, scene_version=self.state["scene_version"] + 1)


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"long_ids": None}, None), ({"viewpoint_id": " "}, None),
    ({"long_ids": DEMO}, False), ({"demo_ids": {"blue": "D-B", "white": "D-B"}}, False),
    ({"same_viewpoint": False}, False), ({"distinct_tables": False}, False),
    ({"demo_slots": ["white", "blue", None]}, False),
])
def test_initial_binding(change, expected):
    assert Journal().see("layout", {**START, **change}) is expected


def test_retry_needs_complete_view_and_must_keep_known_ids():
    journal = Journal()
    assert journal.see("layout", dict(START, long_ids=None)) is None
    assert journal.see("layout", dict(START, demo_ids=None)) is None
    assert journal.see("layout", START) is True
    assert journal.see("layout", dict(START, demo_ids=dict(DEMO, blue="another"))) is False


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"moved_object_ids": ["D-W", "L-B"]}, False), ({"moved_object_ids": ["L-W"]}, False),
    ({"moved_object_ids": None}, None), ({"independent_of_executor": False}, None),
    ({"reference_slots": ORDER[::-1]}, False), ({"demo_slots": ORDER}, False),
    ({"viewpoint_id": "other"}, False), ({"demo_ids": dict(DEMO, white="replaced")}, False),
])
def test_swap_record(change, expected):
    journal = Journal()
    journal.see("layout", START)
    journal.action("layout", "brown.white", src=0, dst=1)
    prior = deepcopy(journal.state)
    assert check("layout", "verify_effect", journal.state, {**SWAPPED, **change})[0] is expected
    assert journal.state == prior


def test_reversed_reference_changes_which_cup_moves_first():
    journal = Journal()
    assert journal.see("layout", dict(START, reference_slots=ORDER[::-1], demo_slots=ORDER)) is True
    journal.action("layout", "brown.blue", src=0, dst=1)
    effects = dict(SWAPPED, reference_slots=ORDER[::-1], demo_slots=[None, "blue", "white"],
                   moved_cup="blue", moved_object_ids=["D-B"])
    assert check("layout", "verify_effect", journal.state, effects)[0] is True


def test_verified_move_requires_exact_transition_and_source():
    journal = Journal()
    journal.see("layout", START)
    journal.action("layout", "brown.white", src=0, dst=1)
    journal.see("layout", SWAPPED, effect=True)
    assert journal.see("layout", START) is False
    view = dict(START, demo_slots=SWAPPED["demo_slots"])
    assert journal.see("layout", view) is True
    verdict = next(row for row in journal.state["log"] if row["event"] == "verification")
    verdict["frame_id"] = "unrelated"
    assert journal.see("layout", view) is None


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"demo_unchanged": False}, False), ({"demo_unchanged_since": "wrong"}, False),
    ({"demo_unchanged_since": None}, None), ({"old_in_use": True}, False),
    ({"demo_ready": False}, False), ({"old_cups": []}, False),
    ({"demo_ids": dict(DEMO, blue="replaced")}, False), ({"independent_of_executor": None}, None),
])
def test_clear_observation_needs_approved_layout_and_interval(change, expected):
    journal = Journal()
    assert journal.see("layout", READY) is True
    assert journal.see("clear", {**CLEAR, **change}) is expected


@pytest.mark.parametrize("changes", [
    {"demo_unchanged": False}, {"demo_unchanged_since": "other"}, {"viewpoint_id": "opposite"},
    {"demo_ids": dict(DEMO, white="replaced")}, {"long_ids": dict(LONG, blue="replaced")},
    {"demo_slots": ORDER[::-1]}, {"old_cups": ["white"]},
])
def test_wait_cannot_erase_a_disturbance(changes):
    journal = Journal()
    journal.see("layout", READY)
    journal.see("clear", dict(CLEAR, old_in_use=True, **changes))
    assert journal.see("clear", CLEAR) is False


@pytest.mark.parametrize("held_ids,expected", [({"white": "L-W"}, True), (None, True), (LONG, False)])
def test_wait_is_compared_to_remaining_inventory_at_each_step(held_ids, expected):
    journal = Journal()
    journal.see("layout", READY)
    journal.see("clear", dict(CLEAR, old_in_use=True))
    assert journal.see("clear", CLEAR)
    journal.action("clear", "long.blue")
    journal.see("clear", STORED, effect=True)
    remaining = dict(CLEAR, old_cups=["white"], long_ids={"white": "L-W"})
    journal.see("clear", dict(remaining, old_in_use=True, long_ids=held_ids, demo_unchanged=None))
    assert journal.see("clear", remaining) is expected


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"moved_object_ids": ["D-B"]}, False), ({"demo_slots": ORDER[::-1]}, False),
    ({"long_ids": LONG}, False), ({"stored_cup": "white"}, False),
    ({"long_ids": {"white": "same-color-replacement"}}, False),
])
def test_only_long_table_target_may_move(change, expected):
    journal = Journal()
    journal.see("layout", READY)
    journal.see("clear", CLEAR)
    journal.action("clear", "long.blue")
    assert check("clear", "verify_effect", journal.state, {**STORED, **change})[0] is expected


def test_signup_requires_both_verified_stores_and_fresh_final_view():
    journal = Journal()
    journal.see("layout", READY)
    journal.see("clear", CLEAR)
    journal.action("clear", "long.blue")
    journal.see("clear", STORED, effect=True)
    assert journal.see("clear", dict(CLEAR, old_cups=["white"], long_ids={"white": "L-W"}))
    journal.action("clear", "long.white")
    last = dict(STORED, old_cups=[], long_ids={}, moved_object_ids=["L-W"], stored_cup="white")
    assert check("clear", "verify_effect", journal.state, last)[0] is True
    journal.see("clear", last, effect=True)
    final = dict(CLEAR, old_cups=[], long_ids={}, sign_in_ready=True)
    assert journal.see("clear", final) is True
    assert journal.see("clear", dict(final, sign_in_ready=False)) is False
    assert journal.see("clear", dict(final, demo_unchanged=None)) is None


def test_only_table_views():
    assert fields("demo", "observe") == ()
    assert fields("layout", "skill_preview") == ()
    assert "demo_unchanged_since" in fields("clear", "observe")
