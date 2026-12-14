"""Synthetic task 03 journals. No executor, camera or upstream checkout required."""
from copy import deepcopy

import pytest

from scene_memory.v6_cleanup_guard import check, fields


BIN = dict(carton_id="carton", box_id="box", bin_id="bin")
BEFORE = dict(BIN, stance_stable=True, pedal_reachable=True, turn_clear=True, carton_unique=True,
              large_box_distinct=True, bin_available=True)
DROPPED = dict(BIN, phases=["grasped", "turned", "pedal_down", "lid_open", "carton_released",
                            "pedal_up", "lid_closed", "balanced"],
               carton_in_bin=True, lid_closed=True, large_box_kept=True,
               carton_intact=True, pedal_released=True, stance_stable=True)
SOURCE = dict(box_id="box", bin_id="bin", mat_id="mat", zone_id="zone", equipment_ids=["pc", "screen"],
              box_bound=True, box_empty=True, mat_free=True, control_accepted=True, contents_visible=True,
              mat_fits=True, pedal_outside_landing=True)
LANDED = dict(box_id="box", mat_id="mat", held_with_both_hands=True, stable_before_release=True,
              box_off_table=True, released=True, withdrawn=True, stable=True, inside_mat=True, pedal_clear=True,
              workspace_clear=True, all_other_unchanged=True)
DESK = dict(box_id="box", mat_id="mat", zone_id="zone", previously_occluded_by="box",
            workspace_clear=True, all_other_unchanged=True,
            equipment_reference="frame-3", equipment_unchanged={"pc": True, "screen": True},
            returned_and_settled=True, zone_visible=True, desk_clear=True, box_on_mat=True,
            bowl_retained=True, drawer_open=False)


class Journal:
    def __init__(self):
        self.state = dict(log=[], scene_version=0, frame_id=None, frame_seq=0, after_call=None,
                          actions_verified=[], done=["drawer"])

    def request(self, goal, kind, **extra):
        s = self.state
        call = f"03.{len(s['log']) + 1:03}"
        req = dict(kind=kind, call_id=call, subgoal_id=goal, scene_version=s["scene_version"],
                   after_call=s["after_call"], **extra)
        s["log"].append(dict(event="request", request=req, input_frame=s["frame_id"]))
        return call

    def view(self, goal, facts, *, effect=False):
        s = self.state
        call = self.request(goal, "verify_effect" if effect else "observe", fields=list(facts))
        s["frame_seq"] += 1
        s["frame_id"] = frame = f"frame-{s['frame_seq']}"
        s["log"].append(dict(event="observation", call_id=call, observed=deepcopy(facts),
                             subgoal=goal, scene_version=s["scene_version"], frame_id=frame,
                             frame_seq=s["frame_seq"], after_call=s["after_call"]))
        if effect:
            s["log"].append(dict(event="verification", verdict="passed", action_id=s["after_call"],
                                 frame_id=frame, evidence_id=call))
            s["actions_verified"].append(s["after_call"])
            if goal != "box":
                s["done"].append(goal)

    def act(self, goal, skill):
        call = self.request(goal, "skill_preview", skill=skill)
        self.state.update(after_call=call, frame_id=None, scene_version=self.state["scene_version"] + 1)

    def discard(self):
        self.view("discard", BEFORE)
        self.act("discard", "discard_white_carton")

    def move(self):
        self.discard()
        self.view("discard", DROPPED, effect=True)
        self.view("box", SOURCE)
        self.act("box", "move_box")

    def land(self):
        self.move()
        self.view("box", LANDED, effect=True)


def test_only_supported_stages_extend_requests():
    assert fields("drawer", "observe") == ("bowl_stable", "hands_clear")
    assert set(fields("box", "return")) == set(DESK)
    for goal, kind in [("drawer", "verify_effect"), ("discard", "return"), ("water", "observe")]:
        assert not fields(goal, kind)
        assert check(goal, kind, {}, {})[0] is True


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"hands_clear": False}, False), ({"bowl_stable": None}, None), ({"hands_clear": 1}, None)])
def test_before_closing(changes, expected):
    assert check("drawer", "observe", {}, dict(dict(bowl_stable=True, hands_clear=True), **changes))[0] is expected


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"box_id": "carton"}, False), ({"pedal_reachable": None}, None),
    ({"turn_clear": False, "box_id": None}, False), ({"bin_id": ""}, None)])
def test_before_discard(changes, expected):
    assert check("discard", "observe", {}, dict(BEFORE, **changes))[0] is expected


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"phases": None}, None), ({"phases": DROPPED["phases"][::-1]}, False),
    ({"carton_id": "other"}, False), ({"pedal_released": False}, False),
    ({"stance_stable": False, "phases": None}, False), ({"carton_intact": 1}, None)])
def test_discard_bound_to_source(changes, expected):
    j = Journal()
    j.discard()
    assert check("discard", "verify_effect", j.state, dict(DROPPED, **changes))[0] is expected


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"box_id": "other"}, False), ({"mat_fits": False}, False),
    ({"contents_visible": False}, None), ({"equipment_ids": []}, None),
    ({"equipment_ids": ["box"]}, False), ({"equipment_ids": ["pc", "pc"]}, False)])
def test_before_lifting(changes, expected):
    j = Journal()
    j.discard()
    j.view("discard", DROPPED, effect=True)
    assert check("box", "observe", j.state, dict(SOURCE, **changes))[0] is expected


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"mat_id": "other"}, False), ({"held_with_both_hands": False}, False),
    ({"stable_before_release": None}, None), ({"pedal_clear": False}, False)])
def test_landing(changes, expected):
    j = Journal()
    j.move()
    assert check("box", "verify_effect", j.state, dict(LANDED, **changes))[0] is expected


@pytest.mark.parametrize("changes, expected", [
    ({}, True), ({"equipment_reference": "frame-4"}, False), ({"equipment_unchanged": {"pc": True}}, None),
    ({"equipment_unchanged": {"pc": False}}, False), ({"equipment_unchanged": {"other": True}}, False),
    ({"previously_occluded_by": "another"}, False), ({"zone_id": "other"}, False),
    ({"zone_visible": False}, None), ({"returned_and_settled": None}, None),
    ({"drawer_open": True}, False), ({"box_on_mat": False}, False)])
def test_return_to_desk_comparison(changes, expected):
    j = Journal()
    j.land()
    facts = dict(DESK, **changes)
    j.view("box", facts)
    original = deepcopy(j.state)
    assert check("box", "return", j.state, facts)[0] is expected
    assert original == j.state


def test_landing_is_not_the_return_frame():
    j = Journal()
    j.land()
    assert check("box", "return", j.state, DESK)[0] is None


@pytest.mark.parametrize("change", ["old_seq", "another_call", "wrong_effect", "unverified", "other_facts",
                                   "unbound_preview", "missing_pedal", "changed_handling"])
def test_no_reuse_across_views_or_calls(change):
    j = Journal()
    j.land()
    j.view("box", DESK)
    state = j.state
    rows = state["log"]
    if change == "old_seq":
        rows[-1]["frame_seq"] = state["frame_seq"] = 3
    if change == "another_call":
        rows[-1]["after_call"] = "other"
    if change == "wrong_effect":
        rows[-3]["evidence_id"] = "other"
    if change == "unverified":
        state["actions_verified"].clear()
    if change == "other_facts":
        rows[-1]["observed"].pop("equipment_unchanged")
    if change == "unbound_preview":
        next(r for r in rows if r.get("request", {}).get("skill") == "move_box")["input_frame"] = "old"
    if change == "missing_pedal":
        next(r for r in rows if "phases" in r.get("observed", {}))["observed"].pop("phases")
    if change == "changed_handling":
        next(r for r in rows if "stable_before_release" in r.get("observed", {}))["observed"]["stable_before_release"] = False
    assert check("box", "return", state, DESK)[0] is not True
