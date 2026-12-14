from copy import deepcopy

import pytest

from scene_memory.v6_retrieve_guard import check, fields


class Journal:
    def __init__(self, target="blue"):
        self.state = dict(log=[], scene_version=0, frame_id=None, after_call=None)
        self.target = target
        self.protected = "white" if target == "blue" else "blue"
        self.ids = {"blue": "blue-1", "white": "white-1"}

    def request(self, goal, kind, **values):
        state = self.state
        call = f"t04.{len(state['log'])}"
        request = dict(kind=kind, call_id=call, subgoal_id=goal, scene_version=state["scene_version"],
                       after_call=state["after_call"], **values)
        state["log"].append(dict(event="request", request=request, input_frame=state["frame_id"]))
        return request

    def view(self, goal, kind, facts, *, passed=False):
        request = self.request(goal, kind, fields=list(facts))
        state = self.state
        frame = f"frame-{request['call_id']}"
        state["frame_id"] = frame
        state["log"].append(dict(event="observation", call_id=request["call_id"], observed=deepcopy(facts),
                                 subgoal=goal, scene_version=state["scene_version"], frame_id=frame,
                                 after_call=state["after_call"]))
        if passed:
            state["log"].append(dict(event="verification", verdict="passed", action_id=state["after_call"],
                                     frame_id=frame, evidence_id=request["call_id"]))

    def action(self, goal, skill):
        request = self.request(goal, "skill_preview", skill=skill)
        self.state.update(after_call=request["call_id"], frame_id=None,
                          scene_version=self.state["scene_version"] + 1)

    def departure(self, **updates):
        self.view("retrieve", "observe", {"home_cups": [self.protected],
                                         "home_ids": {self.protected: self.ids[self.protected]}, **updates})

    def source(self, **updates):
        facts = {"small_cups": [self.target], "small_ids": {self.target: self.ids[self.target]},
                 "cup_empty": True, **updates}
        self.view("retrieve", "observe", facts)
        return facts

    def home(self, *, before):
        involvement = "empty_cup_id" if before else "used_cup_id"
        return {"home_ids": self.ids.copy(), "protected_cup_id": self.ids[self.protected],
                involvement: self.ids[self.target], "other_unchanged": True,
                **({"cup_empty": True} if before else {})}

    def returned(self, *, passed=True):
        self.departure()
        self.source()
        self.action("retrieve", "retrieve_cup")
        self.view("retrieve", "verify_effect", self.home(before=False), passed=passed)


@pytest.mark.parametrize("target", ["blue", "white"])
def test_guard_accepts_both_cup_roles_across_retrieve_and_tilt(target):
    journal = Journal(target)
    state = journal.state
    journal.departure()
    assert check("retrieve", "observe", state, journal.source())[0] is True
    journal.action("retrieve", "retrieve_cup")
    effects = journal.home(before=False)
    assert check("retrieve", "verify_effect", state, effects)[0] is True
    journal.view("retrieve", "verify_effect", effects, passed=True)

    journal.action("demo", "stage_bowl")
    journal.view("demo", "verify_effect", {"bowl_ready": True}, passed=True)
    before = journal.home(before=True)
    journal.view("demo", "observe", before)
    assert check("demo", "observe", state, before)[0] is True
    journal.action("demo", "tilt_empty")

    original = deepcopy(state)
    assert check("demo", "verify_effect", state, effects)[0] is True
    assert state == original
    assert effects == journal.home(before=False)


@pytest.mark.parametrize("empty, expected", [(False, False), (None, None), (1, None)])
def test_retrieve_requires_a_boolean_empty_observation_in_the_latest_frame(empty, expected):
    journal = Journal()
    journal.departure()
    journal.source()
    facts = journal.source(cup_empty=empty)
    assert check("retrieve", "observe", journal.state, facts)[0] is expected
    journal.action("retrieve", "retrieve_cup")
    assert check("retrieve", "verify_effect", journal.state, journal.home(before=False))[0] is expected


def test_departure_reinspection_can_supply_missing_evidence_before_search():
    journal = Journal()
    journal.departure(home_cups=None, home_ids=None)
    journal.departure(home_ids=None)
    journal.departure()
    assert check("retrieve", "observe", journal.state, journal.source())[0] is True


def test_small_table_reinspection_cannot_replace_an_observed_instance():
    journal = Journal()
    journal.departure()
    journal.source(cup_empty=None)
    facts = journal.source(small_ids={"blue": "blue-2"})
    assert check("retrieve", "observe", journal.state, facts) == (False, "target_identity_changed")


def test_source_id_cannot_come_from_unaccepted_facts_or_host_memory():
    journal = Journal()
    journal.departure()
    facts = journal.source()
    journal.state["log"][-1]["scene_version"] = -1
    journal.state["memory"] = {"borrowed": "blue", "small_ids": facts["small_ids"]}
    assert check("retrieve", "observe", journal.state, facts) == (None, "target_identity_unknown")


@pytest.mark.parametrize("role", ["target", "protected"])
@pytest.mark.parametrize("stage", ["retrieve_effect", "demo_observe", "demo_effect"])
def test_instance_replacement_stops_even_with_unchanged_color_and_flags(role, stage):
    journal = Journal()
    journal.returned()
    state = journal.state
    if stage == "demo_effect":
        journal.view("demo", "observe", journal.home(before=True))
        journal.action("demo", "tilt_empty")
    goal = "retrieve" if stage == "retrieve_effect" else "demo"
    kind = "observe" if stage == "demo_observe" else "verify_effect"
    facts = journal.home(before=kind == "observe")
    color = journal.target if role == "target" else journal.protected
    facts["home_ids"][color] = f"{color}-2"
    assert check(goal, kind, state, facts) == (False, f"{role}_identity_changed")


def test_tilt_requires_same_retrieved_instance_and_protected_cup_motion_evidence():
    journal = Journal()
    journal.returned()
    before = journal.home(before=True)
    before["empty_cup_id"] = journal.ids[journal.protected]
    assert check("demo", "observe", journal.state, before) == (False, "target_identity_changed")
    before["empty_cup_id"] = journal.ids[journal.target]
    journal.view("demo", "observe", before)
    journal.action("demo", "tilt_empty")
    after = journal.home(before=False)
    after["other_unchanged"] = None
    assert check("demo", "verify_effect", journal.state, after) == (None, "protected_motion_unknown")
    after["other_unchanged"] = False
    assert check("demo", "verify_effect", journal.state, after) == (False, "protected_cup_moved")
    after.update(other_unchanged=True, used_cup_id=journal.ids[journal.protected])
    assert check("demo", "verify_effect", journal.state, after) == (False, "target_identity_changed")


def test_demo_requires_an_accepted_same_action_return_effect():
    journal = Journal()
    journal.returned(passed=False)
    original = journal.home(before=True)
    assert check("demo", "observe", journal.state, original)[0] is None
    wrong = journal.home(before=False)
    wrong["used_cup_id"] = "blue-substitution"
    journal.view("retrieve", "verify_effect", wrong, passed=True)
    assert check("demo", "observe", journal.state, original) == (False, "target_identity_changed")


def test_only_cup_views_add_fields():
    assert fields("retrieve", "observe") == ("cup_empty", "small_ids")
    assert fields("demo", "observe") == ("home_ids", "empty_cup_id", "protected_cup_id")
    assert fields("retrieve", "verify_effect") == fields("demo", "verify_effect")
    assert fields("stage", "observe") == fields("retrieve", "skill_preview") == ()
