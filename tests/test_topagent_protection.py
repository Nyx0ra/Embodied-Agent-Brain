"""Protection belongs to independently reviewed story roles and native constraints."""

import pytest

from scene_memory.topagent_borrow_story import review_borrow
from scene_memory.topagent_desk_story import review_desk
from scene_memory.topagent_protection import cup_constraint, pending_protection_queries, validate_story_protection
from test_topagent_borrow_story import borrow_rows
from test_topagent_desk_story import desk_rows


@pytest.fixture(params=[("04", borrow_rows, review_borrow), ("05", desk_rows, review_desk)],
                ids=["borrow", "desk"])
def story(request):
    number, rows_for, review = request.param
    rows = rows_for()
    current = rows[-2]["observation_id"]
    report = dict(review(rows[:-1]), story=number, observation_id=current)
    return rows, review, report


def _declared(*sources):
    return dict(goals=[dict(id="protect", kind="constraint", protected_ids=[oid for oid, _, _ in sources])],
                protections={"protect": {oid: dict(observation_id=obs, label=label)
                                         for oid, obs, label in sources}})


def test_native_proposal_is_scoped_to_the_reviewed_role(story):
    rows, _, report = story
    observation = dict(subject="world", observation_id=report["observation_id"], data=rows[-2]["data"])
    state = dict(observations=[observation], object_requirements=[])
    goal = cup_constraint(report, state)
    oid = report["protection"]["observations"][report["observation_id"]]
    query = dict(target_label="cup", attributes={"color": "white"})
    assert goal["required_objects"] == [query] and goal["protected_ids"] == [oid]
    assert "required_objects" not in cup_constraint(report, dict(observations=[observation]))
    assert cup_constraint(dict(report, protection={}), state) is None
    assert cup_constraint(dict(report, target="white-instance"), state) is None
    assert cup_constraint(report, dict(state, protections={"other": {}})) is None
    guard = dict(target_label="cup", protect=True, other=True)
    assert cup_constraint(report, dict(state, object_requirements=[guard])) is None
    assert cup_constraint(report, dict(state, object_requirements=[dict(guard, other=False,
                                                                       attributes={"color": "blue"})])) is None
    reused = dict(subject="world", observation_id="later", data={"objects": {oid: {"noun": "table"}}})
    assert cup_constraint(report, dict(state, observations=[observation, reused])) is None
    observation["data"]["objects"]["other"] = {"noun": "cup"}
    assert cup_constraint(report, state) is None


def test_only_outstanding_protection_lookups_are_suggested():
    query = dict(target_label="cup", attributes={"color": "blue"})
    row = dict(query, status="not_queried", protect=True, goal_id="protection")
    assert pending_protection_queries([row, row]) == [query]
    assert pending_protection_queries([dict(row, status="missing_evidence"), dict(row, protect=False),
                                       dict(row, status="bound")]) == []


def test_modern_action_has_no_protection_argument_but_keeps_its_reference(story):
    rows, review, report = story
    assert report["decision"] == "review_action"
    expected = {"cup_id", "bowl_id" if report["story"] == "04" else "table_id"}
    assert report["bindings"].keys() == expected
    evidence = report["protection"]
    current = report["observation_id"]
    assert evidence["instance_id"] == "white-instance"
    assert evidence["observations"][current] != report["bindings"]["cup_id"]
    assert review(rows)["decision"] == "complete"  # existing journal
    rows[-1]["action"]["args"].pop("protected_id")
    assert review(rows)["decision"] == "complete"
    rows[-1]["action"]["args"]["protected_id"] = report["bindings"]["cup_id"]
    outcome = review(rows)
    assert outcome["decision"] == "pause" and outcome["failure"] is True
    assert outcome["confirmed"] == report["confirmed"]


def test_native_sources_must_match_the_reviewed_reference(story):
    rows, _, report = story
    links = report["protection"]["observations"]
    departure, current = rows[0]["observation_id"], report["observation_id"]
    old_id, current_id = links[departure], links[current]
    assert validate_story_protection(report, _declared((old_id, departure, "cup"))) is None
    assert validate_story_protection(report, _declared((current_id, current, "cup"))) is None
    assert validate_story_protection(report, _declared((old_id, current, "cup"))) == (
        "host_protected_cup_identity_conflict")
    assert validate_story_protection(report, _declared((old_id, departure, "white cylinder"))) == (
        "host_protected_cup_identity_conflict")
    assert validate_story_protection(report, _declared((old_id, departure, "cup"), ("desk", departure, "table"))) == (
        "host_protected_cup_identity_conflict")
    state = _declared((old_id, departure, "cup"))
    state["observations"] = [dict(observation_id=current, subject="world",
                                  data=dict(objects={old_id: dict(noun="table")}))]
    assert validate_story_protection(report, state) == "host_protected_cup_identity_conflict"


def test_missing_declarations_and_action_target_collision(story):
    _, _, report = story
    assert validate_story_protection(report, dict(goals=[])) is None  # legacy host
    assert validate_story_protection(report, dict(goals=[], protections={})) == "host_protected_cup_declaration_required"
    current = report["observation_id"]
    action_id = report["bindings"]["cup_id"]
    state = _declared((action_id, current, "cup"))
    assert validate_story_protection(report, state) == "protected_cup_conflicts_with_action_target"
    physical_target = dict(report, target=report["protection"]["instance_id"])
    assert validate_story_protection(physical_target, state) == "protected_cup_conflicts_with_action_target"
    state["protections"] = {}
    assert validate_story_protection(report, state) == "host_protected_cup_declaration_conflict"
