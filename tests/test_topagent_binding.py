from types import SimpleNamespace

import pytest

from scene_memory.topagent_binding import query_inventory


FIELDS = {"color": {"type": "string"}, "has_items": {"type": "boolean"}}
BLUE = {"target_label": "cup", "attributes": {"color": "blue"}}


def observation(objects, version=1, **changes):
    data = dict(run_id="run", task_id="task", synthetic=False, source_kind="rgb_window",
                source_id="local", evidence_ref="clip", observation_call_id="call",
                after_call_id=None, scene_version=version, objects=objects)
    data.update(changes)
    return dict(subject="world", data=data, scene_version=version, after_call="call",
                target_call_id=None, observation_id=f"obs{version}")


def context(*obs, **options):
    return SimpleNamespace(observations=obs, run_id="run", task_id="task",
                           scene_version=obs[-1]["scene_version"],
                           exclusions=options.get("excluded", ()), clarification=options.get("choice"))


def test_latest_inventory_only_and_no_binding_for_a_known_mismatch():
    first = observation({"a": dict(noun="cup", color="blue")})
    last = observation({"a": dict(noun="cup", color="white")}, 2)
    result = query_inventory(BLUE, context(first, last), FIELDS)
    assert result["status"] == "attribute_mismatch" and result["followup"] == "search_again"
    assert result["selected_object_id"] is None and not result["execution_authorized"]
    result = query_inventory(BLUE, context(first, observation({}, 2)), FIELDS)
    assert result["status"] == "target_missing" and not result["candidate_ids"]


def test_unknown_contents_gets_a_targeted_observation_even_if_detector_has_no_children():
    obs = observation({"a": dict(noun="box", contents=[]), "b": dict(noun="box", has_items=True)})
    args = dict(target_label="box", attributes=dict(has_items=False))
    result = query_inventory(args, context(obs), FIELDS)
    assert result["status"] == "missing_facts" and result["selected_object_id"] is None
    assert result["followup"] == "inspect_attributes"
    assert result["targets"] == [dict(object_id="a", fields=("has_items",))]


@pytest.mark.parametrize("change", [
    dict(synthetic=True), dict(source_kind="manual_reference"), dict(task_id="other"),
    dict(observation_call_id="other"), dict(after_call_id="action"),
    dict(evidence_ref=" "), dict(scene_version=True), dict(scene_version=0),
    dict(objects={"a": dict(id="b", noun="cup", color="blue")}),
    dict(objects={"a": dict(noun="box", contents=["cup"], has_items=False)}),
    dict(objects={"a": dict(noun="box", has_items=False), "b": dict(noun="cup", inside="a")}),
    dict(objects={"a": dict(noun="mat", free=True), "b": dict(noun="box", on="a")}),
])
def test_invalid_evidence_never_binds(change):
    obs = observation({"a": dict(noun="cup", color="blue")})
    obs["data"].update(change)
    with pytest.raises(ValueError):
        query_inventory(BLUE, context(obs), FIELDS)


def test_clarification_must_be_current_and_does_not_override_constraints_or_protection():
    obs = observation({i: dict(noun="cup", color="blue") for i in ("a", "b")})
    assert query_inventory(BLUE, context(obs), FIELDS)["followup"] == "clarify_choice"
    choice = dict(run_id="run", task_id="task", observation_id="obs1", scene_version=1,
                  query=BLUE, target_id="b", candidate_ids=["a", "b"])
    assert query_inventory(BLUE, context(obs, choice=choice), FIELDS)["selected_object_id"] == "b"
    blocked = context(obs, choice=choice, excluded=("b",))
    assert query_inventory(BLUE, blocked, FIELDS)["selected_object_id"] is None
    with pytest.raises(ValueError, match="Stale"):
        query_inventory(BLUE, context(obs, choice=dict(choice, observation_id="old")), FIELDS)
    obs["data"]["objects"]["b"]["color"] = "white"
    assert query_inventory(BLUE, context(obs, choice=choice), FIELDS)["selected_object_id"] is None
