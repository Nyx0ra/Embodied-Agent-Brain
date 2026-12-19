from types import SimpleNamespace

import pytest

from scene_memory.topagent_preflight import before_action, inspect_step, role_queries


def session():
    binding = dict(call_id="c1", skill="bind_object", status="ok", scene_version=1,
                   args=dict(target_label="box", attributes=dict(has_items=False)))
    step = dict(id="s", args=dict(box_id="b"), role="action", state="planned", call_id=None)
    obs = dict(observation_id="o1", scene_version=1, subject="world",
               data=dict(objects={"b": dict(id="b", noun="box")}))
    state = dict(steps=[step], observations=[obs], calls={"c1": binding})
    data = dict(selected_object_id="b", status="ready", needs_followup=False, observation_id="o1")
    view = dict(scene_version=1, status="ready", eligible=["s"], issuer_exclusions=[],
                pending=None, awaiting_verification=[])
    return SimpleNamespace(state=state, view=lambda: view,
                           audit=[dict(event="tool_result", call_id="c1", result=dict(data=data))])


def test_reread_same_version_requires_new_binding_before_dispatch():
    run = session()
    assert before_action(run, "s")["decision"] == "bindings_current"
    run.state["observations"].append(dict(run.state["observations"][0], observation_id="o2"))
    result = before_action(run, "s")
    assert result["decision"] == "rebind" and result["execution_authorized"] is False
    assert result["refresh"] == {"box_id": {"target_label": "box", "attributes": {"has_items": False}}}
    assert run.state["steps"][0]["state"] == "planned"
    run.view()["scene_version"] = 2
    assert before_action(run, "s")["decision"] == "observe"


@pytest.mark.parametrize("state,not_sent,expected", [
    ("failed", True, "replan_unsent"), ("failed", False, "resolve_pending"),
    ("verified", False, "already_verified"), ("uncertain", False, "resolve_pending"),
    ("unknown", True, "resolve_pending"), ("executed", True, "resolve_pending")])
def test_no_replay_of_unresolved_or_verified_action(state, not_sent, expected):
    run = session()
    run.state["steps"][0].update(state=state, not_sent=not_sent, call_id="action")
    result = before_action(run, "s")
    assert result["decision"] == expected and result["execution_authorized"] is False


def test_no_binding_from_preview_and_no_rebind_during_pending_verification():
    run = session()
    run.state["calls"]["c1"]["skill"] = "inspect_binding"
    assert before_action(run, "s")["decision"] == "inspect_roles"
    run.view()["awaiting_verification"] = ["prior"]
    assert before_action(run, "s")["decision"] == "resolve_pending"


def preview(skill, target, **params):
    return dict(execution_authorized=False, skill=skill, target=target, parameters=params,
                run_id="run", call_id="c")


def test_table_scope_and_no_mixing():
    row = preview("move_slot", "brown.blue", src=0, dst=1)
    queries = []

    def inspect(name, args):
        assert name == "inspect_binding"
        queries.append(args)
        return dict(query=args, execution_authorized=False, selected_object_id=None,
                    status="ready", candidate_ids=["desk"], needs_followup=False,
                    source_id="source", observation_id=str(len(queries)), scene_version=1,
                    evidence_ref="ref")
    with pytest.raises(ValueError, match="Mixed"):
        inspect_step(inspect, row)
    assert queries[-1]["attributes"] == {"on": "desk", "color": "blue"}


def test_no_loaded_box_substitution_or_dropped_protection():
    roles = role_queries(preview("move_box", "empty_box", destination="mat"))
    assert roles["box"]["attributes"] == {"has_items": False}
    assert roles["mat"]["attributes"] == {"free": True}
    with pytest.raises(ValueError):
        role_queries(preview("move_box", "empty_box", destination="floor"))
    roles = role_queries(preview("tilt_empty", "blue", protected="white"))
    assert roles["protected"]["attributes"]["color"] == "white"
