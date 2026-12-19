"""Retain native identity across a reviewed slot preview and effect checks."""
from hashlib import sha256
import json

import pytest

from scene_memory.topagent_cup_step import cup_verdict, review_cup_move
from scene_memory.topagent_native_slot import native_slot_placement, project_slot_args
from scene_memory.v6_log import digest
from test_topagent_cup_step import cup_case, cup_preflight


def _preflight(color="white", offset=-.12):
    session, sid, goal, evidence = cup_preflight(color)
    evidence["offset_m"] = offset
    step = session.state["steps"][0]
    args = project_slot_args(step["args"], offset)
    step.update(skill="dexhand_grasp", args=args)
    session.run_id, session.task_id = "run", "task"
    return session, sid, goal, evidence


@pytest.mark.parametrize("color,offset,place", [("white", -.12, "right"), ("blue", .09, "left")])
def test_projects_reviewed_slot_into_native_preview(color, offset, place):
    external = pytest.importorskip("agent_v1.external")
    from agent_v1.tools import CallContext

    session, sid, goal, evidence = _preflight(color, offset)
    proposal = review_cup_move(session, sid, goal, evidence)
    assert proposal["decision"] == "review_plan"
    assert (proposal["intent"], proposal["src"], proposal["dst"]) == ("move_slot", 0, 1)
    assert proposal["instance_id"] == f"{color}-physical"
    args = session.state["steps"][0]["args"]
    assert args == {"object_id": f"{color}-2", "place": place}
    session.state["calls"]["move"] = dict(skill="dexhand_grasp", role="action", native_return=True,
                                         status="running", step_id=sid, scene_version=2, args=args,
                                         approved_by="reviewer")
    session.audit.append(dict(event="skill_io", stage="review_used", skill="dexhand_grasp", call_id="move",
                              action_step=sid, proposal=proposal))
    sent, events = [], []
    registry = external.build_registry(provider=None, observe=lambda *_: None, verify_effect=lambda *_: None,
                                       still_current=lambda *_: True, active_controllers=lambda: [],
                                       submit=sent.append, placement_for=native_slot_placement(lambda: session))
    native = registry.get("dexhand_grasp")
    assert native.requires_approval and native.meta["native_return"]
    assert registry.get("move_slot") is None
    ctx = CallContext("run", "task", "move", sid, native.name, 2, tuple(session.state["observations"]),
                      emit=lambda stage, **data: events.append(dict(stage=stage, **data)))
    result = native.handler(args, ctx)
    assert result["status"] == "rejected" and result["data"]["sent"] is False
    assert sent == []
    preview, = [event for event in events if event["stage"] == "grasp_preview"]
    assert preview["argv"][2] == f"{color} cup"
    assert preview["argv"][5:] == ["--place", place, "--distance-cm", str(float(round(abs(offset)*100)))]
    assert "--execute" not in preview["argv"]

    for mutation in ({"approved_by": None}, {"native_return": False}, {"scene_version": 3}):
        call = session.state["calls"]["move"]
        session.state["calls"]["move"] = dict(call, **mutation)
        events.clear()
        result = native.handler(args, ctx)
        assert result["data"]["error"] == "approved_native_slot_call_required"
        assert [row["stage"] for row in events] == ["precondition_refused"]
        session.state["calls"]["move"] = call

    session.audit[-1]["proposal"]["observation_id"] = "foreign-frame"
    assert native.handler(args, ctx)["data"]["error"] == "matching_slot_review_required"
    assert sent == []


@pytest.mark.parametrize("offset", [0, .01, -.17, True, float("nan"), float("inf")])
def test_native_projection_requires_valid_measured_distance(offset):
    with pytest.raises(ValueError, match="measured_offset_required"):
        project_slot_args({"cup_id": "cup-1"}, offset)


def test_native_preflight_refuses_wrong_direction_hold_and_rewritten_goal():
    session, sid, goal, evidence = _preflight()
    for place in ("left", "hold"):
        session.state["steps"][0]["args"]["place"] = place
        assert review_cup_move(session, sid, goal, evidence)["decision"] == "native_slot_arguments_disagree"
    session.state["steps"][0]["args"]["place"] = "right"
    assert review_cup_move(session, sid, dict(goal, skill="dexhand_grasp"), evidence)["decision"] != "review_plan"


@pytest.fixture
def native_effect():
    pytest.importorskip("agent_v1.dexhand")
    session, sid, goal, evidence = _preflight()
    proposal = review_cup_move(session, sid, goal, evidence)
    case = cup_case()
    case["proposal"] = proposal
    action = case["ctx"].target
    args = session.state["steps"][0]["args"]
    action.update(skill="dexhand_grasp", args=args, native_return=True,
                  handoff=dict(preview=dict(**args, run_id="run", task_id="task", call_id="move",
                                            scene_version=2, color="white", noun="cup", target_text="white cup",
                                            distance_cm=12., preview_only=False)))
    case["receipt"]["result"]["data"].update(
        request=dict(prompt="white cup", attempts=1, execute=True, place="right", distance_cm=12.),
        result=json.loads(case["raw"]), proposal_sha256=digest(proposal))
    case["review"]["proposal_sha256"] = digest(proposal)
    return case


def test_native_slot_needs_independent_evidence_after_valid_return(native_effect):
    assert cup_verdict(**native_effect)["conclusion"] == "success"
    result = cup_verdict(**dict(native_effect, review=None))
    assert result["conclusion"] == "uncertain"
    assert result["reason"] == "release_commanded_needs_independent_review"


@pytest.mark.parametrize("field,value", [("prompt", "blue cup"), ("place", "left"), ("distance_cm", 13.),
                                         ("attempts", 2), ("execute", False)])
def test_native_slot_rechecks_original_request(native_effect, field, value):
    native_effect["receipt"]["result"]["data"]["request"][field] = value
    result = cup_verdict(**native_effect)
    assert result["reason"] == "matching_native_slot_return_required"


def test_native_slot_rechecks_handoff_scope_and_original_terminal_result(native_effect):
    action = native_effect["ctx"].target
    handoff = action["handoff"]["preview"]
    handoff["call_id"] = "different-call"
    assert cup_verdict(**native_effect)["reason"] == "matching_native_slot_return_required"
    handoff["call_id"] = action["call_id"]
    native_effect["receipt"]["result"]["data"]["result"]["attempts"][0]["check"]["accepted"] = False
    assert cup_verdict(**native_effect)["reason"] == "matching_native_slot_return_required"


def test_native_slot_rechecks_final_plan_even_when_hash_was_delivered(native_effect):
    plan = json.loads(native_effect["raw_plan"])
    plan["object"]["B"][1][1] = -1
    plan["shift"][1] = .12
    raw_plan = native_effect["raw_plan"] = json.dumps(plan).encode()
    checksum = sha256(raw_plan).hexdigest()
    native_effect["receipt"]["result"]["data"]["plan_sha256"] = checksum
    native_effect["review"]["plan_sha256"] = checksum
    assert cup_verdict(**native_effect)["reason"] == "final_plan_axis_disagrees"
