"""Exercise the read-only probe with the optional V6 checkout."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_exchange import PROTOCOL, V6Exchange
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scene_memory.v6_preflight import check_plan, preflight
from scripts.fixture_619_joint import reply_for
from scripts.exchange_619_v6 import step


UTTERANCE = "把碗放回架子，将大箱搬到地垫，把蓝杯放在棕色桌中央，白杯不动。"


def start():
    plan = dict(task_id="task", execution_authorized=False,
                contract=dict(profile="d3-619-rehearsal-v1", protected=["white_cup"]),
                nodes=[dict(key=k, skills=list(v), depends_on=d) for (k, v), d in
                       zip(GOALS["05"].items(), [None, ["shelf"], ["box"]])])
    return V6Exchange(EvidenceTaskRun(plan, "task"))


@pytest.mark.parametrize("problem", ["protection", "missing", "cycle", "skills", "live", "instruction"])
def test_bad_plan(problem):
    plan = deepcopy(start().run.plan)
    instruction = UTTERANCE
    if problem == "protection":
        del plan["contract"]["protected"]
    elif problem == "missing":
        plan["nodes"][-1]["depends_on"] = []
    elif problem == "cycle":
        plan["nodes"][0]["depends_on"] = ["box"]
    elif problem == "skills":
        plan["nodes"][1]["skills"] = ["stage_blue"]
    elif problem == "live":
        plan["execution_authorized"] = 0
    else:
        instruction = "把碗放回架子"
    with pytest.raises(ValueError):
        check_plan("05", instruction, plan)


def test_inventory_is_local_and_not_an_authorization():
    port = start()
    before = port.checkpoint()
    result = preflight(port, UTTERANCE)
    assert result["memory_roundtrip"] and result["request"]["kind"] == "observe"
    assert result["observation"]["prerequisites"] == ["bind_initial_reference"]
    assert "geometry" in result["current"]["missing"]
    assert "navigation" in result["actions"][1]["missing"]
    assert "control.stage_blue" in result["actions"][2]["missing"]
    assert "control.stage_blue" not in result["current"]["missing"]

    def forbidden():
        pytest.fail("preflight called a service")

    services = {k: forbidden for action in result["actions"] for k in action["required"]}
    services["memory.save"] = True
    assert preflight(port, UTTERANCE, services=services)["current"]["missing"] == ["memory.save"]
    services["memory.save"] = forbidden
    result = preflight(port, UTTERANCE, services=services)
    assert not result["current"]["missing"] and all(not a["missing"] for a in result["actions"])
    assert result["execution_authorized"] is result["physical_result_verified"] is False
    assert result["observation"]["prerequisites"]
    assert before == port.checkpoint()


def test_checked_step_validates_before_issuing_and_keeps_report_private(tmp_path):
    port = start()
    before = port.checkpoint()
    output = tmp_path / "step"
    with pytest.raises(ValueError):
        step(port, output, instruction="把碗放回架子")
    assert not output.exists() and before == port.checkpoint()
    step(port, output, instruction=UTTERANCE)
    private = json.loads((output / "preflight.json").read_bytes())
    packet = json.loads((output / "request.json").read_bytes())
    assert private["request"] == packet["request"]
    assert set(packet) == {"request", "reply_schema", "run_id", "protocol"}
    assert private["decision"] == "need_reference"


def test_existing_call_not_reissued_and_previous_gaps_reported():
    port = start()
    req = port.next()["request"]
    before = port.checkpoint()
    check = preflight(port, UTTERANCE)
    assert check["request"]["kind"] == "query_call" and check["request"]["call_id"] == req["call_id"]
    assert "query_call" in check["current"]["missing"]
    assert port.checkpoint() == before
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(req, {}, 1)))
    result = preflight(port, UTTERANCE)
    assert result["observation"]["previous_unknown"] == req["fields"]
    assert result["request"] == port.next()["request"]


def test_preview_and_unknown_receipt_never_trigger_an_action():
    port = start()
    req = port.next()["request"]
    facts = dict(bowl_bound=True, shelf_free=True, original_id="white-1", white_bound=True)
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(req, facts, 1)))
    result = preflight(port, UTTERANCE)
    assert result["request"]["kind"] == "skill_preview"
    assert result["decision"] == "need_reference"
    assert "control.shelve_bowl" in result["current"]["missing"]
    req = port.next()["request"]
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(req, dict(status="unknown"), 2)))
    check = preflight(port, UTTERANCE)
    assert check["request"]["kind"] == "query_call"
    assert check["request"]["call_id"] == req["call_id"]
