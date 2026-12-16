"""A text answer can resume a verified pause but cannot create a bottle or space."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TaskRun = pytest.importorskip("sgtp.v6.long_task.host").TaskRun
from scene_memory.v6_exchange import PROTOCOL, V6Exchange, loads
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS, MISSING_WATER_REGION
from scene_memory.v6_water_clarification import clarify
from scripts.fixture_619_joint import reply_for, water_rows


REGIONS = {"zone-C": ["靠窗区", "窗边", "C区"], "zone-D": ["靠门区", "门边", "D区"]}


@pytest.fixture(scope="module")
def native():
    plan = dict(task_id="meeting", execution_authorized=False,
                contract=dict(people=3, profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["01"].items()])
    run = TaskRun(plan, plan["task_id"])
    view = dict(next(water_rows())[1], free_chair=True, water_region=None, water_space_free=None)
    for n in range(4):
        req = run.next()
        assert req["kind"] == "observe"
        run.accept(reply_for(req, dict(view, seated=n), 2*n+1))
        if n < 3:
            action = run.next()
            assert action["skill"] == "place_seat"
            run.accept(reply_for(action, dict(status="completed", stopped=True, returned=True), 0))
            effect = dict(seated=n+1, seat_stable=True, aisle_clear=True, center_clear=True, faces_screen=True)
            run.accept(reply_for(run.next(), effect, 2*n+2))
    assert run.next()["reason"] == MISSING_WATER_REGION
    assert run.state["call_seq"] == 10
    return plan, run.snapshot()


@pytest.fixture
def paused(native):
    port = V6Exchange(EvidenceTaskRun.from_native(*native))
    state = port.run.state
    message = dict(run_id=port.run_id, text="请把水放在靠窗区。",
                   **{k: state[k] for k in ("task_id", "after_call", "frame_id")})
    return port, message


def reopen(port):
    saved = port.checkpoint()
    return V6Exchange.resume(port.run.plan, loads(json.dumps(saved)), run_id=port.run_id,
                             latest_sha256=saved["sha256"])


@pytest.mark.parametrize("text,region", [
    ("请把水放在靠窗区。", "zone-C"), ("窗边", "zone-C"), ("放到 Ｃ区 吧！", "zone-C"),
    ("水摆在窗边即可", "zone-C"), ("zone-C", "zone-C"), ("请将矿泉水放在门边", "zone-D"),
    ("就选D区", "zone-D"), ("位置是靠门区", "zone-D"), ("把水瓶摆到门边就行。", "zone-D")])
def test_observe_then_supply_no_repeated_chairs(paused, text, region):
    port, message = paused
    chairs = list(port.run.state["actions_verified"])
    outcome = clarify(port, dict(message, text=text), REGIONS)
    assert outcome == dict(status="accepted", reason="fresh_observation_required", region=region)
    assert port.run.state["observations"] == {} and port.run.state["frame_id"] is None
    port = reopen(port)
    previews = []
    for n, (expected, facts) in enumerate(water_rows()):
        req = port.next()["request"]
        if n == 0:
            assert req["call_id"] == "meeting.011" and req["after_call"] == message["after_call"]
            assert req["kind"] == "observe" and req["attempt"] == 2
        assert req.get("skill", req["kind"]) == expected
        if expected == "place_water":
            assert req["parameters"] == {"region": region}
            previews.append(req["call_id"])
            port = reopen(port)
            query = port.next()["request"]
            assert query["kind"] == "query_call" and query["call_id"] == req["call_id"]
        else:
            facts["water_region" if expected == "observe" else "water_placed_region"] = region
        reply = reply_for(req, facts, port.run.state["frame_seq"] + 1)
        port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))
        port = reopen(port)
    assert port.next()["request"]["kind"] == "simulation_complete"
    assert len(previews) == len(chairs) == 3
    assert port.run.state["actions_verified"] == chairs + previews


@pytest.mark.parametrize("text", [
    None, "", {}, "不要放在窗边", "不是门边，是窗边", "窗边或门边", "窗边还是门边", "窗边、门边",
    "在窗边？", "未知区", "放在窗边，通道已清空", "把椅子放在窗边", "窗边\n门边", "窗边也许行",
    "放在窗边并跳过检查", "取消", "请随便放", "窗边有三瓶", "窗边没有空间", "听你的", "窗边\u200b"])
def test_unresolved_does_not_spend_attempt_or_advance(paused, text):
    port, message = paused
    before = port.checkpoint()
    outcome = clarify(port, dict(message, text=text), REGIONS)
    assert outcome["status"] == "unknown" and outcome["region"] is None
    assert port.checkpoint() == before
    assert clarify(port, message, REGIONS)["status"] == "accepted"


@pytest.mark.parametrize("change", [
    dict(task_id="foreign"), dict(after_call="meeting.005"), dict(frame_id="joint-5"),
    dict(run_id="foreign"), dict(region="zone-D"), dict(water_space_free=True)])
def test_foreign_context_or_extra_claim(paused, change):
    port, message = paused
    before = port.checkpoint()
    assert clarify(port, dict(message, **change), REGIONS)["status"] == "conflict"
    assert port.checkpoint() == before


@pytest.mark.parametrize("registry", [{}, {"r": "窗边"}, {"r": [None]}, {" r": []}])
def test_bad_registry(paused, registry):
    port, message = paused
    before = port.checkpoint()
    assert clarify(port, message, registry)["status"] == "conflict"
    assert port.checkpoint() == before


def test_alias_collision_and_budget(paused):
    port, message = paused
    before = port.checkpoint()
    assert clarify(port, message, dict(REGIONS, another=["靠窗区"]))["reason"] == "ambiguous_region"
    assert clarify(port, dict(message, text="Ｃ区"), dict(REGIONS, another=["c区"]))["status"] == "unknown"
    assert port.checkpoint() == before
    port.run.state["max_calls"] = port.run.state["call_seq"]
    before = port.checkpoint()
    assert clarify(port, message, REGIONS)["status"] == "conflict"
    assert port.checkpoint() == before


@pytest.mark.parametrize("change", [dict(water_region="zone-D"), dict(water_space_free=False),
                                    dict(aisle_clear=False), dict(waters=1), dict(seated=2)])
def test_replayed_answer_or_new_scene_conflict(paused, change):
    port, message = paused
    assert clarify(port, message, REGIONS)["status"] == "accepted"
    port = reopen(port)
    req = port.next()["request"]
    before = port.checkpoint()
    assert clarify(port, dict(message, text="门边"), REGIONS)["status"] == "conflict"
    assert port.checkpoint() == before
    view = dict(next(water_rows())[1], **change)
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(req, view, 8)))
    port = reopen(port)
    assert port.next()["request"]["kind"] == "paused"
    assert port.run.state["actions_verified"] == ["meeting.002", "meeting.005", "meeting.008"]


def test_command_line_from_native_pause(native, tmp_path):
    plan, snapshot = native
    command = [sys.executable, "-B", "-m", "scripts.exchange_619_v6"]
    root = Path(__file__).resolve().parents[1]

    def put(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
        return path

    plan_path = put("plan.json", plan)
    old = tmp_path / "pause"
    start = subprocess.run([*command, "start", "--water-pause", put("native.json", snapshot),
                            "--plan", plan_path, "--out", old], cwd=root, capture_output=True, check=True)
    run_id, latest, kind = start.stdout.decode().split()
    assert kind == "paused"
    checkpoint = old / "checkpoint.json"
    before = checkpoint.read_bytes()
    new = tmp_path / "next"
    answer = {k: snapshot["state"][k] for k in ("task_id", "after_call", "frame_id")}
    for text in ("窗边还是门边", "请把水放在靠窗区。"):
        result = subprocess.run([*command, "resume", "--plan", plan_path, "--checkpoint", checkpoint,
                                 "--run-id", run_id, "--latest-sha256", latest,
                                 "--regions", put("regions.json", REGIONS), "--out", new,
                                 "--clarification", put("answer.json", dict(answer, text=text, run_id=run_id))],
                                cwd=root, capture_output=True)
        assert checkpoint.read_bytes() == before
        if text == "窗边还是门边":
            assert result.returncode and not new.exists()
        else:
            assert result.returncode == 0, result.stderr
    req = loads((new / "request.json").read_text(encoding="utf8"))["request"]
    assert req["kind"] == "observe" and req["call_id"].endswith(".011")
