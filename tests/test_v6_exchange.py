"""Offline, run-scoped interface tests. No model or executor."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_exchange import PROTOCOL, V6Exchange, loads, _check, _FACTS
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scripts.exchange_619_v6 import examples, step
from scripts.fixture_619_joint import placement_policy, reply_for


def new(task="05", **config):
    plan = dict(task_id="same-task", execution_authorized=False,
                contract=dict(profile="d3-619-rehearsal-v1", people=3),
                nodes=[dict(key=k, skills=list(skills), depends_on=None) for k, skills in GOALS[task].items()])
    return V6Exchange(EvidenceTaskRun(plan, "same-task", **config))


def reply(port, request, data, seq=1):
    return dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(request, data, seq))


def reopen(port):
    record = port.checkpoint()
    return V6Exchange.resume(port.run.plan, loads(json.dumps(record)), run_id=port.run_id,
                             latest_sha256=record["sha256"])


def first(port):
    return reply(port, port.next()["request"], dict(bowl_bound=True, shelf_free=True,
                                                     original_id="white-1", white_bound=True))


@pytest.mark.parametrize("task", GOALS)
def test_foreign_run_with_same_plan_and_request_cannot_consume_pending(task):
    a, b = new(task), new(task)
    q = a.next()["request"]
    assert b.next()["request"] == q
    checkpoint = b.checkpoint()
    with pytest.raises(ValueError, match="run_id"):
        b.accept(reply(a, q, {}))
    assert b.checkpoint() == checkpoint
    b.accept(reply(b, q, {}))
    assert reopen(b).next()["request"]["attempt"] == 2


@pytest.mark.parametrize("change", [
    dict(frame_id=" x"), dict(scene_version=False), dict(scene_version=1), dict(after_call="foreign"),
    dict(session="other"), dict(frame_seq=True), dict(usable=1), dict(expected={}),
    dict(facts={"local_evidence_verified": True}), dict(facts={"bowl_bound": 1}),
    dict(facts={"box_empty": True}), dict(task_id="other"), dict(call_id="other"),
])
def test_invalid_receipt_is_atomic(change):
    port = new()
    msg = first(port)
    original = port.checkpoint()
    with pytest.raises(ValueError):
        port.accept(dict(msg, reply=dict(msg["reply"], **change)))
    assert port.checkpoint() == original
    port.accept(msg)
    assert port.next()["request"]["skill"] == "shelve_bowl"


def test_inflight_restart_and_late_receipt():
    port = new()
    port.accept(first(port))
    packet = port.next()
    assert "expected" not in packet["request"] and "final" not in packet["request"]
    done = reply(port, packet["request"], dict(status="completed", stopped=True))
    port = reopen(port)
    assert port.next()["request"]["kind"] == "query_call"
    port.accept(done)
    query = reopen(port).next()
    assert query["request"]["call_id"] == done["reply"]["call_id"]
    assert query["reply_schema"] == packet["reply_schema"]
    done["reply"]["returned"] = True
    port.accept(done)
    verify = port.next()
    assert verify["request"]["kind"] == "verify_effect"
    with pytest.raises(ValueError):
        port.accept(done)
    port.accept(reply(port, verify["request"], dict(right_shelf=True, stable=True, withdrawn=True), 2))
    assert reopen(port).run.state["actions_verified"] == ["same-task.002"]


def test_old_checkpoint_and_modified_checkpoint_rejected():
    port = new()
    old = port.checkpoint()
    port.next()
    latest = port.checkpoint()
    changed = deepcopy(latest)
    changed["snapshot"]["state"]["call_seq"] += 1
    for snapshot in (old, changed):
        with pytest.raises(ValueError):
            V6Exchange.resume(port.run.plan, snapshot, run_id=port.run_id, latest_sha256=latest["sha256"])


def test_registered_units_missing_binding_and_wrong_task():
    cfg = placement_policy()
    new(placement_policy=cfg)
    with pytest.raises(ValueError):
        new("04", placement_policy=cfg)
    with pytest.raises(ValueError):
        new(placement_policy=dict(cfg, unit="mm"))
    del cfg["white_start"]["frame_ref"]
    with pytest.raises(ValueError):
        new(placement_policy=cfg)


@pytest.mark.parametrize("key, invalid", [
    ("cups", [{"xy_m": [1, 2, 3]}]), ("cups", [{"xy_error_m": -0.1}]),
    ("cups", [{"yaw_rad": float("nan")}]), ("home_ids", {"green": "x"}),
    ("equipment_unchanged", {"device": 1}), ("reference_slots", ["blue", "white"]),
    ("seated", True), ("unit", "cm"), ("angle_unit", "degrees"), ("protected_cup_id", " "),
])
def test_nested_contract(key, invalid):
    with pytest.raises(ValueError):
        _check(_FACTS[key], invalid)
    _check(_FACTS[key], None)


@pytest.mark.parametrize("data", ['{"a":1,"a":2}', '{"a":{"k":3,"k":4}}', '[NaN]', '[1e500]'])
def test_reject_ambiguous_json(data):
    with pytest.raises(ValueError):
        loads(data)


def test_step_does_not_overwrite_previous_output(tmp_path):
    step(new(), tmp_path / "step")
    path = tmp_path / "step" / "checkpoint.json"
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        step(new(), tmp_path / "step")
    assert path.read_bytes() == saved


def test_serialized_examples_and_untrusted_reply(tmp_path):
    archive = Path(__file__).resolve().parents[1] / (
        "data/rehearsal.zip")
    if not archive.exists():
        pytest.skip("optional archive unavailable")
    root = tmp_path / "demo"
    examples(archive, root)
    assert len(list(root.glob("*/*.reply.json"))) == 76
    for folder in root.iterdir():
        if folder.is_file():
            continue
        requests = [loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.request.json"))]
        assert all("local_evidence_verified" not in json.dumps(request) for request in requests)
        assert requests[-1]["request"]["kind"] == ("query_call" if "lost" in folder.name else "simulation_complete")
        if folder.name == "02_in_use":
            wait = next(r for r in requests if r["request"]["kind"] == "paused")
            assert wait["reply_schema"]["properties"]["reply"]["properties"]["kind"]["const"] == "recheck_old_table"
        if folder.name == "01_nominal":
            pause = next(r for r in requests if r["request"]["kind"] == "paused")
            schema = pause["reply_schema"]
            msg = loads((folder / "11.reply.json").read_text(encoding="utf-8"))
            _check(schema, msg)
            msg["reply"]["frame_id"] = "another-pause"
            with pytest.raises(ValueError):
                _check(schema, msg)
