"""Offline native checkpoint reproduction, active observation and independent receipts."""
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_desk_return import bind_return
from scene_memory.v6_exchange import V6Exchange, PROTOCOL, loads
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS, digest
from scene_memory.v6_observation import observation_needs
from scripts.exchange_619_v6 import step
from scripts.fixture_619_joint import placement_policy, reply_for
from scripts.review_619_v6_restore import inputs, review, _guarded, _pairs, checkout

ROOT = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def bundle():
    package = ROOT / "restore.zip"
    archive = ROOT / "rehearsal.zip"
    if not package.exists() or not archive.exists():
        pytest.skip("optional original and restore packages unavailable")
    checkout()
    return inputs(package.read_bytes(), archive.read_bytes())


def test_native_and_ten_variants(bundle):
    result = review(*bundle)
    rows = result["cases"]
    assert len(rows) == 10 and sum(r["next"]["kind"] == "observe" for r in rows) == 6
    assert sum(r["next"]["kind"] == "paused" for r in rows) == 3
    assert len(result["expanded"]["fields"]) == 18
    needs = rows[0]["needs"]
    assert needs["prerequisites"] == ["recover_pre_action_reference"]
    assert len(needs["previous_unknown"]) == 13
    assert needs["sources"]["navigation"] == ["returned_to_desk", "settled_at_desk"]
    assert rows[3]["needs"] is None
    assert rows[6]["needs"]["previous_unknown"] == ["settled_at_desk"]


def test_foreign_or_already_observed_snapshot_not_a_guarded_start(bundle):
    plan, box, post, record = bundle
    with pytest.raises(ValueError):
        EvidenceTaskRun.from_native(plan, post)
    changed = deepcopy(post)
    changed["state"]["max_calls"] += 1
    changed["sha256"] = digest(changed["state"])
    with pytest.raises(ValueError):
        review(plan, box, changed, record)
    with pytest.raises(ValueError):
        inputs(b"other", b"archive")


@pytest.mark.parametrize("field,value,reason", [
    ("returned_to_desk", False, "desk_return_conflict"),
    ("receiver_accepted", False, "desk_return_conflict"),
    ("settled_at_desk", False, "desk_return_conflict"),
    ("box_call_id", "other", "wrong_box_call"),
    ("cable_in_zone", True, "desk_zone_obstructed"),
])
@pytest.mark.parametrize("partial", [True, False])
def test_conflict_overrides_missing_configuration_and_missing_native_fields(bundle, field, value, reason, partial):
    plan, box, post, _ = bundle
    original, reply = list(_pairs(post["state"]["log"]))[-1]
    if partial:
        reply["facts"] = {}
    row, _ = _guarded(plan, box, original, reply, None, {field: value})
    assert row["next"]["kind"] == "paused" and row["check"]["reason"] == reason
    assert row["needs"] is None


@pytest.mark.parametrize("task", GOALS)
def test_guidance_read_only_all_tasks(task, tmp_path):
    plan = dict(task_id="review", execution_authorized=False,
                contract=dict(profile="d3-619-rehearsal-v1", people=3),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS[task].items()])
    port = V6Exchange(EvidenceTaskRun(plan, "review"))
    step(port, tmp_path / "first")
    before = port.checkpoint()
    note = observation_needs(port)
    assert note == loads((tmp_path / "first/observation_needs.json").read_text(encoding="utf8"))
    assert set(note["request"]["fields"]) == {k for keys in note["sources"].values() for k in keys}
    assert note["task"] == task and not note["previous_unknown"]
    assert "expected" not in note["request"] and port.checkpoint() == before
    assert port.next()["request"]["kind"] == "query_call"
    assert observation_needs(port) == note


def test_no_preview_reply_reuse_or_budget_reset(bundle):
    plan, box, post, record = bundle
    port = V6Exchange(EvidenceTaskRun.from_native(plan, box, placement_policy=placement_policy()))
    pairs = list(_pairs(record["state"]["log"]))
    assert port.next()["request"]["kind"] == "observe"
    def send(reply):
        port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))
    send(pairs[6][1])
    retry = port.next()["request"]
    assert retry["kind"] == "observe" and retry["call_id"] == pairs[7][0]["call_id"]
    before = port.checkpoint()
    with pytest.raises(ValueError):
        send(pairs[7][1])
    assert before == port.checkpoint()
    send(reply_for(retry, pairs[6][1]["facts"], 6))
    assert port.next()["request"]["kind"] == "paused"
    assert observation_needs(port) is None
    assert port.run.state["done"] == ["shelf", "box"]


@pytest.fixture
def events():
    req = dict(task_id="t", call_id="t.021", after_call="t.017", scene_version=3)
    keys = ["receiver_accepted", "returned_to_desk", "settled_at_desk"]
    packet = dict(run_id="r", request=dict(req, kind="observe", subgoal_id="stage",
                                          fields=["box_call_id", *keys], execution_authorized=False))
    scope = dict(run_id="r", task_id="t", box_call_id="t.017", clock_id="c")
    view = dict(req, run_id="r", frame_ref="new", clock_id="c", depth_s=[5, 5], rgb_s=[5, 5],
                settle=dict(scope, verified=True, source_ref="stop", upper_s=3.5))
    records = {key: dict(scope, kind=key, verified=True, value=True, interval_s=[n, n+.5],
                         source_ref=["control", "nav", "stop"][n-1], desk_id="desk")
               for n, key in enumerate(keys, 1)}
    return packet, view, records


def test_independent_evidence_no_assumed_call_number(events):
    result = bind_return(*events, desk_id="desk")
    assert result["status"] == "ready" and result["facts"]["box_call_id"] == "t.017"
    del events[2]["receiver_accepted"]
    assert bind_return(*events, desk_id="desk")["facts"] == {}
    events[2]["returned_to_desk"]["value"] = False
    assert bind_return(*events, desk_id="desk")["facts"] == dict(box_call_id="t.017", returned_to_desk=False)


@pytest.mark.parametrize("change,status", [
    (dict(clock_id="else"), "conflict"), (dict(run_id="other"), "conflict"),
    (dict(desk_id="other"), "conflict"), (dict(source_ref="stop"), "conflict"),
    (dict(box_call_id="t.004"), "conflict"), (dict(interval_s=[0., .2]), "conflict"),
    (dict(interval_s=[1., 2.]), "unknown"), (dict(value=1), "conflict"),
    (dict(verified=False), "unknown"), (dict(value=None), "unknown")])
def test_unlinked_or_uncertain_records(events, change, status):
    events[2]["returned_to_desk"].update(change)
    result = bind_return(*events, desk_id="desk")
    assert result["status"] == status and not result["facts"]


def test_stale_frame_and_other_stop(events):
    events[1]["rgb_s"] = [3.5, 4.]
    assert "observation_before_stop" in bind_return(*events, desk_id="desk")["conflicts"]
    events[1]["settle"]["source_ref"] = "different"
    assert "settle_reference" in bind_return(*events, desk_id="desk")["conflicts"]
