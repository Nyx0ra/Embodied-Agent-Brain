"""Compound interruptions on real TaskRun prefixes, with synthetic fault replies only."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from sgtp.v6.supervisor import DecisionError

from scene_memory.v6_joint import provider_request
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.fixture_619_joint import reply_for, supplement, water_rows
from scripts.fixture_619_transfer_cleanup import after_wait, cleanup, desk_return, tables
from scripts.replay_619_v6_host import _reopen, checkout, replay


@pytest.fixture(scope="module", params=["A", "B"])
def archive(request):
    path = Path(__file__).resolve().parents[1] / (
        "data/rehearsal.zip")
    if not path.exists():
        pytest.skip("optional 619 archive unavailable")
    checkout()
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == ARCHIVE_SHA
    with ZipFile(BytesIO(raw)) as bundle:
        yield bundle, request.param


def _prefix(archive, task, *, before=None):
    bundle, arm = archive
    folder = f"data/05_host/{arm}/{task}/"
    plan = _load(bundle, folder + "plan.json")
    scenario = "in_use" if task == "02" else "nominal"
    rows = _load(bundle, folder + f"logs/{scenario}.json")["state"]["log"]
    if before is not None:
        cutoff = f"{plan['task_id']}.{before:03}"
        rows = rows[:next(i for i, r in enumerate(rows) if r.get("request", {}).get("call_id") == cutoff)]
    additions = {"02": tables(plan["task_id"]), "03": cleanup(),
                 "04": {i: supplement("04", i, plan["task_id"]) for i in (1, 3)},
                 "05": {4: supplement("05", 4, plan["task_id"])}}.get(task)
    run, end = replay(task, plan, {"state": {"log": rows}}, guarded=True, additions=additions)
    if before is not None:
        assert end["call_id"] == cutoff
    return _reopen(run), end


def _accept(run, req, data, **overrides):
    reply = reply_for(provider_request(req), data, run.state["frame_seq"] + 1)
    run.accept(dict(reply, **overrides))
    return _reopen(run)


def _assert_progress(run, preview_numbers, verified_numbers):
    run = _reopen(run)
    s = run.state
    requests = [row["request"] for row in s["log"] if row["event"] == "request"]
    ids = [f"{s['task_id']}.{i:03}" for i in range(1, s["call_seq"] + 1)]
    assert [req["call_id"] for req in requests] == ids
    assert [r["call_id"] for r in requests if r["kind"] == "skill_preview"] == [
        ids[i - 1] for i in preview_numbers]
    assert s["actions_verified"] == [ids[i - 1] for i in verified_numbers]


def _anchor(run):
    return {k: run.state[k] for k in ("task_id", "after_call", "frame_id")}


def test_01_clarification_interrupted_then_bottle_count_regresses(archive):
    run, pause = _prefix(archive, "01")
    assert pause["kind"] == "paused"
    original = _anchor(run)
    run.clarify_water("zone-C", **original)
    run = _reopen(run)
    with pytest.raises(ValueError):
        run.clarify_water("other", **original)
    rows = water_rows()
    for kind in ("observe", "place_water", "verify_effect"):
        req = run.next()
        assert req.get("skill", req["kind"]) == kind
        run = _accept(run, req, next(rows)[1])
    view = run.next()
    assert view["after_call"].endswith(".012")
    run = _accept(run, view, dict(next(rows)[1], waters=0))
    assert run.next()["reason"] == "water_count_conflict"
    _assert_progress(run, [2, 5, 8, 12], [2, 5, 8, 12])


def test_02_wait_reopen_late_response_then_same_color_replacement(archive):
    run, pause = _prefix(archive, "02")
    assert pause["kind"] == "paused" and run.state["done"] == ["layout"]
    run.recheck_old_table(**_anchor(run))
    run = _reopen(run)
    req = run.next()
    assert req["attempt"] == 2 and req["call_id"].endswith(".013")
    facts = next(after_wait(req["task_id"], "cleared"))[1]
    with pytest.raises(DecisionError):
        _accept(run, req, facts, call_id=req["task_id"] + ".012")
    run = _reopen(run)
    assert run.next()["call_id"] == req["call_id"]
    facts["demo_ids"]["white"] = "replacement"
    run = _accept(run, req, facts)
    assert run.next()["kind"] == "paused" and run.state["done"] == ["layout"]
    _assert_progress(run, [2, 5, 8], [2, 5, 8])


@pytest.mark.parametrize("second, expected", [({}, "simulation_complete"),
                                               ({"zone_visible": False}, "paused"),
                                               ({"equipment_reference": "foreign"}, "paused")])
def test_03_reject_landing_frame_then_recheck_without_repeating_lift(archive, second, expected):
    run, req = _prefix(archive, "03")
    assert req["kind"] == "observe" and req["call_id"].endswith(".013")
    run = _accept(run, req, desk_return(), frame_id=run.state["frame_id"])
    assert run.state["log"][-1]["event"] == "observation_rejected"
    retry = run.next()
    assert retry["attempt"] == 2 and retry["after_call"] == req["after_call"]
    run = _accept(run, retry, dict(desk_return(), **second))
    result = run.next()
    assert result["kind"] == expected and ("box" in run.state["done"]) == (not second)
    assert _reopen(run).next() == result
    _assert_progress(run, [2, 5, 8, 11], [2, 5, 8, 11])


@pytest.mark.parametrize("second", [{"used_cup_id": None}, {"used_cup_id": "other-blue"}])
def test_04_missing_identity_then_incomplete_or_conflicting_recheck(archive, second):
    run, req = _prefix(archive, "04", before=5)
    assert req["kind"] == "verify_effect" and req["after_call"].endswith(".004")
    facts = dict(supplement("04", 5, req["task_id"]), returned_same_cup=True,
                 used_cup="blue", other_unchanged=True, local_evidence_verified=True)
    run = _accept(run, req, dict(facts, protected_cup_id=None))
    retry = run.next()
    assert retry["attempt"] == 2 and retry["after_call"] == req["after_call"]
    run = _accept(run, retry, dict(facts, **second))
    assert run.next()["kind"] == "paused" and run.state["done"] == []
    assert [v["verdict"] for v in run.state["guard_checks"] if v["kind"] == "verify_effect"] == [
        None, None if second["used_cup_id"] is None else False]
    _assert_progress(run, [4], [])


@pytest.mark.parametrize("missing", ["status", "stopped", "returned"])
def test_05_partial_receipt_late_completion_and_duplicate_before_effect(archive, missing):
    run, req = _prefix(archive, "05", before=5)
    assert req["skill"] == "move_box"
    complete = dict(status="completed", stopped=True, returned=True)
    run = _accept(run, req, {k: v for k, v in complete.items() if k != missing})
    assert missing not in run.state["log"][-2]["reply"]
    for _ in range(2):
        query = run.next()
        assert query["kind"] == "query_call" and query["call_id"] == req["call_id"]
        run = _reopen(run)
    run = _accept(run, req, complete)
    verify = run.next()
    assert verify["kind"] == "verify_effect" and verify["after_call"] == req["call_id"]
    with pytest.raises(DecisionError):
        _accept(run, req, complete)
    run = _reopen(run)
    assert run.next()["call_id"] == verify["call_id"]
    run = _accept(run, verify, dict(box_off_table=True, released=True, withdrawn=True,
                                   stable=True, inside_mat=True))
    view = run.next()
    assert view["kind"] == "observe" and view["subgoal_id"] == "stage"
    assert view["after_call"] == req["call_id"] and view["call_id"].endswith(".007")
    _assert_progress(run, [2, 5], [2, 5])


@pytest.mark.parametrize("bad_id", ["  ", " sim-002", "sim-002 "])
def test_05_malformed_frame_then_reopened_effect_keeps_original_request(archive, bad_id):
    run, verify = _prefix(archive, "05", before=3)
    assert verify["kind"] == "verify_effect" and verify["after_call"].endswith(".002")
    effect = dict(right_shelf=True, stable=True, withdrawn=True)
    snapshot = run.snapshot()
    with pytest.raises(ValueError, match="frame_id"):
        _accept(run, verify, effect, frame_id=bad_id)
    assert run.snapshot() == snapshot
    run = _reopen(run)
    query = run.next()
    assert query["kind"] == "query_call" and query["call_id"] == verify["call_id"]
    run = _accept(run, verify, effect)
    assert run.state["done"] == ["shelf"] and run.next()["subgoal_id"] == "box"
    _assert_progress(run, [2], [2])
