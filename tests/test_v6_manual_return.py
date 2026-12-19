"""Offline-only behaviour of the explicitly selected 04 assisted branch."""
import json

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from sgtp.v6.long_task.host import TaskRun
from scene_memory.v6_log import digest
from scene_memory.v6_manual_return import ManualReturnRun


VIDEO = "a"*64
PLAN = dict(task_id="test04", execution_authorized=False, contract=dict(search="borrowed_cup"),
            nodes=[dict(key="retrieve", skills=["retrieve_cup"], depends_on=None),
                   dict(key="demo", skills=["stage_bowl", "tilt_empty"], depends_on=["retrieve"])])


def start():
    return ManualReturnRun(PLAN, video_sha256=VIDEO)


def reopen(run):
    return ManualReturnRun.resume(PLAN, json.loads(json.dumps(run.snapshot())), video_sha256=VIDEO)


def submit(run, view, seq, req=None):
    run.accept_view(req or run.next(), session=VIDEO, frame_id=f"{seq:064x}", frame_seq=seq, view=view)


@pytest.mark.parametrize("before,after,target,side", [
    ("B0", "BW", "white", "right"), ("0W", "BW", "blue", "left"),
    ("W0", "WB", "blue", "right"), ("0B", "WB", "white", "left")])
def test_reopen_before_and_after_manual_return(before, after, target, side):
    run = start()
    submit(run, before, 10)
    run = reopen(run)
    req = run.next()
    assert req["phase"] == "home_recheck" and req["fields"] == ["home_slots"]
    assert req["after_call"] is None and not req["execution_authorized"]
    run = reopen(run)
    assert run.next()["kind"] == "query_call" and run.next()["call_id"] == req["call_id"]
    submit(run, after, 20, req)
    stop = run.next()
    assert stop["kind"] == "paused" and not stop["completed"]
    assert reopen(run).next() == stop
    s = run.state
    assert s["choice"]["target"] == target and s["choice"]["selected"] == side
    assert s["choice"]["protected"] == s["memory"]["protected"] != target
    assert not s["actions_verified"] and s["memory"]["searched"] == []
    assert [r["request"]["kind"] for r in s["log"] if r["event"] == "request"] == ["observe"]*2


def test_foreign_old_or_unbound_frames_do_not_consume_pending():
    run = start()
    first = run.next()
    submit(run, "B0", 10, first)
    req = run.next()
    before = run.snapshot()
    for changes in (dict(request=first), dict(session="b"*64), dict(frame_seq=10),
                    dict(frame_id=f"{10:064x}"), dict(request=dict(req, after_call="other"))):
        args = dict(request=req, session=VIDEO, frame_id="c"*64, frame_seq=20, view="BW")
        with pytest.raises(ValueError):
            run.accept_view(**{**args, **changes})
        assert run.snapshot() == before
    with pytest.raises(ValueError):
        run.accept({"facts": {}})
    assert run.snapshot() == before


def test_incomplete_or_moved_protected_never_yields_a_choice():
    for after in ("WB", "0B", "0W", "?", "B0", "00"):
        run = start()
        submit(run, "B0", 1)
        submit(run, after, 2)
        result = run.next()
        if result["kind"] == "observe":
            assert result["attempt"] == 2
            submit(run, after, 3, result)
            result = run.next()
        assert result["kind"] == "paused" and not run.state["choice"]
    run = start()
    submit(run, "BW", 1)
    assert run.next()["kind"] == "paused" and not run.state["choice"]


def test_never_import_long_table_pending_or_substitute_memory():
    native = TaskRun(PLAN, PLAN["task_id"])
    req = native.next()
    reply = {k: req[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
    native.accept(dict(reply, session=VIDEO, frame_id="b"*64, frame_seq=1,
                       usable=True, facts={"home_cups": ["blue"]}))
    assert native.next()["fields"] == ["long_cups"]
    with pytest.raises(ValueError):
        reopen(native)
    run = start()
    submit(run, "B0", 1)
    run.next()
    record = run.snapshot()
    record["state"]["memory"]["borrowed"] = "blue"
    record["sha256"] = digest(record["state"])
    with pytest.raises(ValueError, match="inconsistent"):
        ManualReturnRun.resume(PLAN, record, video_sha256=VIDEO)
