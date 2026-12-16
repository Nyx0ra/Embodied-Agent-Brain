"""Synthetic task 02 observations through the pinned offline host."""
import json
import sys

import pytest

pytest.importorskip("sgtp.v6.long_task.host")

from scene_memory.v6_exchange import V6Exchange, PROTOCOL
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scene_memory.v6_table_input import accept_table_view
from scripts.fixture_619_joint import reply_for


TABLES = dict(map_version="m", clock_id="c", viewpoint_id="screen",
              long=dict(id="long", cup_ids=dict(blue="lb", white="lw")),
              demo=dict(id="demo", cup_ids=dict(blue="db", white="dw")))
PAIR = ("blue", None, "white")


def start():
    plan = dict(task_id="t", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["02"].items()])
    return V6Exchange(EvidenceTaskRun(plan, "t"))


def view(port, old=PAIR, demo=PAIR, busy=False, moved=()):
    req = port.next()["request"]
    n = port.run.state["frame_seq"] + 1
    frame = f"img-{n}"
    data = {k: req[k] for k in ("task_id", "call_id", "subgoal_id", "scene_version", "after_call")}
    data.update(run_id=port.run_id, frame_id=frame, frame_seq=n, time_s=float(n), clock_id="c",
                map_version="m", session="synthetic", usable=True)
    data["conditions"] = dict(frame_ref=frame, source_ref="conditions", verified=True,
                              values=dict(reach_clear=True, demo_ready=True, old_in_use=busy,
                                          storage_free=True, sign_in_ready=True))
    for role, slots in (("long", old), ("demo", demo)):
        data[role] = dict(table_id=role, frame_ref=frame, source_ref=role, viewpoint_id="screen",
                          complete=True, verified=True, slots=[
                              None if not color else dict(color=color, id=TABLES[role]["cup_ids"][color],
                                  verified=True, identity_method="physical_marker", identity_ref=role+color)
                              for color in slots])
    effect = req["kind"] == "verify_effect"
    if effect or req["subgoal_id"] == "clear":
        origin = port.run.state["guard_config"]["table_input"]["before" if effect else "ready"]
        span = dict(source_ref="motion-" + frame, interval_s=[origin["time_s"], float(n)],
                    continuous=True, independent_of_executor=True, verified=True, moved_ids=list(moved))
        record = {k: data[k] for k in ("run_id", "task_id", "call_id", "after_call", "clock_id", "frame_id")}
        record.update(from_call=origin["call_id"], from_frame=origin["frame_id"], spans=[span])
        data["motion" if effect else "continuity"] = record
    return data


def observe(port, **kwargs):
    return accept_table_view(port, view(port, **kwargs), tables=TABLES)


def test_resume_cli_uses_separate_registry_and_keeps_receipt_local(tmp_path, monkeypatch):
    from scripts import exchange_619_v6 as cli
    port = start()
    data = view(port)
    cp = port.checkpoint()
    out = tmp_path / "next"
    args = ["exchange", "resume", "--out", str(out), "--run-id", port.run_id, "--latest-sha256", cp["sha256"]]
    for option, item in [("plan", port.run.plan), ("checkpoint", cp), ("view", data), ("view-config", TABLES)]:
        path = tmp_path / (option + ".json")
        path.write_text(json.dumps(item), encoding="utf-8")
        args.extend(["--" + option, str(path)])
    monkeypatch.setattr(cli, "checkout", lambda: None)
    monkeypatch.setattr(cli.sys, "addaudithook", lambda hook: None)
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    receipt = json.loads((out / "view_receipt.json").read_bytes())
    assert receipt["call_id"] == data["call_id"] and not receipt["unknown"]
    packet = json.loads((out / "request.json").read_bytes())
    assert "view_receipt" not in packet and packet["request"]["call_id"] != data["call_id"]


def waiting():
    port = start()
    observe(port)
    observe(port)
    observe(port, busy=True)
    assert port.next()["request"]["kind"] == "paused"
    cp = port.checkpoint()
    port = V6Exchange.resume(port.run.plan, cp, run_id=port.run_id, latest_sha256=cp["sha256"])
    port.run.recheck_old_table(**{k: port.run.state[k] for k in ("task_id", "after_call", "frame_id")})
    return port


def skill(port):
    req = port.next()["request"]
    assert req["kind"] == "skill_preview"
    reply = reply_for(req, dict(status="completed", stopped=True, returned=True), 0)
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))
    return req


def test_resume_then_store_both():
    port = waiting()
    observe(port)
    for old, uid in (((None, None, "white"), "lb"), ((None, None, None), "lw")):
        skill(port)
        observe(port, old=old, moved=[uid])
        observe(port, old=old)
    assert port.next()["request"]["kind"] == "simulation_complete"


def test_swap_preserves_instance_ids_and_requires_independent_motion():
    port = start()
    observe(port, demo=("white", None, "blue"))
    for demo, uid in (((None, "white", "blue"), "dw"),
                      (("blue", "white", None), "db"), (PAIR, "dw")):
        assert skill(port)["skill"] == "move_slot"
        observe(port, demo=demo, moved=[uid])
        observe(port, demo=demo)
    observe(port)
    observe(port)
    assert skill(port)["target"] == "long.blue"


def test_incomplete_motion_keeps_a_witnessed_wrong_cup():
    port = waiting()
    observe(port)
    assert skill(port)["target"] == "long.blue"
    data = view(port, old=(None, None, "white"), moved=["db"])
    data["motion"]["spans"][0]["interval_s"][0] += .25
    accept_table_view(port, data, tables=TABLES)
    assert port.next()["request"]["kind"] == "paused"


def test_busy_change_survives_fresh_matching_view():
    port = start()
    observe(port)
    observe(port)
    observe(port, busy=True, moved=["db"])
    assert port.next()["request"]["kind"] == "paused"
    port.run.recheck_old_table(**{k: port.run.state[k] for k in ("task_id", "after_call", "frame_id")})
    observe(port)
    assert port.next()["request"]["kind"] != "skill_preview"


@pytest.mark.parametrize("problem", ["other_pair", "dependent", "no_motion"])
def test_storage_effect_needs_matching_long_cup_evidence(problem):
    port = waiting()
    data = view(port)
    first = data["continuity"]["spans"][0]
    start_s, end_s = first["interval_s"]
    first["interval_s"] = [start_s, end_s - 1]
    data["continuity"]["spans"].append(dict(first, source_ref="next", interval_s=[end_s-1, end_s]))
    accept_table_view(port, data, tables=TABLES)
    assert skill(port)["target"] == "long.blue"
    data = view(port, old=(None, None, "white"), moved=["lb"])
    if problem == "other_pair":
        data["motion"]["spans"][0]["moved_ids"] = ["db"]
    elif problem == "dependent":
        data["motion"]["spans"][0]["independent_of_executor"] = False
    else:
        del data["motion"]
    accept_table_view(port, data, tables=TABLES)
    assert not port.run.state["actions_verified"]
    assert port.next()["request"]["kind"] != "skill_preview"


@pytest.mark.parametrize("problem", ["gap", "missing", "changed", "unverified", "tracking"])
def test_matching_endpoints_insufficient(problem):
    port = waiting()
    data = view(port)
    span = data["continuity"]["spans"][0]
    if problem == "gap":
        span["interval_s"][0] += .5
    elif problem == "missing":
        del data["continuity"]
    elif problem == "changed":
        span["moved_ids"] = ["dw"]
    elif problem == "tracking":
        data["demo"]["slots"][0]["identity_method"] = "tracker"
    else:
        span["verified"] = False
    result = accept_table_view(port, data, tables=TABLES)
    if problem in ("missing", "gap", "unverified"):
        assert "demo_unchanged" in result["unknown"]
    assert port.next()["request"]["kind"] != "skill_preview"


@pytest.mark.parametrize("problem", ["swap", "direction", "run", "origin", "time", "order", "call"])
def test_rejected_before_host_consumption(problem):
    port = waiting()
    data = view(port)
    prior = port.checkpoint()
    record = data["continuity"]
    if problem == "swap":
        data["demo"]["slots"][0]["id"] = "lb"
    elif problem == "direction":
        data["long"]["viewpoint_id"] = "reverse"
    elif problem == "run":
        record["run_id"] = "other"
    elif problem == "origin":
        record["from_frame"] = "busy"
    elif problem == "time":
        data["time_s"] -= 1
    elif problem == "order":
        record["spans"][0]["interval_s"].reverse()
    else:
        record["call_id"] = "another"
    with pytest.raises(ValueError):
        accept_table_view(port, data, tables=TABLES)
    assert port.checkpoint() == prior
