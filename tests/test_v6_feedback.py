"""Independent synthetic skill records against the pinned, read-only host."""
from copy import deepcopy
import json
from math import pi

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_exchange import PROTOCOL, V6Exchange
from scene_memory.v6_feedback import accept_feedback, feedback_needs, feedback_started
from scene_memory.v6_intake import ingest
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scripts.fixture_619_joint import reply_for


STATION = dict(station_id="home", frame_id="imu/map", map_version="m1", unit="m", angle_unit="rad")
NAV = dict(STATION, goal=dict(x=1., y=2., yaw=pi-.01), position_tolerance_m=.05, yaw_tolerance_rad=.04)


def _start(task):
    plan = dict(task_id="trial", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(skills), depends_on=None) for k, skills in GOALS[task].items()])
    return V6Exchange(EvidenceTaskRun(plan, "trial"))


def _observe(port, **facts):
    req = port.next()["request"]
    response = reply_for(req, facts, port.run.state["frame_seq"]+1)
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=response))


def _retrieve():
    port = _start("04")
    _observe(port, home_cups=["white"], home_ids=dict(white="cw"))
    _observe(port, long_cups=[])
    _observe(port, small_cups=["blue"], small_ids=dict(blue="cb"), cup_empty=True, carry_allowed=True)
    assert port.next()["request"]["skill"] == "retrieve_cup"
    return port


def _records(port, start=0):
    needs = feedback_needs(port)
    rows = {}
    for n, kind in enumerate(needs["required"], start):
        row = dict(**needs["scope"], kind=kind, interval_s=[n, n+.1], verified=True, status="completed",
                   source_ref=needs["scope"]["call_id"]+"-"+kind)
        if kind == "arrived":
            row.update(STATION, measured=True, final_pose=dict(x=1.02, y=2., yaw=.01-pi))
        rows[kind] = row
    return rows


def _batch(*rows):
    return dict(session="synthetic", clock_id="measured", records=list(rows))


def _restore(port):
    saved = port.checkpoint()
    return V6Exchange.resume(port.run.plan, json.loads(json.dumps(saved)), run_id=port.run_id,
                             latest_sha256=saved["sha256"])


def _reject(port, data, **kwargs):
    prior = port.checkpoint()
    with pytest.raises(ValueError):
        accept_feedback(port, data, **kwargs)
    assert port.checkpoint() == prior


def test_delay_out_of_order_restart_and_separate_effect():
    port = _retrieve()
    before = port.checkpoint()
    needs = feedback_needs(port)
    assert needs["missing"] == ["control_accepted", "grasp", "arrived", "release", "skill_result",
                                "StopMove", "BalanceStand", "control_released", "receiver_accepted"]
    assert not feedback_started(port) and before == port.checkpoint()
    rows = _records(port)
    late = rows.pop("BalanceStand")
    first = ingest(port, feedback=_batch(*reversed(rows.values())), navigation=NAV)
    assert first["status"] == "unknown" and first["missing"] == ["BalanceStand"]
    assert first["unresolved"] and not first["stopped"] and first["returned"]
    assert first["navigation_error"] == pytest.approx(dict(position_error_m=.02, yaw_error_rad=.02))
    port = _restore(port)
    assert feedback_started(port)
    pending = port.run.state["pending"]
    assert port.next()["request"]["kind"] == "query_call"
    ordinary = reply_for(pending, dict(status="completed", stopped=True, returned=True), 0)
    with pytest.raises(ValueError):
        ingest(port, reply=dict(protocol=PROTOCOL, run_id=port.run_id, reply=ordinary))
    _reject(port, _batch(rows["arrived"]))
    _reject(port, _batch(late), navigation=dict(NAV, position_tolerance_m=1.))
    _reject(port, dict(_batch(late), clock_id="other"))
    result = ingest(port, feedback=_batch(late))
    assert result["status"] == "completed" and not result["unresolved"]
    assert not result["physical_result_verified"] and not result["execution_authorized"]
    assert feedback_needs(port) is None and not feedback_started(port)
    port = _restore(port)
    assert not port.run.state["actions_verified"]
    _reject(port, _batch(late))
    _observe(port, returned_same_cup=True, other_unchanged=True, used_cup="blue",
             home_ids=dict(white="cw", blue="cb"), used_cup_id="cb", protected_cup_id="cw")
    assert port.run.state["actions_verified"] == [pending["call_id"]]


@pytest.mark.parametrize("skip", [
    "control_accepted", "grasp", "arrived", "release", "skill_result", "StopMove", "BalanceStand",
    "control_released", "receiver_accepted"])
def test_partial_receipt_cannot_invalidate_or_advance(skip):
    port = _retrieve()
    rows = _records(port)
    late = rows.pop(skip)
    result = accept_feedback(port, _batch(*rows.values()), navigation=NAV)
    assert result["missing"] == [skip] and result["unresolved"]
    assert port.run.state["scene_version"] == 0
    query = port.next()["request"]
    assert query["kind"] == "query_call" and query["call_id"] == late["call_id"]
    accept_feedback(port, _batch(late))
    assert port.next()["request"]["kind"] == "verify_effect"


@pytest.mark.parametrize("patch", [dict(task_id="other"), dict(run_id="old"), dict(call_id="trial.044"),
                                   dict(subgoal_id="demo"), dict(scene_version=False), dict(skill="move_box"),
                                   dict(target="white"), dict(interval_s=[2, 1]), dict(interval_s=[1.1, 2]),
                                   dict(source_ref=""), dict(status="success"), dict(verified=1),
                                   dict(frame_id="wrong"), dict(station_id="wrong"), dict(map_version="wrong"),
                                   dict(unit="cm"), dict(angle_unit="degree"), dict(measured=1),
                                   dict(final_pose=dict(x=0, y=0)), dict(final_pose=dict(x=1, y=True, yaw=0)),
                                   dict(final_pose=dict(x=float("nan"), y=1, yaw=1)), dict(goal=NAV["goal"]),
                                   dict(physical_result_verified=True)])
def test_reject_foreign_inconsistent_or_unsolicited_records(patch):
    port = _retrieve()
    rows = _records(port)
    rows["arrived"].update(patch)
    _reject(port, _batch(*rows.values()), navigation=NAV)


@pytest.mark.parametrize("patch", [dict(measured=False), dict(verified=False), dict(status="unknown"), {}])
def test_unconfirmed_arrival_is_not_a_goal_substitution(patch):
    port = _retrieve()
    rows = _records(port)
    fresh = deepcopy(rows["arrived"])
    if not patch:
        del rows["arrived"]["final_pose"]
    rows["arrived"].update(patch)
    result = accept_feedback(port, _batch(*rows.values()), navigation=NAV)
    assert result["missing"] == ["arrived"] and result["navigation_error"] is None
    resolved = accept_feedback(port, _batch(dict(fresh, source_ref="corroborated")))
    assert resolved["status"] == "completed"


@pytest.mark.parametrize("nav", [None, dict(NAV, angle_unit="deg"), dict(NAV, goal=dict(x=1, y=2)),
                                 dict(NAV, yaw_tolerance_rad=-1), dict(NAV, position_tolerance_m=False)])
def test_navigation_requires_owner_reference(nav):
    port = _retrieve()
    _reject(port, _batch(*_records(port).values()), navigation=nav)


@pytest.mark.parametrize("failure", ["grasp", "arrived", "release", "skill_result"])
def test_failure_never_credited_even_with_positive_terminal_record(failure):
    port = _retrieve()
    rows = _records(port)
    rows[failure].update(status="failed", reason="interrupted")
    if failure == "grasp":
        del rows["arrived"], rows["release"]
    late = rows.pop("control_released")
    result = accept_feedback(port, _batch(*rows.values()), navigation=NAV)
    assert result["unresolved"] and not result["returned"] and result["missing"] == ["control_released"]
    assert result["failures"][0]["reason"] == "interrupted"
    port = _restore(port)
    assert port.next()["request"]["kind"] == "query_call"
    assert accept_feedback(port, _batch(late))["status"] == "failed"
    assert _restore(port).next()["request"]["kind"] == "paused"


def test_outside_tolerance_fails_and_never_creates_an_effect():
    port = _retrieve()
    rows = _records(port)
    rows["arrived"]["final_pose"]["x"] += .5
    result = accept_feedback(port, _batch(*rows.values()), navigation=NAV)
    assert result["status"] == "failed" and result["failures"][0]["reason"] == "outside_station_tolerance"
    assert not port.run.state["effect"] and port.next()["request"]["kind"] == "paused"


def test_failed_stop_blocks_until_new_confirmation_and_remains_a_failure():
    port = _retrieve()
    rows = _records(port)
    rows["StopMove"].update(status="failed", reason="unconfirmed")
    result = accept_feedback(port, _batch(*rows.values()), navigation=NAV)
    assert result["unresolved"] and result["missing"] == ["StopMove"]
    late = dict(rows["StopMove"], source_ref="later", interval_s=[5.2, 5.3], status="completed")
    del late["reason"]
    assert accept_feedback(port, _batch(late))["status"] == "failed"


def test_later_stop_cannot_hide_a_reversed_failed_stop_record():
    port = _retrieve()
    rows = _records(port)
    old = dict(rows["StopMove"], source_ref="too-early", interval_s=[1.5, 1.6],
               status="failed", reason="initial_stop_error")
    _reject(port, _batch(old, *rows.values()), navigation=NAV)


def test_aborted_skill_still_needs_terminal_receipt_and_handoff():
    port = _retrieve()
    rows = _records(port)
    aborted = dict(rows["control_accepted"], status="failed", reason="refused")
    stop = [rows[k] for k in ("StopMove", "BalanceStand", "control_released", "receiver_accepted")]
    result = accept_feedback(port, _batch(aborted, *stop))
    assert result["missing"] == ["skill_result"] and result["unresolved"]
    _reject(port, _batch(dict(rows["skill_result"], status="failed")))
    failed = dict(rows["skill_result"], status="failed", reason="interrupted")
    assert accept_feedback(port, _batch(failed))["status"] == "failed"
    assert port.next()["request"]["kind"] == "paused"


def test_later_skill_preserves_clock_and_rejects_reused_source():
    port = _start("05")
    assert feedback_needs(port) is None
    _observe(port, bowl_bound=True, shelf_free=True, original_id="white-1", white_bound=True)
    assert port.next()["request"]["skill"] == "shelve_bowl"
    rows = _records(port)
    assert "arrived" not in rows
    _reject(port, _batch(*rows.values()), navigation=NAV)
    _reject(port, dict(_batch(*rows.values()), session="real"))
    assert accept_feedback(port, _batch(*rows.values()))["status"] == "completed"
    _observe(port, right_shelf=True, stable=True, withdrawn=True)
    _observe(port, box_bound=True, mat_free=True, box_empty=True, contents_visible=True, control_accepted=True)
    assert port.next()["request"]["skill"] == "move_box"
    assert feedback_needs(port)["clock_id"] == "measured"
    old = _records(port)
    _reject(port, _batch(*old.values()), navigation=NAV)
    fresh = _records(port, 20)
    reused = dict(fresh["control_accepted"], source_ref=rows["grasp"]["source_ref"])
    _reject(port, _batch(reused))
    assert accept_feedback(port, _batch(*fresh.values()), navigation=NAV)["status"] == "completed"
