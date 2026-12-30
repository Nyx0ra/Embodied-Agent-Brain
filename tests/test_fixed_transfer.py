"""Use the existing wire, camera and bridge doubles. No control or submission."""
from contextlib import nullcontext
from copy import deepcopy
import json

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.dexhand_camera import capture_dexhand_frame
from scene_memory.field_cup_return import EXIT, ZERO
from scene_memory.fixed_ownership import ARM_LOCK_SOURCE, arm_lock_check, body_lock_check
from scene_memory.fixed_transfer import FixedTransfer, review_fixed_transfer
from scripts.field619 import fixed_session, read_status
from test_dexhand_camera import fake
from test_fixed_bridge import CLOCK, _operator, _window as _stdout_window
from test_fixed_observation import _BASE
from test_fixed_trial import recorder
from fixture_619_status import snapshot


PARENT = dict(run_id="r", task_id="fixed", step_id="table-move", call_id="fixed.c017",
              scene_version=8, plan_version=2)


def _window(action):
    return dict(_stdout_window(action), source="bridge_tmux", process_ticks=501,
                pane=dict(server="84", session="$0", window="@0", pane="%0", tty="/dev/pts/6",
                          height=22, width=112, limit=2000), history_size=25, prefix_sha256="a" * 64)


@pytest.fixture
def transfer_case(recorder, monkeypatch, tmp_path):
    legacy, sensor = recorder
    sensor.owner_change = {}
    monkeypatch.setattr(fixed_session, "prepare_snapshot", lambda **_: nullcontext(legacy.snapshot))
    monkeypatch.setattr(fixed_session.probe, "preflight", lambda: dict(
        status="diagnostic_only", blockers=[], bridge_ref=fx.bridge_identity(_window("grasp"))))

    def select(action, *, title, note):
        depth = []
        meta, jpg = capture_dexhand_frame("/offline/.camera.sock", on_depth=depth.append)
        when = sensor.clock - .03
        click = dict(x=250, y=180, clicked_s=when, displayed_s=when-.01,
                     clicked_ns=_BASE+round((when-30)*1e9), bbox_xyxy=[230, 160, 280, 220],
                     **fixed_session.probe._guide(action)[1])
        return (dict(meta, depth_file="depth-001.png"), jpg, depth[0]), click

    def begin(root, req, **kwargs):
        row = dict(_window(req["action"]), start_ns=fx.time_ns(),
                   **{k: req[k] for k in ("run_id", "task_id", "call_id", "scene_version")})
        sensor.clock += .03
        return row

    def finish(root, req, window, **kwargs):
        return dict(window, lines=[ZERO, EXIT], end_ns=fx.time_ns() - 20_000_000,
                    end_offset=window["offset"] + 2, exit_source="proc_zombie", pane_dead_status="")

    def ownership(window):
        device = [0, 10, 301]
        lock = "FLOCK ADVISORY WRITE 82 00:0a:301 0 EOF"
        check = arm_lock_check(device, device, f"3: {lock}\n", f"ino:\t301\nlock:\t1: {lock}\n")
        body = [0, 10, 302]
        reader = "FLOCK ADVISORY READ 81 00:0a:302 0 EOF"
        shared = body_lock_check(body, body, f"4: {reader}\n", f"ino:\t302\nlock:\t2: {reader}\n")
        row = dict(source="workstation_bridge", pid=91, bridge_id=window["bridge_id"],
                   arm_owner_pid=91, process_ticks=window["process_ticks"], channels=legacy.snapshot()["channels"],
                   arm_lock=dict(source=ARM_LOCK_SOURCE, fd=7, checks=[check, deepcopy(check)]),
                   body_lock=dict(source=ARM_LOCK_SOURCE, fd=8, mode="READ", checks=[shared, deepcopy(shared)]),
                   clock_id=CLOCK, started_s=sensor.clock, sampled_s=sensor.clock, observed_unix_ns=fx.time_ns())
        return dict(row, **sensor.owner_change)

    monkeypatch.setattr(fixed_session.probe, "_live", select)
    monkeypatch.setattr(fx, "begin_bridge", begin)
    monkeypatch.setattr(fx, "finish_bridge", finish)

    def make(parent, operator="operator-a", root=tmp_path, **options):
        return FixedTransfer(root, parent=parent, hand="right", operator=operator,
                             clock_id=CLOCK, snapshot=legacy.snapshot, dex_root=tmp_path,
                             camera=lambda folder: fixed_session.SelectedCamera(
                                 folder, "C", socket_path="/offline/.camera.sock"),
                             ownership_reader=ownership, **options)

    return make, sensor


def register_action(trial, action, *, noun="bowl", change=None):
    op = dict(_operator(action), **trial.child(action), activity="idle")
    op.pop("observed_monotonic_s")
    op.update(operator=trial.meta["operator"])
    if action == "place":
        op.update(holding_after_call_id=trial.child("grasp")["call_id"], holding_ref="witness-held")
        noun = "table"
    if change:
        op.update(change)
    return fixed_session.select_once(trial, trial.observation_call(op["scene_version"]),
                                     operator=op, noun=noun, review_ref="review-" + action,
                                     register=trial.register)


def approval(trial):
    return dict(approval=dict(parent=deepcopy(trial.parent), approval_id="approval-1", granted=True,
                              observation_id="host:o0008", approved_by=trial.meta["operator"]),
                ownership=dict(lease_owner=tuple(trial.parent[k] for k in ("run_id", "task_id", "call_id")),
                               active_controllers=[]), clock_id=CLOCK)


def _wire_return(trial, sensor, action):
    register_action(trial, action)
    boundary = trial.before_submit(**approval(trial))
    req = boundary["request"]
    # Sender attestations here are controlled inputs. There is no sender.
    trial.dispatched(req, invocation_ref=boundary["invocation_ref"], native_args=boundary["native_args"],
                     sent_ns=fx.time_ns(), sent_s=sensor.clock, clock_id=CLOCK)
    row = dict(status="completed", action=action, hand="right", frame=req["frame"],
               finished=True, verified=False, completed_hands=["right"])
    if action == "place":
        row.update(estimated_depth=False, estimated_object=False)
    sensor.clock = 31.19 if action == "grasp" else 32.19
    return dict(request=req, invocation_ref=boundary["invocation_ref"], exit_code=0,
                stdout=json.dumps(row).encode()+b"\n", stderr=b"")


def _finish(trial, sensor):
    for action in ("grasp", "place"):
        trial.reply(**_wire_return(trial, sensor, action))
    sensor.clock = 33.19
    trial.handoff(dict(_operator("place", True), **trial.child("place"),
                       activity="idle", observed_monotonic_s=33.16))
    trial.observe(trial.observation_call(3))


def test_linked_requests_and_manual_outcome_without_sending(transfer_case):
    make, sensor = transfer_case
    trial = make(PARENT, method="rim")
    _finish(trial, sensor)
    result = trial.summary()
    assert result["status"] == "needs_independent_review", result
    assert result["parent"] == PARENT and result["control_returned"]
    assert result["query"] is None and not result["physical_result_verified"] and not result["sent"]
    assert not result["exposure_verified"] and not result["stop_verified"]
    grasp, place = result["children"]
    assert grasp["native_args"] == ["grasp", "rim", "right", "250", "180", "80004"]
    assert place["native_args"] == ["place", "right", "250", "180", "80014"]
    assert grasp["bridge_ref"] == place["bridge_ref"] and grasp["invocation_ref"] != place["invocation_ref"]
    for child in grasp, place:
        assert all(child[k] for k in ("registered", "boundary", "dispatched", "accepted", "completed"))
        assert child["accepted_ns"] is None
        assert child["clicked_ns"] <= child["registered_ns"] <= child["sampled_ns"] <= child["checked_ns"]
        assert child["checked_ns"] <= child["sent_ns"]
        assert child["arm_owner_pid_at_check"] == child["bridge_pid"]
        assert child["arm_ownership_at_check"] == "fdinfo_verified"
        assert child["body_ownership_at_check"] == "fdinfo_verified"
        assert child["lease_at_check"] == [PARENT[k] for k in ("run_id", "task_id", "call_id")]
    views = result["observations"]
    assert [v["after_call_id"] for v in views] == [None, grasp["call_id"], place["call_id"]]
    assert [v["call_id"] for v in views] == [trial.observation_call(n) for n in range(1, 4)]
    note = dict(result["review_template"], reviewer="witness", review_ref="independent-record",
                recorded_ns=_BASE+4_000_000_000)
    note["checks"] = dict.fromkeys(note["checks"], True)
    reviewed = review_fixed_transfer(trial.folder, review=note)
    assert reviewed["status"] == "manual_consistent" and not reviewed["physical_result_verified"]
    assert review_fixed_transfer(trial.folder, review=dict(note, reviewer="operator-a"))["status"] == "paused"


def test_only_unsent_boundary_and_no_restart_or_reused_ids(transfer_case):
    make, sensor = transfer_case
    first = make(PARENT)
    row = register_action(first, "grasp")
    assert not row["sent"] and row["status"] == "recorded"
    assert first.summary()["children"][0]["registered"] and not first.summary()["children"][0]["boundary"]
    packet = first.before_submit(**approval(first))
    assert packet["status"] == "submission_boundary" and packet["native_args"] == row["native_args"]
    assert not packet["sent"] and not packet["execution_authorized"]
    restarted = review_fixed_transfer(first.folder)
    assert restarted["query_only"] and not restarted["resume_allowed"]
    assert restarted["query"]["invocation_ref"] == row["invocation_ref"]
    assert restarted["children"][0]["dispatched"] is None
    with pytest.raises(FileExistsError):
        make(dict(PARENT, plan_version=3, step_id="different"))
    second = make(dict(PARENT, call_id="fixed.c031"))
    assert second.child("grasp")["call_id"] != first.child("grasp")["call_id"]
    assert second.child("place")["invocation_ref"] != first.child("place")["invocation_ref"]
    assert second.observation_call(1) != first.observation_call(1)
    assert second.summary()["observations"] == [] and len(sensor.requests) == 2
    with pytest.raises(ValueError):
        first.before_submit(**approval(first))


@pytest.mark.parametrize("reason", ["queue", "clock", "approval", "lease", "other_controller",
                                    "owner", "bridge", "changed_channel", "missing_lock", "missing_body",
                                    "delayed_write"])
def test_both_boundaries_require_same_session_and_current_evidence(transfer_case, monkeypatch, reason):
    make, sensor = transfer_case
    trial = make(PARENT)
    trial.reply(**_wire_return(trial, sensor, "grasp"))
    register_action(trial, "place")
    args = approval(trial)
    if reason == "queue":
        sensor.clock += .24
    elif reason == "clock":
        args.update(clock_id="a"*16)
    elif reason == "approval":
        args["approval"].update(observation_id="different")
    elif reason == "lease":
        args["ownership"].update(lease_owner=("r", "fixed", "other"))
    elif reason == "other_controller":
        args["ownership"].update(active_controllers=["nav"])
    elif reason == "owner":
        sensor.owner_change["arm_owner_pid"] = 92
    elif reason == "bridge":
        sensor.owner_change["bridge_id"] = [1, 200, 334]
    elif reason == "changed_channel":
        sensor.owner_change["channels"] = dict(trial.snapshot()["channels"], nav="shared")
    elif reason == "missing_lock":
        sensor.owner_change["arm_lock"] = None
    elif reason == "missing_body":
        sensor.owner_change["body_lock"] = None
    else:
        save = fx._save

        def delayed(folder, name, data):
            save(folder, name, data)
            if name == "place-boundary.json":
                sensor.clock += .22

        monkeypatch.setattr(fx, "_save", delayed)
    with pytest.raises(ValueError):
        trial.before_submit(**args)
    assert trial.stage == "paused" and not trial.summary()["control_returned"]
    assert not (trial.folder / "place-dispatch.json").exists()
    assert len(sensor.requests) == 4


@pytest.mark.parametrize("issue", ["timeout", "wrong_call", "duplicate", "interrupted"])
def test_late_conflicting_or_uncertain_never_authorizes_place(transfer_case, issue):
    make, sensor = transfer_case
    trial = make(PARENT)
    args = _wire_return(trial, sensor, "grasp")
    if issue == "timeout":
        with pytest.raises(ValueError):
            trial.reply(**dict(args, exit_code=None, stdout=b""))
        assert (trial.folder / "grasp.stdout").read_bytes() == b""
    elif issue == "wrong_call":
        args.update(invocation_ref=trial.child("place")["invocation_ref"])
    else:
        trial.reply(**args)
        if issue == "interrupted":
            trial.pause("held_interrupted", intervention_ref="observed-incident")
    with pytest.raises(ValueError, match="unexpected_or_late_reply"):
        trial.reply(**args)
    report = trial.summary()
    assert report["status"] == "paused" and not report["control_returned"] and report["holding"] is None
    assert not report["retry_allowed"] and report["quarantined_replies"] == 1
    assert next(trial.folder.glob("quarantine-*.stdout")).read_bytes() == args["stdout"]
    if issue in ("timeout", "wrong_call"):
        assert report["query"]["call_id"] == trial.child("grasp")["call_id"]
    with pytest.raises(ValueError):
        register_action(trial, "place")
    assert len(sensor.requests) == 2


def test_hold_survives_a_blocked_second_view_but_is_not_current(transfer_case, monkeypatch):
    make, sensor = transfer_case
    trial = make(PARENT)
    trial.reply(**_wire_return(trial, sensor, "grasp"))
    monkeypatch.setattr(fixed_session.probe, "preflight", lambda: dict(status="hold"))
    with pytest.raises(ValueError, match="blocked"):
        register_action(trial, "place")
    report = trial.summary()
    assert report["last_hand_state"] == "holding" and report["holding_ref"] == "witness-held"
    assert report["holding"] is None and report["control_owner"] == "unknown"
    assert report["next_action"] == "check_holding_and_control_in_person"
    assert not (trial.folder / "view2").exists() and len(sensor.requests) == 2


@pytest.mark.parametrize("mistake", ["hand", "child", "receipt_as_hold"])
def test_wrong_placement_identity_rejected_before_new_camera_read(transfer_case, mistake):
    make, sensor = transfer_case
    trial = make(PARENT)
    grasp = trial.reply(**_wire_return(trial, sensor, "grasp"))
    changes = {"hand": dict(hand="left"), "child": dict(call_id=grasp["call_id"]),
               "receipt_as_hold": dict(holding_ref=grasp["reply_sha256"])}
    with pytest.raises(ValueError):
        register_action(trial, "place", change=changes[mistake])
    assert trial.summary()["status"] == "paused" and len(sensor.requests) == 2


def test_incorrect_sender_timing_is_retained_and_does_not_authorize_replay(transfer_case):
    make, sensor = transfer_case
    trial = make(PARENT)
    entry = register_action(trial, "grasp")
    assert entry["selection"]["noun"] == "bowl" and entry["selection"]["x"] == 250
    trial.before_submit(**approval(trial))
    sensor.clock += .3
    with pytest.raises(ValueError, match="expired_frame"):
        trial.dispatched(entry["request"], invocation_ref=entry["invocation_ref"],
                         native_args=entry["native_args"], sent_ns=fx.time_ns(),
                         sent_s=sensor.clock, clock_id=CLOCK)
    result = trial.summary()
    assert result["query"]["call_id"] == entry["request"]["call_id"]
    assert result["reason"] == "expired_frame_at_submission" and result["status"] == "paused"
    assert fx._load(trial.folder, "grasp-dispatch.json")["sent_s"] == sensor.clock


def test_changed_owner_after_queue_and_interruption_cannot_revive_writer(transfer_case):
    make, sensor = transfer_case
    trial = make(PARENT)
    register_action(trial, "grasp")
    args = approval(trial)
    def ownership():
        trial.pause("operator_intervened", intervention_ref="incident-1")
        return args["ownership"]
    with pytest.raises(ValueError, match="interrupted_transfer"):
        trial.before_submit(approval=args["approval"], ownership=ownership, clock_id=CLOCK)
    assert trial.stage == "paused" and trial.summary()["pause"]["intervention_ref"] == "incident-1"


def test_status_lock_mode_is_separate_from_bridge_ownership(tmp_path, monkeypatch):
    path = tmp_path / "arm.lock"
    path.touch()
    monkeypatch.setattr(read_status.os, "major", lambda dev: 0, raising=False)
    monkeypatch.setattr(read_status.os, "minor", lambda dev: 10, raising=False)
    row = f"1: FLOCK ADVISORY WRITE 91 00:0a:{path.stat().st_ino} 0 EOF"
    assert read_status._lock_mode(path, row) == "exclusive"
    assert read_status._lock_mode(path, row.replace("WRITE 91 ", "WRITE -1 ")) == "exclusive"
    assert read_status._lock_mode(path, row.replace("WRITE", "READ")) == "shared"
    assert read_status._lock_mode(path, row.replace("00:0a", "00:0f")) == "not_observed"


def test_pid_only_archive_may_replay_but_current_boundary_requires_fd_evidence(transfer_case):
    make, _ = transfer_case
    trial = make(PARENT)
    register_action(trial, "grasp")
    trial.before_submit(**approval(trial))
    boundary = fx._load(trial.folder, "grasp-boundary.json")
    del boundary["control"]["body_lock"]
    (trial.folder / "grasp-boundary.json").write_text(json.dumps(boundary), encoding="utf-8")
    assert trial.summary()["reason"] == "body_ownership_unconfirmed"
    meta = fx._load(trial.folder, "run.json")
    del meta["body_ownership_schema"]
    (trial.folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    old = trial.summary()["children"][0]
    assert old["body_ownership_at_check"] == "historical_shared_only"
    assert old["arm_ownership_at_check"] == "fdinfo_verified"
    del boundary["control"]["arm_lock"]
    (trial.folder / "grasp-boundary.json").write_text(json.dumps(boundary), encoding="utf-8")
    new_record = trial.summary()
    assert new_record["reason"] == "bridge_ownership_unconfirmed" and not new_record["children"][0]["boundary"]
    meta = fx._load(trial.folder, "run.json")
    del meta["arm_ownership_schema"]
    (trial.folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    historical = trial.summary()
    assert historical["query_only"] and not historical["resume_allowed"]
    assert historical["children"][0]["arm_ownership_at_check"] == "historical_pid_only"
