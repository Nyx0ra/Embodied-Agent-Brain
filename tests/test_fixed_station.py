"""Exercise managed receipts, control custody and the real operator call sequence offline."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.fixed_guard import FixedGuard, _mark
from scene_memory.fixed_bridge import _EXIT_BYTES
from scene_memory.fixed_ownership import ARM_LOCK_SOURCE
from scene_memory.field_cup_return import ZERO, EXIT
from scripts.field619 import fixed_station as console, fixed_window as window, fixed_keeper as keeper
from scripts.field619.fixed_run import open_fixed_run, _stopped
from test_fixed_client import client, _station_port
from test_fixed_sender import _expire
from test_fixed_guard import _send, _contend, SENDER
from test_fixed_run import installed, transfer_case, recorder, snapshot, fake, _select
from test_fixed_transfer import CLOCK, _stdout_window


def test_stale_path_or_old_established_command_never_authorizes_a_new_receiver(tmp_path, monkeypatch):
    from scripts.field619 import fixed_service
    rows = {"-Hxa": "", "-Htan": ""}
    calls = []

    def read(argv, **kwargs):
        calls.append(argv)
        assert argv[0] == "/usr/bin/ss" and kwargs["timeout"] == 1
        return rows[argv[1]]

    monkeypatch.setattr(fixed_service, "subprocess", NS(check_output=read))
    fixed_service.require_vacant_endpoints(tmp_path)
    rows["-Htan"] = "ESTAB 0 0 127.0.0.1:18766 127.0.0.1:4251\n"
    with pytest.raises(ValueError, match="old_web"):
        fixed_service.require_vacant_endpoints(tmp_path)
    for endpoint in (".skills.sock", ".arm.sock"):
        rows["-Hxa"] = f"u_str ESTAB 0 0 * 401 {tmp_path / endpoint} 505\n"
        with pytest.raises(ValueError, match="old_skill_or_arm"):
            fixed_service.require_vacant_endpoints(tmp_path)
    path = tmp_path / ".skills.sock"
    path.touch()
    with pytest.raises(ValueError, match="old_listener"):
        fixed_service.require_vacant_endpoints(tmp_path)
    assert path.exists() and len(calls) == 6


def test_takeover_checks_known_onboard_navigation_and_propagates_check_failure(monkeypatch):
    def never_run(argv, **kwargs):
        assert argv[0] == "/usr/bin/ssh" and argv[-2] == "unitree"
        assert "BatchMode=yes" in argv and "StrictHostKeyChecking=yes" in argv
        assert kwargs["check"] and kwargs["timeout"] == 8
        assert "[g]1_navigation_node" in argv[-1] and "[g]1_live_desktop" in argv[-1]
        assert argv[-1].endswith('test "$?" -eq 1')
        raise OSError("unconfirmed")
    monkeypatch.setattr(keeper, "subprocess", NS(run=never_run))
    with pytest.raises(OSError, match="unconfirmed"):
        keeper._check_onboard_navigation()


@pytest.mark.parametrize("failure", [None, "channel", "stop", "timeout", "locks"])
def test_keeper_ctrl_c_only_reaches_original_bridge_and_never_excuses_lost_checks(
        tmp_path, monkeypatch, failure):
    """Model the foreground group without signaling pytest or spawning a driver."""
    import signal
    import subprocess

    previous = object()
    dispositions = [previous]
    child = NS(pid=82, returncode=None)
    child.poll = lambda: child.returncode
    calls = []

    def install(number, handler):
        assert number == signal.SIGINT
        dispositions.append(handler)
        return dispositions[-2]

    def popen(*args, **kwargs):
        assert dispositions == [previous] and not kwargs.get("start_new_session")
        calls.append("bridge")
        return child

    def ordinary(home):
        assert dispositions[-1] == signal.SIG_IGN
        calls.append("inspection")
        if failure == "channel":
            raise ValueError("station_channel_conflict")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("private command", .2)

    def verify(*, bridge=None):
        if bridge and failure == "locks":
            raise ValueError("unsafe value not intended for the journal")
        return {}

    def tick(delay):
        assert child.returncode is None
        child.returncode = 0

    monkeypatch.setattr(keeper, "signal", NS(signal=install, SIGINT=signal.SIGINT, SIG_IGN=signal.SIG_IGN))
    monkeypatch.setattr(keeper, "subprocess", NS(Popen=popen, STDOUT=subprocess.STDOUT,
                                                SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(keeper, "_check_ordinary", ordinary)
    monkeypatch.setattr(keeper, "_registered_receiver", lambda *_: None)
    monkeypatch.setattr(keeper, "now_peer", lambda pid: (pid, 1000, 390))
    monkeypatch.setattr(keeper, "sleep", tick)
    monkeypatch.setattr(keeper, "_renew", lambda *_: None)
    monkeypatch.setattr(keeper, "_load", lambda *_: dict(pid=82, process_ticks=390, ref="test"))
    monkeypatch.setattr(keeper, "_gate_closed", lambda _, name: name == "mapped.json" or
                        (name == "stop.request" and failure == "stop") or
                        (name == "revoked.json" and child.returncode is not None))
    locks = NS(pass_bridge_fds=lambda: (9, 10), verify=verify)
    direct = NS(verify=lambda: None, row={"port_fd": 11})
    original = dict(keeper={}, receiver=[], ref="test")
    # Even a clean driver exit never permits release after receiver revocation.
    with pytest.raises(ValueError, match="manual_takeover_required"):
        keeper._foreground(tmp_path, original, locks, NS(check=dict), direct, tmp_path)
    assert dispositions == [previous, signal.SIG_IGN, previous]
    assert calls == ["bridge", "inspection"] and not (tmp_path / "released.json").exists()
    assert fx._load(tmp_path, "exit.json")["returncode"] == 0
    if failure is None:
        assert not (tmp_path / "interrupted.json").exists()
        return
    row = fx._load(tmp_path, "interrupted.json")
    expected = {"channel": ("ordinary", "station_channel_conflict"), "stop": ("host", "host_interrupted"),
                "timeout": ("ordinary", "TimeoutExpired"), "locks": ("bridge_locks", "ValueError")}
    assert (row["check"], row["code"]) == expected[failure]
    assert row["recorded_ns"] > 0 and "private command" not in str(row) and "unsafe value" not in str(row)


@pytest.mark.parametrize("fault", [None, "idle", "zombie", "wrong_zombie", "timeout", "nonzero", "wrong_fd", "permission",
                                   "conflict", "stop", "backup", "truncated", "wrong_generation"])
def test_bridge_fd_disappearing_before_waitpid_only_accepts_a_verified_exit(tmp_path, monkeypatch, fault):
    """Reproduce the #27 ordering without a terminal, driver, control stream or live procfs."""
    from pathlib import Path
    import subprocess
    from scene_memory import fixed_window_evidence as evidence

    original = dict(keeper=dict(pid=81, process_ticks=380), keeper_fds={"arm": 11},
                    ref="sample", locks={"arm": 1}, body_mode="WRITE", receiver=[80, 1000, 360],
                    clock_id=CLOCK, purpose="observe" if fault == "idle" else "transfer")
    child = NS(pid=82, returncode=None)
    child.poll = lambda: child.returncode
    prefix = evidence.STANDBY_START + b"\n"
    expected = evidence._IDLE_EXIT if fault == "idle" else evidence._CYCLE + evidence._EXIT
    foreground = dict(uid=0, pgrp=81)
    waits = []

    def popen(*args, stdout, **kwargs):
        stdout.write(prefix + (expected[:-1] if fault == "truncated" else expected))
        stdout.flush()
        info = (tmp_path / "bridge.log").stat()
        initial = dict(run_id="sample", task_id="fixed", call_id="check", scene_version=1,
                       exclusion_ref="sample", managed=True, source="bridge_stdout", bridge_id=[2, 1, 4],
                       keeper=original["keeper"], reserved_fds=original["keeper_fds"], reserved_locks=original["locks"],
                       purpose=original["purpose"], bridge_mode="standby", bridge_phase="idle", clock_id=CLOCK,
                       pid=82, process_ticks=391 if fault == "wrong_generation" else 390, foreground=foreground,
                       log_id=[info.st_dev, info.st_ino], start_ns=info.st_mtime_ns - 1, offset=len(prefix),
                       prefix_sha256=sha256(prefix).hexdigest())
        _mark(tmp_path, "attached.json", dict(ref="sample", bridge=initial))
        return child

    def verify(*, bridge=None):
        if bridge:
            assert bridge == (82, 390)
            if fault == "conflict":
                child.returncode = 0  # Even a coincident reap cannot clear a real conflict.
                raise ValueError("window_locks_changed")
            if fault in ("zombie", "wrong_zombie"):
                raise keeper.UnreapedProcess(82, 390 if fault == "zombie" else 391)
            path = "/proc/81/fd/11" if fault == "wrong_fd" else "/proc/82/fdinfo/8"
            cause = PermissionError(13, "denied", path) if fault == "permission" else FileNotFoundError(2, "gone", path)
            raise ValueError("window_lock_evidence_unavailable") from cause
        return dict(original, status="keeper_observed", bridge=None, started_s=keeper.monotonic())

    def wait(*, timeout):
        assert not waits and 0 < timeout < .25 and child.poll() is None
        live = fx._load(tmp_path, "current.json")
        assert live["bridge"] is None and live["status"] == "keeper_observed"
        assert not (tmp_path / "exit.json").exists()
        waits.append(timeout)
        if fault == "timeout":
            raise subprocess.TimeoutExpired("driver", timeout)
        if fault == "stop":
            (tmp_path / "stop.request").touch()
        child.returncode = 1 if fault == "nonzero" else 0
        return child.returncode

    def backup():
        if fault == "backup" and waits:
            raise ValueError("lock_backup_exited")
        if (tmp_path / "exit.json").exists():
            (tmp_path / "revoked.json").touch()  # Never authorize an actual release in this test.
        return dict(pid=83, process_ticks=385)

    def tick(delay):
        assert (tmp_path / "interrupted.json").exists()
        child.returncode = 0 if child.returncode is None else child.returncode

    child.wait = wait
    _mark(tmp_path, "mapped.json", dict(pid=82, process_ticks=390, ref="sample"))
    monkeypatch.setattr(keeper, "Path", NS(home=lambda: tmp_path))
    monkeypatch.setattr(keeper, "_load", fx._load)
    monkeypatch.setattr(keeper, "sleep", tick)
    monkeypatch.setattr(keeper, "signal", NS(signal=lambda *a: None, SIGINT=2, SIG_IGN=1))
    monkeypatch.setattr(keeper, "subprocess", NS(Popen=popen, STDOUT=subprocess.STDOUT,
                                                SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(keeper, "_check_ordinary", lambda *_: None)
    monkeypatch.setattr(keeper, "_registered_receiver", lambda *_: None)
    monkeypatch.setattr(keeper, "now_peer", lambda pid: (pid, 1000, 390))
    monkeypatch.setattr(evidence, "_process", lambda _: dict(foreground, ppid=1))
    monkeypatch.setattr(evidence, "_clock", lambda: CLOCK)
    monkeypatch.setattr(evidence.native, "Path", lambda path: tmp_path / "proc" if path == "/proc" else Path(path))
    monkeypatch.setattr(evidence, "_log_info", lambda info, owner: evidence.native._log_id(info))
    locks = NS(pass_bridge_fds=lambda: (9, 10), verify=verify)
    direct = NS(verify=lambda: None, row={"port_fd": 11})
    errors = {"nonzero": "bridge_exit_unconfirmed", "backup": "lock_backup_exited",
              "truncated": "original_bridge_exit_required", "wrong_generation": "original_bridge_exit_required"}
    with pytest.raises(ValueError, match=errors.get(fault, "manual_takeover_required")):
        keeper._foreground(tmp_path, original, locks, NS(check=backup), direct, tmp_path)
    assert bool(waits) == (fault not in ("wrong_fd", "permission", "conflict", "wrong_zombie"))
    if fault in ("wrong_fd", "permission"):
        row = fx._load(tmp_path, "interrupted.json")
        assert row["lock_errno"] == (13 if fault == "permission" else 2)
        assert row["bridge_descriptor"] == ("fdinfo/8" if fault == "permission" else None)
        assert "/proc/" not in str(row)
    assert not (tmp_path / "released.json").exists()
    if fault in errors:
        assert not (tmp_path / "exit.json").exists()
    else:
        assert fx._load(tmp_path, "exit.json")["returncode"] == 0
        assert (tmp_path / "interrupted.json").exists() == (fault not in (None, "idle", "zombie"))


def _lock(n, pid=81):
    device = [0, 10, n]
    return dict(path_device=device, fd_device=device, global_lock=[pid, *device], fd_lock=[pid, *device])


@pytest.fixture
def station(installed, monkeypatch, request):
    mode = getattr(request, "param", None)
    side_grip = mode == "side_left"
    if side_grip:
        mode = "left"
    standby = mode in ("standby", "left", "right")
    root, ports, sensor = installed
    monkeypatch.setattr(window, "now_peer", lambda: SENDER)
    monkeypatch.setattr(window, "_private", lambda _: [7, 80])
    monkeypatch.setattr(window, "workstation_clock_id", lambda: CLOCK)
    for module in (window, console):
        monkeypatch.setattr(module, "monotonic", fx.monotonic)
        monkeypatch.setattr(module, "time_ns", fx.time_ns)
    monkeypatch.setattr(window, "_load", fx._load)
    monkeypatch.setattr(keeper, "_load", fx._load)
    dex = root
    root = window.next_window(root / "operator-windows")
    panel = dict(hand="right", noun="cup") if side_grip else None
    w = window.StationWindow(root, operator="operator-a", purpose="transfer", manifest="checked", panel=panel,
                             method="side" if side_grip else "auto")
    w.dex = dex
    w.original = dict(w.request, keeper=dict(pid=80, process_ticks=303),
                      direct=dict(stack_fd=13, port_fd=14, stack_device=[0, 10, 305], port_id=[2, 123]),
                      locks=dict(arm=_lock(301, 82), body=_lock(302), nav=_lock(303)),
                      keeper_fds=dict(arm=10, body=11, nav=12))
    w.keeper = window.ids(w.original["keeper"])
    _mark(root, "keeper.json", w.original)
    w.bridge = dict(pid=91, process_ticks=501)
    w.controllers = lambda: []
    calls = []
    scope = ("run_id", "task_id", "call_id", "scene_version")

    def start(_, req, **kw):
        row = dict(_stdout_window(req["action"]), **{k:req[k] for k in scope}, process_ticks=501,
                   keeper=w.original["keeper"], prefix_sha256="a"*64, managed=True, foreground={"pgrp":80},
                   start_ns=fx.time_ns(), clock_id=CLOCK)
        if standby:
            row.update(bridge_mode="standby", bridge_phase="active" if req["action"] == "place" else "idle")
        if "invocation_ref" in req or "frame" in req:
            sensor.clock += .03  # Registration precedes the passive sample, as in the station reader.
        return row

    monkeypatch.setattr(window, "managed_start", start)
    w.initial = w.begin(_stdout_window("grasp") | dict(action="grasp"))
    if standby:
        w.initial.update(purpose="transfer", call_id="check")
    w.bridge_ref = fx.bridge_identity(w.initial)
    _mark(root, "attached.json", dict(ref=w.ref, bridge=w.initial))

    def proof(*, returning):
        row = dict(clock_id=CLOCK, keeper=w.original["keeper"], source=ARM_LOCK_SOURCE,
                   bridge=None if returning else w.bridge, locks=deepcopy(w.original["locks"]),
                   keeper_fds=w.original["keeper_fds"], status="keeper_observed" if returning else "shared_with_bridge",
                   body_mode="WRITE", body_other_readers=[], nav_absent_from_bridge=not returning,
                   started_s=fx.monotonic(), sampled_s=fx.monotonic(), observed_unix_ns=fx.time_ns())
        if not returning:
            row.update(bridge_fds=dict(arm=7, body=8))
        return row

    w.evidence = proof
    w.preflight = lambda **kw: dict(bridge_ref=w.bridge_ref, status="diagnostic_only", blockers=[])

    def finish(_, req, win, *, exit_record, **kw):
        from scene_memory.fixed_window_evidence import _CYCLE
        return dict(win, exit_record=exit_record, lines=[ZERO, EXIT], end_ns=fx.time_ns()-5_000_000,
                    end_offset=win["offset"] + _EXIT_BYTES + (len(_CYCLE) if standby else 0))

    monkeypatch.setattr(window, "managed_finish", finish)
    monkeypatch.setattr(keeper, "managed_finish", finish)

    def pair(sent, received):
        if sent is not received.source:
            raise ValueError("foreign")
        return 111, 222

    guard = FixedGuard(sender=SENDER, listener=SENDER, journal=root, managed=w,
                       reservation=w, stream_pair=pair)
    w.receiver = NS(bindings=NS(guard=guard))
    if mode in ("left", "right"):
        source = ports["inventory_for_frame"]
        def inventory(jpeg, data):
            cup = dict(noun="cup", reviewed_table="B", operator="operator-a", review_source="operator_visual_review",
                       participant_slot="center")
            return dict(source(jpeg, data), objects={"current": cup})
        ports.update(noun="cup", inventory_for_frame=inventory,
                     cup_goal=dict(operator="operator-a", noun="cup", table="A", side=mode,
                                   source="operator_visual_review", image_sha256="a"*64))
    if side_grip:
        ports.update(method="side")
    ports.update(station_exclusion=guard, active_controllers=w.controllers, run_id=w.ref)
    run = open_fixed_run(root, enabled=True, **ports)
    pending = run.request_approval()
    run.approve(pending["approval_id"], True, operator="operator-a")
    trial = run.adapter.trial
    original = trial.ownership_reader

    def ownership(win):
        row = original(win)
        row["channels"].update(arm="exclusive", body="exclusive", nav="exclusive")
        row["body_lock"]["mode"] = "WRITE"
        row["window_locks"] = proof(returning=False)
        return row

    trial.ownership_reader = ownership
    sample = trial.snapshot

    def snapshot(reader, *, returning):
        def guarded_reader():
            row = reader()
            if standby and not returning:
                row["source"] = "g1config.dashboard.fixed_click"
                for signal in row["rows"]:
                    if signal[0] in ("MID-360", "雷达点云", "FAST-LIO"):
                        signal[1:] = [None, "not_sampled"]
            row["channels"].update(arm="exclusive", body="exclusive", nav="exclusive")
            return row
        return window.StationWindow.snapshot(w, guarded_reader, returning=returning)

    w.snapshot = snapshot
    paths = {k:v["path_device"] for k,v in w.original["locks"].items()}
    absence = dict(status="absence_observed", paths=paths)

    def receipt(folder, filename, **kwargs):
        assert filename == "released.json" and w.exited and run.adapter.lease.owner
        assert guard.phase == "handback" and (folder / "guard-checked.json").is_file()
        request = keeper._ready_to_release(folder, w.original, proof(returning=True), fx._load(folder, "exit.json"))
        calls.append("durable_release")
        result = dict(ref=w.ref, guard_sha256=request["guard_sha256"], absence=absence,
                      source=request["source"], direct_closed=window.digest(w.original["direct"]))
        _mark(folder, "released.json", result)
        return result

    monkeypatch.setattr(window, "_wait_record", receipt)
    monkeypatch.setattr(window, "role_paths", lambda: {})
    monkeypatch.setattr(window, "read_window_absence", lambda *_: absence)
    return NS(run=run, guard=guard, sensor=sensor, window=w, calls=calls, rejections=[],
              traces=[], admitted=[], sample=sample)


def _exercise(case, client, monkeypatch, *, placement_photo=False):
    w, run = case.window, case.run
    port, _ = _station_port(run, client, monkeypatch)
    ordinary = run.deliver

    def deliver(inv, *, client, owner):
        action = inv.call["request"]["action"]
        _contend(case)
        return _send(case, client, monkeypatch, owner, action, selected=inv, deliver=ordinary)

    monkeypatch.setattr(run, "deliver", deliver)

    def exit_bridge(*, exiting):
        assert exiting and case.calls == ["grasp", "place"]
        case.sensor.clock = 33.19
        _mark(w.folder, "exit.json", dict(w.bridge, keeper=w.original["keeper"], returncode=0,
              log_id=w.initial["log_id"], observed_ns=fx.time_ns()-20_000_000))

    monkeypatch.setattr(w, "wait_for_bridge", exit_bridge)

    case.prompts = []
    def confirm(prompt, text):
        case.prompts.append((prompt, text))
        _contend(case)
        if text.startswith("EMPTY "):
            assert (w.folder / "exit.json").is_file()

    return console._move_once(w, run, client, port, confirm, placement_photo=placement_photo)


def test_complete_local_window_with_original_caller_and_durable_dual_return(
        station, client, monkeypatch, record_property):
    report = _exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place", "durable_release"]
    assert station.guard.phase == "returned" and station.window.released
    assert report["receiver_guard"] == "handback_recorded" and not report["physical_result_verified"]
    assert not report["station_exclusion_verified"] and not report["resume_allowed"]
    assert station.run.adapter.lease.owner is None
    folder = station.window.folder
    assert not (station.run.adapter.trial.folder / "placement-photo").exists()
    pending = window.inspect_latest(folder.parent)
    assert pending["status"] == "hold" and pending["control_returned"] is None
    assert pending["parent"] == report["parent"]
    _mark(folder, "closed.json", dict(status="closed", window=folder.name,
          release_sha256=window.digest(fx._load(folder, "released.json"))))
    checked = window.inspect_latest(folder.parent)
    assert checked["status"] == "closed" and checked["original"]["receiver_guard"] == "handback_recorded"
    assert [c["invocation_ref"] for c in checked["children"]] == station.admitted
    assert checked["control_returned"] is None and not checked["retry_allowed"]
    record_property("controlled_station_cycle", json.dumps(dict(
        source="controlled_inputs", calls=station.calls, guarded_phases=sorted(set(station.rejections)),
        handback=report["receiver_guard"], real_connections=0, device_reads=0, real_receipts=0,
        physical_result_verified=False, child_ids=station.admitted)))


@pytest.mark.parametrize("station,side,label", [("left", "LEFT", "体验者左侧"), ("right", "RIGHT", "体验者右侧")],
                         indirect=["station"])
def test_cup_goal_through_guarded_host_and_dual_return(station, side, label, client, monkeypatch):
    report = _exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place", "durable_release"]
    assert [text.split()[0] for _, text in station.prompts] == ["GRASP", "PLACE-" + side, "EMPTY"]
    assert label in station.prompts[1][0] and station.run.adapter.trial.camera.cup_destination == label
    assert report["receiver_guard"] == "handback_recorded" and not report["physical_result_verified"]
    assert station.run.adapter.lease.owner is None and len(set(station.admitted)) == 2


def test_placement_photo_needs_explicit_transfer_selection():
    assert "placement_photo" not in console._selection("operator-a right bowl transfer")[0]
    assert console._selection("operator-a right cup transfer photo")[0]["placement_photo"] is True
    for mode in ("bowl observe photo", "bowl transfer photo again"):
        with pytest.raises(ValueError):
            console._selection("operator-a right " + mode)


@pytest.mark.parametrize("station", ["standby"], indirect=True)
@pytest.mark.parametrize("fault", [None, "camera", "old_pair"])
def test_optional_placement_photo_is_separate_from_view3_and_never_gates_return(
        station, client, monkeypatch, fault):
    from scene_memory import fixed_observation
    from test_fixed_trial import _wire_depth

    trial = station.run.adapter.trial
    requests = []
    read = fixed_observation.capture_dexhand_frame

    def photo(address, **kwargs):
        requests.append(address)
        assert station.calls == ["grasp", "place"] and trial.stage == "handoff"
        assert station.guard.phase == "handback" and len(trial.views) == 2
        assert not (station.window.folder / "exit.json").exists()
        if fault == "camera":
            raise OSError("no image")
        n = 20 if fault == "old_pair" else 23
        # Only the supplemental read sees this fault. The next request samples a
        # live latest-frame service, not a queue of prior requests' unused bytes.
        with monkeypatch.context() as patch:
            patch.setattr(station.sensor, "responses", [_wire_depth(n), _wire_depth(n+1)])
            return read(address, **kwargs)

    monkeypatch.setattr(fixed_observation, "capture_dexhand_frame", photo)
    report = _exercise(station, client, monkeypatch, placement_photo=True)
    assert requests == ["/offline/.camera.sock"]
    assert station.calls == ["grasp", "place", "durable_release"]
    assert report["receiver_guard"] == "handback_recorded" and not report["physical_result_verified"]
    assert "placement_photo" not in report and len(report["observations"]) == 3
    assert trial.views[2]["capture"]["depth_file"] == "depth-003.png"

    def inspect():
        return fx.review_fixed_trial(trial.folder, include_placement_photo=True)
    checked = inspect()
    assert checked["control_returned"] and checked["status"] == "needs_independent_review"
    extra = checked["placement_photo"]
    if fault:
        assert extra["status"] == "unavailable"
        return
    assert extra["status"] == "supplement_only" and extra["before_control_return"]
    assert extra["invocation_ref"] == trial.child("place")["invocation_ref"]
    assert not extra["physical_result_verified"] and not extra["exposure_verified"]
    assert extra["image_sha256"] not in checked["review_template"]["image_sha256"]
    assert trial.receipts[1]["completed_ns"] < extra["received_ns"] < checked["handoff"]["end_ns"]
    folder = trial.folder / "placement-photo"
    original = fx._load(folder, "record.json")
    for edit in (dict(invocation_ref="other"), dict(recorded_ns=checked["handoff"]["end_ns"])):
        (folder / "record.json").write_text(json.dumps(dict(original, **edit)), encoding="utf-8")
        assert inspect()["placement_photo"]["status"] == "unavailable"
    (folder / "record.json").write_text(json.dumps(original), encoding="utf-8")
    (folder / "color.jpg").write_bytes(trial.views[2]["jpeg"])
    assert inspect()["placement_photo"]["status"] == "unavailable"
    assert station.run.inspect()["receiver_guard"] == "handback_recorded"


@pytest.mark.parametrize("station", ["standby"], indirect=True)
def test_standby_transfer_requires_the_archived_measured_plan(station, client, monkeypatch):
    report = _exercise(station, client, monkeypatch)
    assert report["receiver_guard"] == "handback_recorded"
    trial = station.run.adapter.trial
    assert [row["window"]["bridge_phase"] for row in trial.receipts] == ["idle", "active"]
    saved = trial.folder / "place-plan.json"
    changed = json.loads(saved.read_bytes())
    changed["plan"]["x"] += 1
    saved.write_text(json.dumps(changed), encoding="utf-8")
    assert station.run.inspect().get("receiver_guard") != "handback_recorded"


def test_place_preflight_requires_the_same_active_bridge_and_completed_grasp(station):
    w = station.window
    w.initial = dict(w.initial, bridge_mode="standby", bridge_phase="idle")
    with pytest.raises(ValueError, match="original_grasp_receipt_required"):
        window.StationWindow.preflight(w, action="place")
    station.guard._phase = "place"
    def active_only(expected):
        assert expected["bridge_phase"] == "active" and fx.bridge_identity(expected) == w.bridge_ref
        assert w.initial["bridge_phase"] == "idle"
        raise ValueError("checked_active_before_sampling")
    w.confirm = active_only
    with pytest.raises(ValueError, match="checked_active_before_sampling"):
        window.StationWindow.preflight(w, action="place")


def test_no_false_handback_when_another_user_still_holds_the_resource(station, client, monkeypatch):
    def busy(*_):
        raise ValueError("guard_locks_busy")
    monkeypatch.setattr(window, "read_window_absence", busy)
    with pytest.raises(ValueError, match="guard_locks_busy"):
        _exercise(station, client, monkeypatch)
    report = station.run.inspect()
    assert report["control_returned"] is None and not station.window.released
    assert station.guard.phase == "hold" and station.run.adapter.lease.owner


def test_connected_expiry_and_legacy_unknown_stay_distinct_on_restart(station, client, monkeypatch):
    run = station.run
    port, _ = _station_port(run, client, monkeypatch)
    inv = _select(run, "grasp")
    _expire(station, monkeypatch, "submit")
    with pytest.raises(ValueError, match="expired_frame_at_submission"):
        _send(station, client, monkeypatch, port, "grasp", selected=inv)
    assert "first_write" not in station.traces[0] and not station.admitted
    base = station.window.folder.parent
    state = window.inspect_latest(base)
    child = state["children"][0]
    assert state["status"] == "hold" and state["sent_scope"] == "inspection_only"
    times = child["recorded_frame_age_ms"]
    assert times["write_refused"] >= times["checked"] > 250 and "at_first_write" not in times
    assert child["write_refused"] is True and child["dispatched"] is False
    assert state["original"]["query"] is None and not state["retry_allowed"]
    assert station.guard.phase == "hold" and run.adapter.lease.owner and not station.window.released
    # A conflicting record, or an older client without the positive refusal,
    # must still leave the original invocation unresolved.
    folder = inv.trial.folder
    _mark(folder, "grasp-unknown.json", dict(invocation_ref=child["invocation_ref"], sent=None,
                                            reason="no_matching_write_completion"))
    for legacy in (False, True):
        if legacy:
            (folder / "grasp-write-refused.json").rename(folder / "archived-refusal.json")
        state = window.inspect_latest(base)
        assert state["children"][0]["dispatched"] is None and not state["children"][0]["write_refused"]
        assert state["original"]["query"]["invocation_ref"] == child["invocation_ref"]
        assert state["next_action"] == "query_original_call_only" and not state["retry_allowed"]
    with pytest.raises(ValueError):
        window.next_window(base)


def test_only_the_exact_dead_keeper_can_be_recognized():
    keeper_id = dict(pid=123, process_ticks=321)
    def row(pid=123, state="Z", ticks=321, code=15):
        return f"{pid} (a ) b) {state} {('0 ' * 18)}{ticks} {('0 ' * 29)}{code}".encode()
    assert window._terminated_keeper(row(), keeper_id)
    for other in (row(pid=124), row(state="S"), row(ticks=322), row(code=9), b"123 (b) Z"):
        assert not window._terminated_keeper(other, keeper_id)


def test_console_challenges_keep_the_original_and_separate_grasp_from_place(monkeypatch):
    seen = []
    ref = "transfer-" + "7"*24 + "cafebabe"
    monkeypatch.setattr(console, "_interactive_line", lambda prompt: seen.append(prompt) or "GRASP cafebabe")
    console._agree("确认", "GRASP " + ref + ".grasp.invoke")
    with pytest.raises(ValueError, match="operator_confirmation_required"):
        console._agree("确认", "PLACE " + ref + ".place.invoke")
    assert ref + ".grasp.invoke" in seen[0] and ref + ".place.invoke" in seen[1]


def test_denied_grasp_requires_intact_refusal_and_new_observation(station, client, monkeypatch):
    run, w = station.run, station.window
    port, _ = _station_port(run, client, monkeypatch)
    inv = _select(run, "grasp")
    monkeypatch.setattr(station.guard, "stream_pair", lambda *_: None)
    with pytest.raises(ValueError):
        _send(station, client, monkeypatch, port, "grasp", selected=inv)
    f, t = w.folder, inv.trial.folder
    _mark(f, "revoked.json", dict(ref=w.ref, at=fx.time_ns()))
    _mark(f, "interrupted.json", dict(ref=w.ref))
    _mark(f, "exit.json", dict(observed_ns=fx.time_ns()+1))
    monkeypatch.setattr(window, "_interruption_exit", lambda folder, owner, *, denied: dict(
        previous=f.name, operator="operator-a", ref=w.ref, retry_allowed=False, control_returned=None,
        keeper_sha256=window.digest(window._load(f, "keeper.json")), log_sha256="b"*64, exit_sha256="a"*64))
    ref = window._review_interrupted_grasp(f, "operator-a", denied=True)
    assert ref["dispatched"] is True and not ref["retry_allowed"]
    options = dict(operator="operator-a", reference=ref, confirm_incident=lambda _: True)
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(f.parent, **options, purpose="transfer")
    with pytest.raises(ValueError, match="incident_review_required"):
        window.next_window(f.parent, **dict(options, confirm_incident=lambda _: False), purpose="observe")
    new = window.next_window(f.parent, **options, purpose="observe")
    assert window.inspect_latest(f.parent)["previous_unresolved"]["dispatched"] is True
    with pytest.raises(ValueError, match="incident_review_cannot_authorize_transfer"):
        window.StationWindow(new, operator="operator-a", manifest="checked", purpose="transfer")
    window.cancel_unused(new)
    with pytest.raises(ValueError, match="completed_observation_required"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a")
    raw = t / "grasp.line"
    raw.write_bytes(raw.read_bytes().replace(b"fixed_request_not_admitted", b"unknown"))
    with pytest.raises(ValueError):
        window._review_interrupted_grasp(f, "operator-a", denied=True)
    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(f.parent, purpose="observe", operator="operator-a")


def test_manual_review_preserves_unresolved_call_and_can_only_start_observation(station, client, monkeypatch):
    run, w = station.run, station.window
    port, _ = _station_port(run, client, monkeypatch)
    inv = _select(run, "grasp")
    _expire(station, monkeypatch, "submit")
    monkeypatch.setattr(inv, "_record_refusal", lambda *_: False)  # Older client did not attest refusal.
    with pytest.raises(ValueError):
        _send(station, client, monkeypatch, port, "grasp", selected=inv)
    f, t = w.folder, inv.trial.folder
    _mark(f, "revoked.json", dict(ref=w.ref, at=fx.time_ns()))
    _mark(f, "interrupted.json", dict(ref=w.ref))
    _mark(f, "exit.json", dict(observed_ns=fx.time_ns()+1))
    if not (t / "camera_diagnostics.jsonl").exists():
        (t / "camera_diagnostics.jsonl").touch()
    monkeypatch.setattr(window, "_interruption_exit", lambda folder, owner, **_: dict(
        previous=f.name, operator="operator-a", ref=w.ref, retry_allowed=False, control_returned=None,
        keeper_sha256=window.digest(window._load(f, "keeper.json")), log_sha256="b"*64, exit_sha256="a"*64))
    approved = window._archive_digest(f)
    assert window.inspect_latest(f.parent)["records_sha256"] == approved
    with pytest.raises(ValueError, match="independent_incident_review_required"):
        window.next_window(f.parent, operator="operator-a", purpose="observe", confirm_incident=lambda _: True)
    reference = window._review_expired_grasp(f, "operator-a")
    options = dict(operator="operator-a", purpose="observe", reference=reference)
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a", reference=reference, confirm_incident=lambda _: True)
    for bad in (False, "", approved):
        with pytest.raises(ValueError, match="incident_review_required"):
            window.next_window(f.parent, **options, confirm_incident=lambda _: bad)
    def race(_):
        (t / "camera_diagnostics.jsonl").write_bytes(b"changed")
        return True
    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(f.parent, **options, confirm_incident=race)
    with pytest.raises(ValueError, match="independent_incident_review_required"):
        window.next_window(f.parent, **options, confirm_incident=lambda _: True)
    approved = window._archive_digest(f)
    options.update(reference=window._review_expired_grasp(f, "operator-a"))
    new = window.next_window(f.parent, **options, confirm_incident=lambda _: True)
    assert window._archive_digest(f) == approved
    assert window.inspect_latest(f.parent)["previous_unresolved"]["query"] == run.inspect()["query"]
    with pytest.raises(ValueError, match="incident_review_cannot_authorize_transfer"):
        window.StationWindow(new, operator="operator-a", manifest="checked", purpose="transfer")
    window.cancel_unused(new)
    with pytest.raises(ValueError, match="completed_observation_required"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a")
    later = window.next_window(f.parent, purpose="observe", operator="operator-a")
    assert window.inspect_latest(f.parent)["previous_unresolved"]["query"] == run.inspect()["query"]
    record = new / "previous-transfer-review.json"
    record.rename(new / "missing")
    with pytest.raises(ValueError, match="missing_interruption_review"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a")
    (new / "missing").rename(record)
    assert not (later / "parent.json").exists()
    _mark(t, "grasp-receiver-return.json", dict(invocation_ref=inv.call["invocation_ref"]))
    with pytest.raises(ValueError, match="conflicting_grasp_evidence"):
        window._review_expired_grasp(f, "operator-a")
    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a")


def test_managed_foreign_nav_inode_rejected_before_first_write(station, client):
    w = station.window
    original = w.evidence

    def changed(**kwargs):
        row = original(**kwargs)
        row["locks"]["nav"] = _lock(399)
        return row

    w.evidence = changed
    with pytest.raises(ValueError, match="managed_window_ownership"):
        _select(station.run, "grasp")
    assert station.guard.phase == "hold" and not station.calls


@pytest.mark.parametrize("station", [None, "side_left"], indirect=True)
def test_managed_no_send_view_never_builds_a_live_owner(station, client):
    station.window.request["purpose"] = "observe"
    inv = _select(station.run, "grasp")
    client.stop_before_write(inv)
    state = _stopped(station.run)
    method = station.window.request.get("grasp_method", "auto")
    assert fx._load(inv.trial.folder, "grasp.json")["selection"]["method"] == method
    assert state["stopped_before_first_write"] and state["client_connection"] == "intercepted"
    assert state["query"] is None and not station.calls


def test_window_reuse_and_replacing_live_launch_are_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(window, "_private", lambda _: [1, 1])
    monkeypatch.setattr(window, "_load", fx._load)
    folder = window.next_window(tmp_path)
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(tmp_path)
    _mark(folder, "closed.json", dict(status="closed", window=folder.name, release_sha256="other"))
    _mark(folder, "released.json", dict(absence={"status":"absence_observed"}))
    with pytest.raises(ValueError, match="unresolved"):
        window.next_window(tmp_path)
    with pytest.raises(ValueError, match="interactive_station_required"):
        console.main(["--send"])


@pytest.fixture
def interrupted_review(station, tmp_path, monkeypatch):
    """A fresh ledger with an original, still pending TopAgent checkpoint."""
    from scripts.field619 import fixed_launch, fixed_service
    from scene_memory.fixed_bridge import _START
    w = station.window
    base = tmp_path / "review"
    folder = window.next_window(base)
    host = folder / station.run.folder.name
    host.mkdir()
    for name in ("host.json", "preflight.json"):
        _mark(host, name, fx._load(station.run.folder, name))
    ref = w.ref
    owner = dict(w.request, purpose="observe", receiver=[9000001, 101, 3])
    original = dict(w.original, **owner, keeper=dict(pid=9000002, process_ticks=100))
    for name in ("keeper.json", "lock-backup-original.json"):
        _mark(folder, name, original)
    _mark(folder, "receiver.json", owner)
    _mark(folder, "observation-failed.json", dict(ref=ref, error="ValueError"))
    for name in ("interrupted.json", "revoked.json"):
        _mark(folder, name, dict(ref=ref))
    common = dict(ref=ref, original_sha256=fx.digest(original))
    _mark(folder, "lock-backup-ready.json", dict(common, keeper=original["keeper"], clock_id=original["clock_id"],
          backup=dict(pid=9000003, process_ticks=102), status="backup_holding"))
    _mark(folder, "lock-backup-hold.json", dict(common, status="manual_safety_takeover_required",
          reason="lock_backup_parent_changed", backup_pid=9000003, recorded_ns=150))
    prefix = _START + b"\n"
    log = folder / "bridge.log"
    log.write_bytes(prefix + (ZERO + "\n" + EXIT + "\n").encode())
    bridge = dict(pid=9000004, process_ticks=103, keeper=original["keeper"])
    _mark(folder, "bridge.json", dict(bridge, ref=ref, gate_installed=True))
    initial = dict(bridge, run_id=ref, task_id="fixed", call_id="check", scene_version=1, managed=True,
                   reserved_locks=original["locks"], reserved_fds=original["keeper_fds"], exclusion_ref=ref,
                   source="bridge_stdout", clock_id=original["clock_id"], start_ns=50, bridge_id=[1, 2, 3],
                   log_id=[log.stat().st_dev, log.stat().st_ino], offset=len(prefix),
                   prefix_sha256=sha256(prefix).hexdigest())
    _mark(folder, "attached.json", dict(ref=ref, bridge=initial))
    _mark(folder, "exit.json", dict(bridge, observed_ns=120, returncode=0, log_id=initial["log_id"]))
    monkeypatch.setattr(window.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(fixed_service, "require_vacant_endpoints", lambda dex: None)
    monkeypatch.setattr(fixed_launch, "check_stack_absent", lambda row: None)
    monkeypatch.setattr(window, "role_paths", lambda: {})
    monkeypatch.setattr(window, "read_window_absence", lambda paths, prior: dict(
        status="absence_observed", paths={k: v["path_device"] for k, v in prior["locks"].items()}))
    return folder


def test_review_only_allows_a_new_observation_without_modifying_failed_window(interrupted_review):
    folder = interrupted_review
    prior = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    opts = dict(operator="operator-a", purpose="observe")
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(folder.parent, operator="operator-a", purpose="transfer", confirm_review=lambda r: True)
    with pytest.raises(ValueError, match="interruption_review_required"):
        window.next_window(folder.parent, **opts, confirm_review=lambda r: False)
    old = window.inspect_latest(folder.parent)
    assert old["status"] == "hold" and old["last_host_status"] == "waiting_approval"
    assert old["observation_failure"] == "ValueError"
    new = window.next_window(folder.parent, **opts, confirm_review=lambda r: True)
    receipt = fx._load(new, "previous-observation-review.json")
    assert receipt["previous"] == folder.name and receipt["control_returned"] is None
    assert not receipt["retry_allowed"] and receipt["new_purpose"] == "observe"
    assert prior == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="cannot_authorize_transfer"):
        window.StationWindow(new, operator="operator-a", manifest="checked", purpose="transfer")


def test_failed_observation_cannot_reopen_on_a_race_or_a_stale_endpoint(interrupted_review, monkeypatch):
    from scripts.field619 import fixed_service
    folder = interrupted_review
    opts = dict(operator="operator-a", purpose="observe")

    def busy(dex):
        raise ValueError("old_listener_or_bridge_present")

    with monkeypatch.context() as patch:
        patch.setattr(fixed_service, "require_vacant_endpoints", busy)
        with pytest.raises(ValueError, match="old_listener_or_bridge_present"):
            window.next_window(folder.parent, **opts, confirm_review=lambda r: pytest.fail())

    def race(review):
        _mark(folder, "parent.json", dict(ref=review["ref"]))
        return True

    with pytest.raises(ValueError, match="not_interrupted_preapproval_observation"):
        window.next_window(folder.parent, **opts, confirm_review=race)
    assert list(folder.parent.iterdir()) == [folder]


def test_unused_cancellation_loses_to_a_real_claim_and_never_reopens_an_armed_window(tmp_path, monkeypatch):
    monkeypatch.setattr(window, "_private", lambda _: [1, 1])
    monkeypatch.setattr(window, "_load", fx._load)
    assert window.inspect_latest(tmp_path)["status"] == "no_history"
    first = window.next_window(tmp_path)
    window.cancel_unused(first)
    assert fx._load(first, "closed.json")["status"] == "never_armed"
    assert window.inspect_latest(tmp_path)["status"] == "never_armed"
    second = window.next_window(tmp_path)
    claim = dict(ref="keeper", pid=89)
    _mark(second, "keeper-claim.json", claim)
    with pytest.raises(ValueError, match="missing_unused"):
        window.cancel_unused(second)
    _mark(second, "unused.json", claim)
    _mark(second, "keeper.json", claim)
    with pytest.raises(ValueError, match="may_have_been_armed"):
        window.cancel_unused(second)
    inspection = window.inspect_latest(tmp_path)
    assert inspection["status"] == "hold" and not inspection["execution_authorized"]
    assert inspection["control_returned"] is None and not inspection["retry_allowed"]
    assert not (second / "closed.json").exists()


def test_preflight_failure_is_diagnostic_only_and_still_requires_unused_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(window, "_private", lambda _: [1, 1])
    monkeypatch.setattr(window, "_load", fx._load)
    folder = window.next_window(tmp_path)
    claim = dict(ref="keeper", pid=89)
    _mark(folder, "keeper-claim.json", claim)
    _mark(folder, "receiver.json", dict(ref="keeper", purpose="observe"))
    _mark(folder, "preflight-failed.json", dict(reason="station_dex_guard_failed", pid=89, at=1))
    assert window.inspect_latest(tmp_path)["status"] == "hold"
    with pytest.raises(ValueError, match="missing_unused"):
        window.cancel_unused(folder)
    _mark(folder, "unused.json", claim)
    window.cancel_unused(folder)
    result = window.inspect_latest(tmp_path)
    assert result["status"] == "never_armed" and result["preflight_failure"] == "station_dex_guard_failed"
    assert not result["execution_authorized"] and not result["retry_allowed"]


@pytest.mark.parametrize("rejection", ["fixed_binding_unconfirmed", "cup_context_unavailable"])
def test_closed_rejected_first_view_is_neither_approval_nor_timing_evidence(tmp_path, monkeypatch, rejection):
    monkeypatch.setattr(window, "_private", lambda _: [1, 1])
    monkeypatch.setattr(window, "_load", fx._load)
    folder = window.next_window(tmp_path)
    ref = "window-first-view"
    host = folder / ("host-" + fx.digest([ref, "fixed"])[:32])
    host.mkdir()
    _mark(host, "host.json", dict(run_id=ref, task_id="fixed", model_requests=0))
    call = dict(call_id="fixed.c0001", skill="observe", role="observe", seq=1,
                status="rejected", target_call_id=None)
    state = dict(run_id=ref, task_id="fixed", status="paused_missing_evidence",
                 pending=dict(kind="missing"), calls={call["call_id"]: call}, calls_made=1,
                 observations_made=0, observations=[], scene_version=0, plan=None, steps=None)
    record = dict(state=state)
    _mark(host, "preflight.json", dict(record, sha256=fx.digest(record)))
    _mark(folder, "receiver.json", dict(ref=ref, purpose="observe"))
    _mark(folder, "observation-failed.json", dict(ref=ref, reason=rejection))
    _mark(folder, "keeper.json", dict(ref=ref, purpose="observe", direct={}, locks={}))
    released = dict(ref=ref, source="no_send_empty_return", direct_closed=fx.digest({}),
                    absence=dict(status="absence_observed", paths={}))
    _mark(folder, "released.json", released)
    assert window.inspect_latest(tmp_path)["status"] == "hold"
    _mark(folder, "closed.json", dict(window=folder.name, status="closed", release_sha256=fx.digest(released)))
    row = window.inspect_latest(tmp_path)
    assert row["status"] == "closed" and row["last_host_status"] == "paused_missing_evidence"
    assert not row["retry_allowed"] and not row["execution_authorized"]
    assert not window._completed_observation(folder)
    with pytest.raises(ValueError, match="original_preapproval_required"):
        window._pending_approval(folder, ref)
    (folder / "transfer-conflict").mkdir()
    assert window.inspect_latest(tmp_path)["status"] == "hold"


def test_native_halt_latches_before_publishing_the_interprocess_stop(station):
    from scripts.field619.fixed_admission import guarded_session
    w = station.window
    seen = []

    class Session:
        def halt(self):
            seen.append((station.guard.phase, (w.folder / "stop.request").exists()))

    session = guarded_session(Session, station.guard)()
    session.halt()
    assert seen == [("hold", False)] and (w.folder / "stop.request").is_file()
    with pytest.raises(ValueError, match="cancelled_station_takeover"):
        keeper._open_for_takeover(w.folder)
    session.halt()


@pytest.mark.parametrize("failure", ["stop", "timeout", "peer"])
def test_window_release_rechecks_custody_after_backup_ack(station, monkeypatch, failure):
    w = station.window
    request = dict(ref=w.ref, issued_s=30.0)
    _mark(w.folder, "release-request.json", request)
    events = []
    monkeypatch.setattr(keeper, "Path", NS(home=lambda: w.dex))
    monkeypatch.setattr(keeper, "monotonic", lambda: 30.1)
    monkeypatch.setattr(keeper, "now_peer", lambda _: SENDER)

    def exit_backup():
        events.append("ack")
        if failure == "stop":
            w.stop_driver()
        elif failure == "timeout":
            monkeypatch.setattr(keeper, "monotonic", lambda: 32.5)
        else:
            monkeypatch.setattr(keeper, "now_peer", lambda _: (*SENDER[:2], SENDER[2] + 1))

    direct = NS(verify=lambda: events.append("verify"), close=lambda: events.append("closed"))
    locks = NS(verify=lambda: w.original, close=lambda: events.append("released"))
    with pytest.raises(ValueError, match="withdrawn_station_release"):
        keeper._release(w.folder, w.original, locks, NS(close_after_handback=exit_backup), direct, request)

    def first_hold(_):
        assert fx._load(w.folder, "interrupted.json")["reason"] == "manual_takeover_required"
        raise TimeoutError("bounded hold")

    monkeypatch.setattr(keeper, "sleep", first_hold)
    with pytest.raises(TimeoutError, match="bounded hold"):
        keeper._retain_on_loss(w.folder, w.original, locks, direct)
    assert events == ["verify", "ack", "verify"] and not (w.folder / "released.json").exists()


def test_prompt_waits_for_original_ready_line_and_verified_exit(station, monkeypatch):
    from scene_memory.fixed_bridge import _START
    w = station.window
    w.check_receiver = lambda: None
    calls = []
    w.attach = lambda: calls.append("attached")
    _mark(w.folder, "bridge.json", w.bridge)
    w.log.write_bytes(b"taking over\n")

    def complete(_):
        assert not calls
        calls.append("wait")
        w.log.write_bytes(_START + b"\n")

    monkeypatch.setattr(window, "sleep", complete)
    w.wait_for_bridge(exiting=False)
    assert calls == ["wait", "attached"]
    _mark(w.folder, "exit.json", dict(returncode=0))
    monkeypatch.setattr(window, "managed_finish", lambda *a, **k: dict(reason="missing_zero"))
    with pytest.raises(ValueError, match="missing_zero"):
        w.wait_for_bridge(exiting=True)
    _mark(w.folder, "revoked.json", {})
    with pytest.raises(ValueError, match="station_window_interrupted"):
        w.wait_for_bridge(exiting=True)
    assert not (w.folder / "release-request.json").exists()


@pytest.mark.parametrize("purpose,dispatched", [
    ("observe", False), ("observe", True), ("transfer", False), ("declined", False)])
def test_expired_observation_only_allows_verified_empty_exit_after_no_send(
        station, monkeypatch, purpose, dispatched):
    w = station.window
    declined = purpose == "declined"
    attached = []
    if declined:
        purpose = "observe"
    w.original["purpose"] = w.request["purpose"] = purpose
    w.receiver.web = NS(started=True, should_exit=False)
    if purpose == "transfer":
        from threading import Event
        w.receiver.app = NS(session=NS(stop=Event(), perception=NS(status="就绪")))
    w.check_receiver = lambda: None
    exits = []

    def expired(*args):
        assert not declined
        raise ValueError("expired_frame")

    def wait(*, exiting):
        if not exiting:
            attached.append("no_camera")
            return
        assert not exits and (w.folder / "observation-failed.json").is_file()
        reason = fx._load(w.folder, "observation-failed.json")["reason"]
        assert reason == ("operator_confirmation_required" if declined else "expired_frame")
        _mark(w.folder, "exit.json", dict(w.bridge, keeper=w.original["keeper"], returncode=0,
              log_id=w.initial["log_id"], observed_ns=fx.time_ns()-20_000_000))

    def confirm(prompt, text):
        assert attached == ["no_camera"]
        if declined and text.startswith("OBSERVE "):
            raise ValueError("operator_confirmation_required")
        if text.startswith("EMPTY "):
            assert (w.folder / "exit.json").is_file()
            exits.append(text)

    def receipt(folder, filename):
        assert exits == ["EMPTY " + w.ref] and filename == "released.json"
        request = keeper._ready_to_release(folder, w.original, w.evidence(returning=True),
                                           fx._load(folder, "exit.json"))
        return dict(ref=w.ref, source=request["source"], absence=window.read_window_absence(),
                    direct_closed=window.digest(w.original["direct"]))

    if dispatched:
        _mark(station.run.adapter.trial.folder, "grasp-dispatch.json", dict(unknown=True))
    monkeypatch.setattr(w, "wait_for_bridge", wait)
    monkeypatch.setattr(console, "_agree", confirm)
    monkeypatch.setattr(console, "_host", expired)
    monkeypatch.setattr(window, "_wait_record", receipt)
    if purpose == "transfer" or dispatched:
        with pytest.raises(ValueError, match="expired_frame|cannot_confirm_no_send"):
            console._console(w, {})
        assert not w.released
    else:
        console._console(w, {})
        assert w.released and not station.calls and station.guard.phase == "hold"
        assert attached == ["no_camera"]
