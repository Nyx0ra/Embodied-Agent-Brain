"""Managed bridge evidence with inert proc/endpoint readers and local log bytes."""
from copy import deepcopy
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from scene_memory import fixed_window_evidence as managed
from scene_memory.fixed_bridge import _START


KEEPER = (20, 400)
BRIDGE = (29, 500)
NS = 1_800_000_000_000_000_000
CLOCK = "c" * 16
REQUEST = dict(run_id="run", task_id="fixed", call_id="place", scene_version=2)


@pytest.fixture
def files(tmp_path, monkeypatch):
    log = tmp_path / "bridge.log"
    prefix = b"original setup\n" + _START + b"\n"
    log.write_bytes(prefix)
    os.utime(log, ns=(NS - 100_000, NS - 100_000))
    info = log.stat()
    native_finish = managed.native.finish_bridge
    log_id = [info.st_dev, info.st_ino]
    socket_id = [4, 5, 6]
    owner = dict(pid=BRIDGE[0], changed_stderr=False, bridge_ppid=KEEPER[0])
    foreground = dict(uid=info.st_uid, pgrp=20, session=11, tty_nr=0x8803, stdin_id=[1, 12])
    log_info = managed._log_info

    def posix_log_info(info, uid):
        # Windows stat does not expose a private POSIX permission mask.
        record = SimpleNamespace(**{k: getattr(info, k) for k in ("st_uid", "st_nlink", "st_dev", "st_ino")},
                                 st_mode=stat.S_IFMT(info.st_mode) | 0o600)
        return log_info(record, uid)

    def process(identity):
        assert identity in (dict(pid=20, process_ticks=400), dict(pid=29, process_ticks=500))
        return dict(foreground, ppid=owner["bridge_ppid"] if identity["pid"] == BRIDGE[0] else 1)

    def start(root, request, *, log_path):
        assert root == tmp_path and log_path == log
        return dict(managed.native._scope(request), source="bridge_stdout", pid=BRIDGE[0], bridge_id=socket_id,
                    log_id=log_id, offset=log.stat().st_size, start_ns=NS)

    def finish(root, request, window, *, log_path):
        assert root == tmp_path and request == REQUEST and log_path == log
        return dict(window, lines=[managed.native.ZERO, managed.native.EXIT],
                    end_ns=NS + 3_000_000, end_offset=log.stat().st_size)

    original = Path.stat

    def path_stat(path, *args, **kwargs):
        if path.parent.name == "fd":
            if path.name == "2" and owner["changed_stderr"]:
                return original(other, *args, **kwargs)
            return original(log, *args, **kwargs)
        return original(path, *args, **kwargs)

    other = tmp_path / "other.log"
    other.touch()
    monkeypatch.setattr(managed, "_process", process)
    monkeypatch.setattr(managed, "_clock", lambda: CLOCK)
    monkeypatch.setattr(managed, "_log_info", posix_log_info)
    monkeypatch.setattr(managed.native, "_owner", lambda _: owner["pid"])
    monkeypatch.setattr(managed.native, "_identity", lambda _: socket_id)
    monkeypatch.setattr(managed.native, "begin_bridge", start)
    monkeypatch.setattr(managed.native, "finish_bridge", finish)
    monkeypatch.setattr(Path, "stat", path_stat)
    return SimpleNamespace(root=tmp_path, log=log, prefix=prefix, log_id=log_id, owner=owner, finish=native_finish)


def _start(files, **kwargs):
    return managed.managed_start(files.root, REQUEST, log_path=files.log, keeper=KEEPER, bridge=BRIDGE, **kwargs)


@pytest.mark.parametrize("change,reason", [
    ("listener", "managed_bridge_changed"),
    ("terminal", "managed_bridge_parent_or_terminal_changed"),
    ("log", "managed_bridge_log_changed"),
    ("locks", "arm_lock_changed"),
    ("none", None),
])
def test_managed_sample_bracket_detects_change_before_return(files, monkeypatch, change, reason):
    calls = []
    begin, owner = managed.native.begin_bridge, managed.native._owner

    def start(*args, **kwargs):
        calls.append("begin")
        return begin(*args, **kwargs)

    def final_listener(path):
        calls.append("end")
        return owner(path)

    def sample():
        calls.append("sample")
        if change == "listener":
            files.owner["pid"] += 1
        elif change == "terminal":
            files.owner["bridge_ppid"] += 1
        elif change == "log":
            files.log.write_bytes(b"X" + files.prefix[1:])
            os.utime(files.log, ns=(NS - 100_000, NS - 100_000))
        elif change == "locks":
            raise ValueError("arm_lock_changed")

    monkeypatch.setattr(managed.native, "begin_bridge", start)
    monkeypatch.setattr(managed.native, "_owner", final_listener)
    assert _start(files, sample=sample).get("reason") == reason
    assert calls == (["begin", "sample"] if change in ("locks", "log") else ["begin", "sample", "end"])


@pytest.mark.parametrize("changed", [False, True])
def test_managed_last_veto_is_joined_before_log_and_foreground(files, monkeypatch, changed):
    calls = []
    owner, foreground = managed.native._owner, managed._foreground

    def listener(path):
        calls.append("listener")
        return owner(path)

    def foreground_check(*args):
        calls.append("foreground")
        return foreground(*args)

    def sample():
        calls.append("lock_sample")

        def finish():
            calls.append("veto_join")
            if changed:
                files.log.write_bytes(b"X" + files.prefix[1:])
                os.utime(files.log, ns=(NS - 100_000, NS - 100_000))

        return finish

    monkeypatch.setattr(managed.native, "_owner", listener)
    monkeypatch.setattr(managed, "_foreground", foreground_check)
    assert _start(files, sample=sample).get("reason") == ("managed_bridge_log_changed" if changed else None)
    assert calls == ["foreground", "lock_sample", "listener", "veto_join"] + ([] if changed else ["foreground"])


def _finish(files, window, *, raw=None, exit_changes=None):
    files.log.write_bytes(files.prefix + managed._EXIT if raw is None else raw)
    os.utime(files.log, ns=(NS + 1_000_000, NS + 1_000_000))
    exit_record = dict(pid=BRIDGE[0], process_ticks=BRIDGE[1], returncode=0, keeper=window["keeper"],
                       log_id=files.log_id, observed_ns=NS + 2_000_000)
    exit_record.update(exit_changes or {})
    return managed.managed_finish(files.root, REQUEST, window, log_path=files.log, exit_record=exit_record)


def test_standby_idle_and_transfer_require_distinct_complete_logs(files, monkeypatch):
    from scene_memory.fixed_trial import bridge_identity
    # The fixture PID may belong to a real kernel thread on Linux. Isolate
    # only procfs, so the real exit reader still verifies the log and socket.
    proc = files.root / "proc"
    monkeypatch.setattr(managed.native, "Path", lambda path: proc if path == "/proc" else Path(path))
    monkeypatch.setattr(managed.native, "finish_bridge", files.finish)
    monkeypatch.setattr(managed.native.time, "time_ns", lambda: NS + 3_000_000)
    prefix = b"setup\n" + managed.STANDBY_START + b"\n"

    def begin(action, data):
        files.log.write_bytes(data)
        os.utime(files.log, ns=(NS - 100_000, NS - 100_000))
        req = dict(REQUEST, action=action, call_id=action or "check")
        return managed.managed_start(files.root, req, log_path=files.log, keeper=KEEPER, bridge=BRIDGE)

    initial = begin(None, prefix)
    grasp = begin("grasp", prefix)
    place = begin("place", prefix + managed._HELD)
    assert bridge_identity(grasp) == bridge_identity(place) == bridge_identity(initial)
    assert initial["bridge_phase"] == grasp["bridge_phase"] == "idle"
    assert place["bridge_phase"] == "active"
    assert "reason" in begin("place", prefix)
    assert "reason" in begin("grasp", prefix + managed._HELD)
    assert "reason" in begin("place", prefix + managed._HELD * 2)

    def finish(window, delta):
        files.log.write_bytes(prefix + delta)
        os.utime(files.log, ns=(NS + 1_000_000, NS + 1_000_000))
        record = dict(pid=BRIDGE[0], process_ticks=BRIDGE[1], returncode=0, keeper=window["keeper"],
                      log_id=files.log_id, observed_ns=NS + 2_000_000)
        return managed.managed_finish(files.root, dict(window, action=window["call_id"]), window,
                                      log_path=files.log, exit_record=record)

    observe = dict(initial, purpose="observe")
    result = finish(observe, managed._IDLE_EXIT)
    assert "reason" not in result, result
    assert result["publication_started"] is False and managed.native.ZERO not in result["lines"]
    full = managed._CYCLE + managed._EXIT
    assert "reason" in finish(observe, full)
    for window in (dict(initial, purpose="transfer"), place):
        assert "reason" not in finish(window, full)
        for incomplete in (managed._IDLE_EXIT, managed._EXIT, managed._HELD + managed._EXIT, full + b"\n"):
            assert "reason" in finish(window, incomplete)
    (proc / str(BRIDGE[0])).mkdir(parents=True)
    assert finish(observe, managed._IDLE_EXIT)["reason"] == "bridge_process_present"
    assert finish(place, full)["reason"] == "bridge_process_present"


def test_managed_foreground_prefix_and_exact_wait_record(files):
    window = _start(files)
    assert window["source"] == "bridge_stdout" and window["managed"]
    assert window["keeper"] == {"pid": 20, "process_ticks": 400}
    assert window["process_ticks"] == 500 and window["clock_id"] == CLOCK
    release = _finish(files, window)
    assert release["lines"] == [managed.native.ZERO, managed.native.EXIT]
    assert release["exit_record"]["returncode"] == 0
    assert "control_returned" not in release


@pytest.mark.parametrize("failure,reason", [
    ("stderr", "managed_bridge_stdout_or_stderr_unconfirmed"),
    ("listener", "managed_bridge_changed"),
    ("parent", "managed_bridge_parent_or_terminal_changed"),
    ("prefix", "managed_bridge_log_changed"),
    ("extra", "managed_bridge_release_unconfirmed"),
    ("wait_status", "managed_bridge_wait_unconfirmed"),
    ("wait_timing", "managed_bridge_wait_unconfirmed"),
])
def test_conflicting_bridge_evidence_stays_closed(files, failure, reason):
    if failure in ("stderr", "listener", "parent"):
        files.owner.update(changed_stderr=failure == "stderr", pid=123 if failure == "listener" else BRIDGE[0])
        if failure == "parent":
            files.owner["bridge_ppid"] = 24
        result = _start(files)
    else:
        window = _start(files)
        prefix, delta, changes = files.prefix, managed._EXIT, {}
        if failure == "prefix":
            prefix = b"X" + prefix[1:]
        if failure == "extra":
            delta = b"unexpected\n" + delta
        if failure == "wait_status":
            changes["returncode"] = 1
        if failure == "wait_timing":
            changes["observed_ns"] = NS
        result = _finish(files, window, raw=prefix+delta, exit_changes=changes)
    assert result["reason"] == reason and "control_returned" not in result


def test_proc_reader_binds_pgrp_generation_and_stdin_to_controlling_terminal(tmp_path, monkeypatch):
    proc = tmp_path / str(BRIDGE[0])
    (proc / "fd").mkdir(parents=True)
    row = [b"S", b"20", b"20", b"11", b"34819", b"20", *([b"0"] * 13), b"500"]
    (proc / "stat").write_bytes(b"29 (name with ) spaces) " + b" ".join(row) + b"\n")
    original = Path.stat
    tty = SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=34819, st_dev=3, st_ino=5)
    monkeypatch.setattr(managed, "_PROC", tmp_path)
    monkeypatch.setattr(Path, "stat", lambda p, *args, **kw:
                        tty if p == proc / "fd" / "0" else original(p, *args, **kw))
    assert managed._process(managed._identity(BRIDGE)) == dict(
        uid=proc.stat().st_uid, ppid=20, pgrp=20, session=11, tty_nr=34819, stdin_id=[3, 5])
    tty.st_rdev = 34820
    with pytest.raises(ValueError, match="managed_foreground_unconfirmed"):
        managed._process(managed._identity(BRIDGE))


@pytest.fixture
def lock_sample():
    window = dict(pid=BRIDGE[0], process_ticks=BRIDGE[1], source="bridge_stdout", managed=True, clock_id=CLOCK,
                  keeper=dict(pid=KEEPER[0], process_ticks=KEEPER[1]))
    locks = {}
    for index, role in enumerate(("arm", "body", "nav")):
        device = [8, 20, 310 + index]
        locks[role] = dict(path_device=device, fd_device=device, global_lock=[20, *device], fd_lock=[20, *device])
    proof = dict(source="linux_proc_fdinfo", status="shared_with_bridge", keeper=window["keeper"],
                 bridge=dict(pid=BRIDGE[0], process_ticks=BRIDGE[1]), clock_id=CLOCK,
                 started_s=1.03, sampled_s=1.04, observed_unix_ns=NS+40_000_000,
                 keeper_fds={"arm": 9, "body": 10, "nav": 11}, locks=locks,
                 bridge_fds={"arm": 7, "body": 8}, body_other_readers=[], body_mode="WRITE", nav_absent_from_bridge=True)
    snapshot = dict(clock_id=CLOCK, started_s=1.02, sampled_s=1.05, observed_unix_ns=NS+50_000_000,
                    channels=dict(arm="exclusive", body="exclusive", nav="exclusive"), window_locks=proof)
    return window, snapshot


def test_both_window_phases_are_proof_of_held_locks_only(lock_sample):
    window, snapshot = lock_sample
    assert managed.validate_window_evidence(window, snapshot, returning=False) == snapshot["window_locks"]
    proof = snapshot["window_locks"]
    proof.update(status="keeper_observed", bridge=None, nav_absent_from_bridge=False)
    proof.pop("bridge_fds")
    result = managed.validate_window_evidence(window, snapshot, returning=True)
    assert result["status"] == "keeper_observed" and "control_returned" not in result


def test_only_confirmed_holder_can_explain_reserved_dashboard_and_no_other_conflict(lock_sample):
    window, sample = lock_sample
    proof = sample["window_locks"]
    window.update(reserved_locks=proof["locks"], reserved_fds=proof["keeper_fds"])
    state = dict(current=True, channels=sample["channels"], status="hold",
                 blockers=["body_reserved", "inconsistent_channel_locks"],
                 signals=dict(skill_socket="listening", arm_bridge="listening"))
    managed.confirm_reserved_dashboard(window, sample, state, returning=False)
    assert state["status"] == "hold"
    for blockers in ([], ["body_reserved"], ["interlock", *state["blockers"]]):
        with pytest.raises(ValueError, match="managed_window_ownership"):
            managed.confirm_reserved_dashboard(window, sample, dict(state, blockers=blockers), returning=False)
    proof["body_mode"] = "READ"
    with pytest.raises(ValueError, match="managed_window_ownership"):
        managed.confirm_reserved_dashboard(window, sample, state, returning=False)


@pytest.mark.parametrize("fault,reason", [
    ("absent_nav", "managed_window_ownership_unconfirmed"),
    ("bridge", "managed_bridge_lock_identity_changed"),
    ("keeper", "managed_window_ownership_unconfirmed"),
    ("alias", "managed_lock_paths_alias"),
    ("clock", "managed_window_lock_clock_mismatch"),
    ("early", "managed_window_lock_clock_mismatch"),
    ("long", "managed_window_lock_clock_mismatch"),
    ("after", "managed_window_lock_clock_mismatch"),
    ("live_return", "managed_bridge_still_owns_locks"),
])
def test_forged_historical_scope_does_not_prove_managed_custody(lock_sample, fault, reason):
    window, snapshot = lock_sample
    proof = snapshot["window_locks"]
    if fault == "absent_nav":
        snapshot["channels"]["nav"] = "not_observed"
    elif fault == "bridge":
        proof["bridge"]["process_ticks"] += 1
    elif fault == "keeper":
        proof["keeper"] = {"pid": KEEPER[0], "process_ticks": 401}
    elif fault == "alias":
        proof["locks"]["nav"] = deepcopy(proof["locks"]["body"])
    elif fault == "clock":
        proof["clock_id"] = "d" * 16
    elif fault == "early":
        proof.update(started_s=0.9, sampled_s=1.01)
    elif fault == "long":
        proof["started_s"] = 0.7
    elif fault == "after":
        proof["observed_unix_ns"] = snapshot["observed_unix_ns"] + 1
    with pytest.raises(ValueError, match=reason):
        managed.validate_window_evidence(window, snapshot, returning=fault == "live_return")
