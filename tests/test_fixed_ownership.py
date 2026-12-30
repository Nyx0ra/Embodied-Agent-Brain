"""Synthetic lock inventories and bridge state changes without any devices."""
from copy import deepcopy
import os
from pathlib import Path
from threading import Event

import pytest

from scene_memory import fixed_ownership as ownership
from scripts.field619 import fixed_session, read_status
from test_fixed_window_evidence import lock_sample


DEVICE = [8, 10, 719]
PID = 91
ACQUIRER = 82
LOCK = "FLOCK ADVISORY WRITE 82 08:0a:719 0 EOF"
FDINFO = f"pos:\t0\nflags:\t0100000\nmnt_id:\t3\nino:\t719\nlock:\t1: {LOCK}\n"
LOCKS = f"17: {LOCK}\n24: FLOCK ADVISORY READ 12 08:0b:719 0 EOF\n"
BODY_DEVICE = [8, 10, 720]
BODY_LOCK = "FLOCK ADVISORY READ 83 08:0a:720 0 EOF"
BODY_FDINFO = f"ino:\t720\nlock:\t1: {BODY_LOCK}\n"
BRIDGE_LOCKS = LOCKS + f"25: {BODY_LOCK}\n"


def _proof_row():
    return ownership.arm_lock_check(DEVICE, DEVICE, LOCKS, FDINFO)


def _body_proof_row():
    return ownership.body_lock_check(BODY_DEVICE, BODY_DEVICE, BRIDGE_LOCKS, BODY_FDINFO)


def test_fdinfo_proves_inherited_flock_even_when_acquisition_pid_is_not_bridge_pid():
    check = _proof_row()
    assert check["fd_lock"] == check["global_lock"] == [ACQUIRER, *DEVICE]
    assert check["global_lock"][0] != PID
    proof = dict(source=ownership.ARM_LOCK_SOURCE, fd=7, checks=[check, deepcopy(check)])
    assert ownership.arm_lock_verified(proof)
    assert not ownership.arm_lock_verified(dict(proof, fd=8))
    assert not ownership.arm_lock_verified(dict(proof, checks=[check]))
    proof["checks"][1]["fd_device"][2] += 1
    assert not ownership.arm_lock_verified(proof)


@pytest.mark.parametrize("fd_device, locks, fdinfo, reason", [
    ([8, 10, 725], LOCKS, FDINFO, "changed"),
    (DEVICE, LOCKS, FDINFO.replace("ino:\t719", "ino:\t708"), "changed"),
    (DEVICE, LOCKS, FDINFO.replace("ino:\t719\n", ""), "evidence_unavailable"),
    (DEVICE, LOCKS, FDINFO.split("lock:")[0], "unconfirmed"),
    (DEVICE, LOCKS, FDINFO.replace(LOCK, LOCK.replace(" 82 ", " 91 ")), "changed"),
    (DEVICE, LOCKS, FDINFO.replace(LOCK, LOCK.replace("08:0a", "08:0b")), "changed"),
    (DEVICE, LOCKS.replace("08:0a", "08:0c"), FDINFO, "unconfirmed"),
    (DEVICE, LOCKS.replace("WRITE", "READ"), FDINFO, "conflict"),
    (DEVICE, LOCKS.replace("WRITE", "READ"), FDINFO.replace("WRITE", "READ"), "conflict"),
    (DEVICE, LOCKS.replace("FLOCK ADVISORY WRITE", "POSIX ADVISORY WRITE"), FDINFO, "conflict"),
    (DEVICE, LOCKS.replace("0 EOF", "0 9"), FDINFO, "conflict"),
    (DEVICE, LOCKS + f"25: -> {LOCK}\n", FDINFO, "conflict"),
    (DEVICE, LOCKS + f"25: {LOCK}\n", FDINFO, "conflict"),
    (DEVICE, LOCKS.replace(" 82 ", " 0 "), FDINFO, "evidence_unavailable"),
    (DEVICE, LOCKS.replace(LOCK, "FLOCK corrupted"), FDINFO, "evidence_unavailable"),
])
def test_wrong_or_unprovable_lock_stops(fd_device, locks, fdinfo, reason):
    with pytest.raises(ValueError, match=f"arm_lock_{reason}"):
        ownership.arm_lock_check(DEVICE, fd_device, locks, fdinfo)


@pytest.mark.parametrize("fd_device, locks, fdinfo, reason", [
    (DEVICE, BRIDGE_LOCKS, BODY_FDINFO, "changed"),
    (BODY_DEVICE, BRIDGE_LOCKS, "ino:\t720\n", "unconfirmed"),
    (BODY_DEVICE, BRIDGE_LOCKS, BODY_FDINFO.replace(" 83 ", " 91 "), "changed"),
    (BODY_DEVICE, BRIDGE_LOCKS, BODY_FDINFO.replace("READ", "WRITE"), "conflict"),
    (BODY_DEVICE, BRIDGE_LOCKS + f"26: {BODY_LOCK.replace(' 83 ', ' 91 ')}\n", BODY_FDINFO, "conflict"),
    (BODY_DEVICE, BRIDGE_LOCKS + f"26: -> {BODY_LOCK}\n", BODY_FDINFO, "conflict"),
])
def test_body_requires_one_shared_holder_on_the_correct_fd(fd_device, locks, fdinfo, reason):
    with pytest.raises(ValueError, match=f"body_lock_{reason}"):
        ownership.body_lock_check(BODY_DEVICE, fd_device, locks, fdinfo)


def test_body_proof_requires_two_equal_read_checks_and_the_body_fd():
    check = _body_proof_row()
    assert check["fd_lock"] == [83, *BODY_DEVICE]
    proof = dict(source=ownership.ARM_LOCK_SOURCE, fd=8, mode="READ", checks=[check, deepcopy(check)])
    assert ownership.body_lock_verified(proof)
    assert not ownership.body_lock_verified(dict(proof, fd=7))
    assert not ownership.body_lock_verified(dict(proof, mode="WRITE"))
    assert not ownership.body_lock_verified(dict(proof, checks=[check]))
    proof["checks"][1]["fd_lock"][0] = 84
    assert not ownership.body_lock_verified(proof)


def test_reader_only_opens_kernel_inventories_and_checks_both_file_identities(tmp_path, monkeypatch):
    path = tmp_path / "arm.lock"
    path.touch()
    proc = tmp_path / "proc"
    process = proc / str(PID)
    (process / "fd").mkdir(parents=True)
    (process / "fdinfo").mkdir()
    fd = process / "fd" / "7"
    os.link(path, fd)
    fdinfo = process / "fdinfo" / "7"
    locks = proc / "locks"
    inode = str(path.stat().st_ino)
    fdinfo.write_text(FDINFO.replace("719", inode), encoding="ascii")
    locks.write_text(LOCKS.replace("719", inode), encoding="ascii")
    monkeypatch.setattr(ownership, "_PROC", proc)
    monkeypatch.setattr(os, "major", lambda _: 8, raising=False)
    monkeypatch.setattr(os, "minor", lambda _: 10, raising=False)
    original_open = Path.open

    def read_only(target, mode="r", *args, **kwargs):
        assert target in (fdinfo, locks) and mode == "r"
        return original_open(target, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only)
    assert ownership.read_arm_lock(path, PID)["fd_lock"] == [ACQUIRER, 8, 10, int(inode)]

    def replace_path(target, mode="r", *args, **kwargs):
        if target == locks:
            path.rename(path.with_suffix(".original"))
        return read_only(target, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", replace_path)
    with pytest.raises(ValueError, match="arm_lock_evidence_unavailable"):
        ownership.read_arm_lock(path, PID)


def test_reads_both_bridge_descriptors_with_one_global_inventory(tmp_path, monkeypatch):
    arm, body = tmp_path / "arm.lock", tmp_path / "body.lock"
    arm.touch()
    body.touch()
    proc = tmp_path / "proc"
    process = proc / str(PID)
    (process / "fd").mkdir(parents=True)
    (process / "fdinfo").mkdir()
    arm_fd, body_fd = process / "fd" / "7", process / "fd" / "8"
    os.link(arm, arm_fd)
    os.link(body, body_fd)
    arm_info, body_info = process / "fdinfo" / "7", process / "fdinfo" / "8"
    arm_inode, body_inode = arm.stat().st_ino, body.stat().st_ino
    arm_info.write_text(FDINFO.replace("719", str(arm_inode)), encoding="ascii")
    body_info.write_text(BODY_FDINFO.replace("720", str(body_inode)), encoding="ascii")
    inventory = proc / "locks"
    inventory.write_text(f"17: {LOCK.replace('719', str(arm_inode))}\n"
                         f"25: {BODY_LOCK.replace('720', str(body_inode))}\n", encoding="ascii")
    monkeypatch.setattr(ownership, "_PROC", proc)
    monkeypatch.setattr(ownership, "BODY_LOCK_PATH", body)
    monkeypatch.setattr(os, "major", lambda _: 8, raising=False)
    monkeypatch.setattr(os, "minor", lambda _: 10, raising=False)
    opened = []
    original_open = Path.open

    def read_only(path, mode="r", *args, **kwargs):
        assert path in (arm_info, body_info, inventory) and mode == "r"
        opened.append(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only)
    arm_check, body_check = ownership.read_bridge_locks(arm, PID)
    assert arm_check["fd_lock"] == [ACQUIRER, 8, 10, arm_inode]
    assert body_check["fd_lock"] == [83, 8, 10, body_inode]
    assert opened == [arm_info, body_info, inventory]
    assert ownership.read_body_lock(body, PID) == body_check


@pytest.fixture
def controlled_bridge(monkeypatch, tmp_path):
    monkeypatch.delenv("G1_NAV_ROOT", raising=False)
    window = dict(source="bridge_tmux", pid=PID, bridge_id=[1, 300, 12345], log_id=[25, 4],
                  process_ticks=329, pane=dict(tty="/dev/pts/4"))
    channels = dict(arm="exclusive", body="shared", nav="not_observed", handoff_session=False,
                    interlock=False, field_pending=False)
    calls = []
    changes = {}

    def read(key, value):
        calls.append(key)
        return changes.get((key, calls.count(key)), value)

    def read_locks(path, pid):
        assert path == tmp_path / "robot" / "g1config" / ".carry" / "arm.lock" and pid == PID
        return read("locks", (_proof_row(), _body_proof_row()))

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(fixed_session, "_identity", lambda socket: read("socket", window["bridge_id"]))
    monkeypatch.setattr(fixed_session, "_owner", lambda socket: read("pid", PID))
    monkeypatch.setattr(fixed_session, "_foreground", lambda pid, tty: read("foreground", ([25, 4], 329)))
    monkeypatch.setattr(fixed_session, "_channels", lambda root: read("channels", channels))
    monkeypatch.setattr(fixed_session, "workstation_clock_id", lambda: read("clock", "c" * 16))
    monkeypatch.setattr(fixed_session, "read_bridge_locks", read_locks)
    return window, changes, calls


def test_recheck_brackets_locks_with_original_bridge_and_checks_local_conflicts(controlled_bridge):
    window, _, calls = controlled_bridge
    result = fixed_session.current_ownership(window)
    assert result["arm_owner_pid"] == PID and result["process_ticks"] == 329
    assert ownership.arm_lock_verified(result["arm_lock"])
    assert ownership.body_lock_verified(result["body_lock"])
    assert calls == ["clock", "socket", "pid", "foreground", "socket", "locks", "channels", "channels",
                     "locks", "socket", "pid", "foreground", "socket", "clock"]


@pytest.mark.parametrize("handoff_appears", [False, True])
def test_managed_ownership_reuses_bracketed_keeper_proof(controlled_bridge, lock_sample, monkeypatch, handoff_appears):
    window, _, calls = controlled_bridge
    scope, snapshot = lock_sample
    window.update(scope, exclusion_ref="reserved")
    proof = snapshot["window_locks"]
    ticks = iter([snapshot["started_s"], snapshot["sampled_s"]])
    monkeypatch.setattr(fixed_session, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(fixed_session, "time_ns", lambda: snapshot["observed_unix_ns"])
    veto_started = (Event(), Event())
    listener_started = (Event(), Event())

    def vetoes(root, carry):
        assert carry == root / ".carry"
        calls.append("vetoes")
        edge = calls.count("vetoes") - 1
        veto_started[edge].set()
        assert listener_started[edge].wait(2)
        return dict(handoff_session=handoff_appears and edge == 1,
                    interlock=False, field_pending=False)

    class Managed:
        ref = "reserved"

        def confirm(self, initial, *, sample):
            assert initial is window
            assert veto_started[0].wait(2)
            calls.append("begin")
            listener_started[0].set()
            finish = sample()
            assert veto_started[1].wait(2)
            calls.append("end")
            listener_started[1].set()
            finish()

        def evidence(self, *, returning):
            assert not returning
            calls.append("keeper")
            return proof

    monkeypatch.setattr(fixed_session, "_channel_vetoes", vetoes)
    if handoff_appears:
        with pytest.raises(ValueError, match="channels_changed_during_ownership"):
            fixed_session.current_ownership(window, managed=Managed())
        assert calls == ["clock", "vetoes", "begin", "keeper", "vetoes", "end"]
        return
    result = fixed_session.current_ownership(window, managed=Managed())
    assert calls == ["clock", "vetoes", "begin", "keeper", "vetoes", "end", "clock"]
    assert result["window_locks"] == proof
    assert result["arm_lock"]["checks"] == [proof["locks"]["arm"]] * 2
    assert result["body_lock"]["checks"] == [proof["locks"]["body"]] * 2
    assert ownership.body_lock_verified(result["body_lock"], reserved=True)


@pytest.mark.parametrize("key, step, changed, reason", [
    ("pid", 2, 92, "bridge_changed"),
    ("socket", 4, [1, 300, 12346], "bridge_changed"),
    ("foreground", 2, ([25, 4], 330), "bridge_changed"),
    ("foreground", 2, ([25, 5], 329), "bridge_changed"),
    ("clock", 2, "a" * 16, "bridge_changed"),
    ("channels", 2, dict(arm="exclusive", field_pending=True), "channels_changed_during_ownership"),
    ("locks", 2, (dict(_proof_row(), global_lock=[84, *DEVICE]), _body_proof_row()), "arm_lock_changed"),
    ("locks", 2, (_proof_row(), dict(_body_proof_row(), global_lock=[84, *BODY_DEVICE])), "body_lock_changed"),
])
def test_change_after_first_sample_never_returns_ownership(controlled_bridge, key, step, changed, reason):
    window, changes, _ = controlled_bridge
    changes[key, step] = changed
    with pytest.raises(ValueError, match=reason):
        fixed_session.current_ownership(window)


@pytest.mark.parametrize("field, value", [("nav", "shared"), ("body", "unknown"), ("interlock", True),
                                            ("handoff_session", None), ("field_pending", True)])
def test_stable_conflict_or_unknown_still_blocks(controlled_bridge, field, value):
    window, changes, _ = controlled_bridge
    channels = dict(arm="exclusive", body="shared", nav="not_observed", handoff_session=False,
                    interlock=False, field_pending=False)
    channels[field] = value
    changes["channels", 1] = changes["channels", 2] = channels
    with pytest.raises(ValueError, match="channel_ownership_unconfirmed"):
        fixed_session.current_ownership(window)


def test_stdout_without_foreground_start_time_is_historical_only(controlled_bridge):
    window, _, calls = controlled_bridge
    with pytest.raises(ValueError, match="bridge_ownership_unconfirmed"):
        fixed_session.current_ownership(dict(window, source="bridge_stdout", process_ticks=None))
    assert not calls


def test_another_shared_body_holder_or_unreviewed_navigation_root_stops(tmp_path, monkeypatch):
    body = tmp_path / "body.lock"
    body.touch()
    monkeypatch.setattr(os, "major", lambda _: 8, raising=False)
    monkeypatch.setattr(os, "minor", lambda _: 10, raising=False)
    one = f"1: FLOCK ADVISORY READ 81 08:0a:{body.stat().st_ino} 0 EOF\n"
    assert read_status._lock_mode(body, one) == "shared"
    assert read_status._lock_mode(body, one + one.replace(" 81 ", " 95 ")) == "unknown"
    assert read_status._lock_mode(body, one + one.replace("FLOCK", "-> FLOCK")) == "unknown"
    monkeypatch.setenv("G1_NAV_ROOT", str(tmp_path / "another"))
    with pytest.raises(ValueError, match="unreviewed_navigation_lock_root"):
        read_status._carry_path(tmp_path / "g1config")
