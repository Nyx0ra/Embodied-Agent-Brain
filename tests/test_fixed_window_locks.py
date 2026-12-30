"""Use synthetic procfs or lock files in pytest's own temporary directory."""
from copy import deepcopy
import os
import subprocess
import sys

import pytest

from scene_memory import fixed_window_locks as window


@pytest.fixture
def samples():
    modes = {"body": "WRITE", "nav": "WRITE", "arm": "WRITE"}
    devices = {role: [8, 20, 310 + n] for n, role in enumerate(modes)}
    records, lines = {}, []
    for n, (role, mode) in enumerate(modes.items()):
        device = devices[role]
        lock = f"FLOCK ADVISORY {mode} 660 08:14:{device[2]} 0 EOF"
        records[role] = dict(fd=11 + n, path_device=device, fd_device=device,
                             fdinfo=f"ino:\t{device[2]}\nlock:\t1: {lock}\n")
        lines.append(f"{n + 3}: {lock}\n")
    bridge = {role: dict(records[role], fd=fd) for role, fd in window._BRIDGE_FDS.items()}
    return "".join(lines), records, bridge, devices


def test_matching_descriptions_accept_dead_flock_helper_as_diagnostic(samples):
    inventory, keeper, bridge, devices = samples
    proof = window._review_inventory(inventory, keeper, bridge)
    assert proof["status"] == "shared_with_bridge" and proof["bridge_fds"] == {"arm": 7, "body": 8}
    assert proof["locks"]["arm"]["global_lock"] == [660, *devices["arm"]]
    assert window._review_inventory(inventory, keeper, None)["status"] == "keeper_observed"


def test_second_shared_description_is_not_the_bridge_copy(samples):
    inventory, keeper, bridge, devices = samples
    inventory += f"31: FLOCK ADVISORY READ 704 08:14:{devices['body'][2]} 0 EOF\n"
    with pytest.raises(window.WindowLockConflict, match="other_body_lock_readers") as err:
        window._review_inventory(inventory, keeper, bridge)
    assert err.value.body_other_readers == [[704, *devices["body"]]]


def test_shared_body_even_without_a_competitor_is_not_a_reservation(samples):
    inventory, keeper, bridge, _ = samples
    for fds in (keeper, bridge):
        fds["body"]["fdinfo"] = fds["body"]["fdinfo"].replace("WRITE", "READ")
    with pytest.raises(ValueError, match="body_lock_conflict"):
        window._review_inventory(inventory.replace("WRITE", "READ", 1), keeper, bridge)


def test_reopened_arm_fd_with_correct_inode_stops(samples):
    inventory, keeper, bridge, devices = samples
    bridge["arm"]["fdinfo"] = f"ino:\t{devices['arm'][2]}\n"
    with pytest.raises(ValueError, match="arm_lock_unconfirmed"):
        window._review_inventory(inventory, keeper, bridge)


def test_uses_same_boot_and_process_start_ticks_at_both_edges(tmp_path, monkeypatch, samples):
    inventory, records, bridge, devices = samples
    paths = {role: tmp_path / f"{role}.lock" for role in records}
    owned = {role: data["fd"] for role, data in records.items()}
    owner = (os.getpid(), 43)
    bridge_identity = (91 if owner[0] != 91 else 92, 501)
    calls = []
    ticks = dict((owner, bridge_identity))
    fixture = window.WindowLocks(paths, owned, devices, owner, "c" * 16, None)

    def read(pid):
        calls.append(pid)
        return ticks[pid]

    def fds(paths, requested, pid, devices):
        assert requested == (owned if pid == owner[0] else {"arm": 7, "body": 8})
        return deepcopy(records if pid == owner[0] else bridge)

    (tmp_path / "locks").write_text(inventory, encoding="ascii")
    monkeypatch.setattr(window, "_PROC", tmp_path)
    monkeypatch.setattr(window, "_clock", lambda: "c" * 16)
    monkeypatch.setattr(window, "_process_ticks", read)
    monkeypatch.setattr(window, "_read_fds", fds)
    scans = []
    monkeypatch.setattr(window, "_bridge_check_nav", lambda pid, nav: scans.append((pid, nav)))
    result = fixture.verify(bridge=bridge_identity)
    assert calls == [owner[0], bridge_identity[0], owner[0], bridge_identity[0]]
    assert scans == [(bridge_identity[0], devices["nav"])] * 2
    assert result["keeper"] == dict(pid=owner[0], process_ticks=43)
    assert result["bridge"] == dict(pid=bridge_identity[0], process_ticks=501)
    assert result["nav_absent_from_bridge"] and not result["body_other_readers"]
    external = window.read_window_locks(paths, keeper=owner, keeper_fds=result, bridge=bridge_identity)
    assert external["locks"] == result["locks"] and external["bridge"] == result["bridge"]
    with pytest.raises(ValueError, match="invalid_previous_window_observation"):
        window.read_window_locks(paths, keeper=owner, keeper_fds=result["keeper_fds"], bridge=bridge_identity)
    with pytest.raises(ValueError, match="window_keeper_changed"):
        window.read_window_locks(paths, keeper=(owner[0], owner[1] + 1), keeper_fds=result)
    with pytest.raises(ValueError, match="window_bridge_changed"):
        window.read_window_locks(paths, keeper=owner, keeper_fds=result,
                                 bridge=(bridge_identity[0], bridge_identity[1] + 1))

    def changed_during_read(pid):
        calls.append(pid)
        return ticks[pid] + int(pid == bridge_identity[0] and calls.count(pid) == 2)

    calls.clear()
    monkeypatch.setattr(window, "_process_ticks", changed_during_read)
    with pytest.raises(ValueError, match="window_process_changed"):
        fixture.verify(bridge=bridge_identity)
    monkeypatch.setattr(window, "_clock", lambda: "d" * 16)
    with pytest.raises(ValueError, match="window_clock_changed"):
        fixture.verify()


def test_proc_stat_handles_parentheses_and_rejects_dead_generation(tmp_path, monkeypatch):
    process = tmp_path / "91"
    process.mkdir()
    row = process / "stat"
    monkeypatch.setattr(window, "_PROC", tmp_path)
    row.write_bytes(b"91 (some ) name) S " + b"0 " * 18 + b"731 0\n")
    assert window._process_ticks(91) == 731
    row.write_bytes(b"91 (some ) name) Z " + b"0 " * 18 + b"731 0\n")
    with pytest.raises(window.UnreapedProcess, match="window_process_unconfirmed") as error:
        window._process_ticks(91)
    assert error.value.generation == (91, 731)
    row.write_bytes(b"91 (some ) name) Z incomplete")
    with pytest.raises(ValueError, match="window_process_unconfirmed") as malformed:
        window._process_ticks(91)
    assert not isinstance(malformed.value, window.UnreapedProcess)


def test_bridge_nav_file_is_rejected_at_any_descriptor_number(tmp_path, monkeypatch):
    descriptors = tmp_path / "91" / "fd"
    descriptors.mkdir(parents=True)
    nav = descriptors / "35"
    nav.touch()
    monkeypatch.setattr(window, "_PROC", tmp_path)
    monkeypatch.setattr(os, "major", lambda _: 8, raising=False)
    monkeypatch.setattr(os, "minor", lambda _: 20, raising=False)
    device = [8, 20, nav.stat().st_ino]
    with pytest.raises(ValueError, match="bridge_has_nav_lock_fd"):
        window._bridge_check_nav(91, device)


def test_external_absence_reader_rejects_busy_or_replaced_paths(tmp_path, monkeypatch):
    paths = {role: tmp_path / f"{role}.lock" for role in ("body", "arm", "nav")}
    for path in paths.values():
        path.touch()
    monkeypatch.setattr(window, "_PROC", tmp_path)
    monkeypatch.setattr(window, "_clock", lambda: "c" * 16)
    monkeypatch.setattr(os, "major", lambda _: 8, raising=False)
    monkeypatch.setattr(os, "minor", lambda _: 20, raising=False)
    devices = {role: [8, 20, path.stat().st_ino] for role, path in paths.items()}
    previous = dict(source=window.ARM_LOCK_SOURCE, status="keeper_observed", clock_id="c" * 16, body_mode="WRITE",
                    locks={role: dict(path_device=device) for role, device in devices.items()})
    table = tmp_path / "locks"
    table.write_text(f"1: FLOCK ADVISORY WRITE 25 08:14:{devices['nav'][2]} 0 EOF\n", encoding="ascii")
    with pytest.raises(ValueError, match="guard_locks_busy"):
        window.read_window_absence(paths, previous)
    table.write_text("", encoding="ascii")
    checked = window.read_window_absence(paths, previous)
    assert checked["status"] == "absence_observed" and checked["paths"] == devices
    paths["arm"].rename(tmp_path / "original-arm")
    paths["arm"].touch()
    with pytest.raises(ValueError, match="guard_lock_paths_changed"):
        window.read_window_absence(paths, previous)


pytestmark_linux = pytest.mark.skipif(sys.platform != "linux", reason="temporary-file flock needs Linux procfs")


@pytestmark_linux
def test_temp_paths_share_arm_body_only_with_child_through_parent_close(tmp_path):
    import fcntl

    paths = {role: tmp_path / f"{role}.lock" for role in ("body", "arm", "nav")}
    keeper = window.WindowLocks.acquire(paths)
    arm_fd, body_fd = keeper.pass_bridge_fds()
    assert min(arm_fd, body_fd) > 8
    child = subprocess.Popen([sys.executable, "-B", "-c", """
import os, sys
for target, source in zip((7, 8), map(int, sys.argv[1:])):
    os.dup2(source, target)
    os.close(source)
print('ready', flush=True)
sys.stdin.buffer.read(1)
""", str(arm_fd), str(body_fd)], pass_fds=(arm_fd, body_fd),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    exclusive = fcntl.LOCK_EX | fcntl.LOCK_NB
    try:
        assert child.stdout.readline().strip() == "ready"
        generation = (child.pid, window._process_ticks(child.pid))
        result = keeper.verify(bridge=generation)
        assert result["status"] == "shared_with_bridge" and result["nav_absent_from_bridge"]
        owner = (result["keeper"]["pid"], result["keeper"]["process_ticks"])
        assert result["body_mode"] == "WRITE"
        with paths["body"].open("rb") as reader, pytest.raises(BlockingIOError):
            fcntl.flock(reader.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        assert window.read_window_locks(paths, keeper=owner, keeper_fds=result, bridge=generation)["locks"] == result["locks"]
        with pytest.raises(ValueError, match="window_process_changed"):
            keeper.verify(bridge=(child.pid, generation[1] + 1))
        keeper.close()
        with pytest.raises(ValueError, match="guard_locks_busy"):
            window.read_window_absence(paths, result)
        for role in ("arm", "body"):
            with paths[role].open("rb") as contender, pytest.raises(BlockingIOError):
                fcntl.flock(contender.fileno(), exclusive)
        with paths["nav"].open("rb") as contender:
            fcntl.flock(contender.fileno(), exclusive)
    finally:
        keeper.close()
        child.stdin.close()
        child.wait(timeout=10)
        child.stdout.close()
    for role in paths:
        with paths[role].open("rb") as contender:
            fcntl.flock(contender.fileno(), exclusive)
    assert window.read_window_absence(paths, result)["status"] == "absence_observed"


@pytestmark_linux
def test_failed_acquisition_drops_partial_locks_and_replacement_never_passes(tmp_path):
    import fcntl

    paths = {role: tmp_path / f"{role}.lock" for role in ("body", "arm", "nav")}
    exclusive = fcntl.LOCK_EX | fcntl.LOCK_NB
    with paths["arm"].open("xb+") as existing:
        fcntl.flock(existing.fileno(), exclusive)
        with pytest.raises(ValueError, match="window_arm_lock_busy"):
            window.WindowLocks.acquire(paths)
        for role in ("body", "nav"):
            with paths[role].open("rb") as probe:
                fcntl.flock(probe.fileno(), exclusive)
    keeper = window.WindowLocks.acquire(paths)
    try:
        paths["arm"].rename(tmp_path / "arm.original")
        paths["arm"].touch()
        with pytest.raises(ValueError, match="window_lock_path_or_fd_changed"):
            keeper.verify()
    finally:
        keeper.close()


def test_new_g1config_root_and_retired_channels_require_both_inventories(samples, tmp_path, monkeypatch):
    from scripts.field619 import read_status
    monkeypatch.delenv("G1_NAV_ROOT", raising=False)
    monkeypatch.delenv("G1_SESSION", raising=False)
    root = tmp_path / "g1config"
    retired = tmp_path / "RealWorldG1/.cache/carry"
    carry = read_status._carry_path(root)
    assert carry == root / ".carry"
    monkeypatch.setenv("G1_SESSION", str(retired))
    with pytest.raises(ValueError, match="unreviewed_channel_lock_root"):
        read_status._carry_path(root)
    carry.mkdir(parents=True)
    records, keeper, _, prior = samples
    previous = dict(window._review_inventory(records, keeper, None), clock_id="c"*16)
    current = dict(prior, arm=[8,20,401], nav=[8,20,402])
    paths = {k: (carry if k != "body" else tmp_path) / (k + ".lock") for k in current}
    for path in paths.values():
        path.touch()
    monkeypatch.setattr(window, "_stat_device", lambda info, role: current[role])
    monkeypatch.setattr(window, "_clock", lambda: "c"*16)
    monkeypatch.setattr(window, "_PROC", tmp_path)
    table = tmp_path / "locks"
    for ino in (310, 311, 312, 401, 402):
        table.write_text(f"3: FLOCK ADVISORY WRITE 660 08:14:{ino} 0 EOF\n", encoding="ascii")
        with pytest.raises(ValueError, match="guard_locks_busy"):
            window.review_relocated_channels(paths, previous, retired)
    table.write_text("", encoding="ascii")
    review = window.review_relocated_channels(paths, previous, retired)
    assert review["current"] == current and review["previous"] == prior
    assert review["status"] != "absence_observed"
    with pytest.raises(ValueError, match="guard_lock_paths_changed"):
        window.read_window_absence(paths, previous)
    retired.mkdir(parents=True)
    with pytest.raises(ValueError, match="retired_channel_directory_present"):
        window.review_relocated_channels(paths, previous, retired)
