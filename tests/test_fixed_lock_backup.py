"""Exercise backup decisions without a workstation, transport or robot."""
import os
import subprocess
import sys
from time import monotonic, sleep

import pytest

from scripts.field619 import fixed_lock_backup as backup


@pytest.fixture
def records(tmp_path, monkeypatch):
    parent = dict(pid=81, process_ticks=101)
    child = dict(pid=82, process_ticks=102)
    original = dict(ref="fixed-window", keeper=parent, clock_id="c" * 16)
    checksum = backup.digest(original)
    release = dict(ref="fixed-window", source="manual-safe-takeover")
    files = {backup._ORIGINAL: original, backup._RELEASE: release}
    snapshots = []

    def read(folder, name):
        if name not in files:
            raise FileNotFoundError(name)
        return files[name]

    def mark(folder, name, row):
        if name in files:
            raise FileExistsError(name)
        files[name] = row

    monkeypatch.setattr(backup, "_load", read)
    monkeypatch.setattr(backup, "_mark", mark)
    monkeypatch.setattr(backup, "_private", lambda *_: None)
    monkeypatch.setattr(backup, "_expected", lambda *_: None)
    monkeypatch.setattr(backup, "_identity", lambda _: child)
    monkeypatch.setattr(backup, "_proof", lambda original, identity: snapshots.append(identity))
    monkeypatch.setattr(backup.os, "getppid", lambda: parent["pid"])
    return tmp_path, original, child, checksum, release, files, snapshots


def _request(original, child, checksum, release):
    return dict(status="close_after_handback", backup=child, keeper=original["keeper"], ref=original["ref"],
                original_sha256=checksum, release_sha256=backup.digest(release))


def test_only_matching_live_parent_and_explicit_request_authorize_exit(records, monkeypatch):
    folder, original, child, checksum, release, files, snapshots = records
    monkeypatch.setattr(backup, "_parent_is_current", lambda _: True)
    assert not backup._close_request(folder, original, checksum, child)
    files[backup._STOP] = _request(original, child, checksum, release)
    assert backup._close_request(folder, original, checksum, child)
    ack = files[backup._ACK]
    assert ack["status"] == "backup_exit_authorized" and ack["request_sha256"] == backup.digest(files[backup._STOP])
    assert snapshots == [child, original["keeper"]]


@pytest.mark.parametrize("changed", ["parent", "release", "ref", "original", "backup"])
def test_changed_handoff_never_acknowledges_exit(records, monkeypatch, changed):
    folder, original, child, checksum, release, files, _ = records
    monkeypatch.setattr(backup, "_parent_is_current", lambda _: changed != "parent")
    request = files[backup._STOP] = _request(original, child, checksum, release)
    if changed in request:
        request[changed] = "other"
    elif changed == "release":
        files[backup._RELEASE] = dict(release, source="changed")
    elif changed == "original":
        files[backup._ORIGINAL] = dict(original, unrelated=True)
    with pytest.raises(ValueError, match="different_lock_backup_"):
        backup._close_request(folder, original, checksum, child)
    assert backup._ACK not in files


def test_parent_loss_latches_hold_and_ignores_later_matching_close(records, monkeypatch):
    folder, original, child, checksum, release, files, snapshots = records
    parent_was_alive = iter((True, False))
    monkeypatch.setattr(backup, "_parent_is_current", lambda _: next(parent_was_alive))

    def finite_wait(seconds):
        assert seconds == 1 and files[backup._HOLD]["status"] == "manual_safety_takeover_required"
        files[backup._STOP] = _request(original, child, checksum, release)
        if finite_wait.iterations:
            raise SystemExit(11)
        finite_wait.iterations += 1

    finite_wait.iterations = 0
    with pytest.raises(SystemExit, match="11"):
        backup._serve(folder, checksum, wait=finite_wait)
    assert backup._READY in files and backup._ACK not in files
    assert snapshots == [child]


@pytest.mark.parametrize("event", ["socket.__new__", "subprocess.Popen", "os.fork", "os.kill", "fcntl.flock"])
def test_child_audit_rejects_network_control_and_process_launch(event):
    with pytest.raises(PermissionError):
        backup._audit_child(event, ())


def test_invalid_launch_without_inherited_ownership_cannot_leave_a_waiting_process(records, monkeypatch):
    folder, _, _, checksum, _, files, _ = records
    monkeypatch.setattr(backup, "_proof", lambda *_: (_ for _ in ()).throw(ValueError("not_inherited")))
    with pytest.raises(ValueError, match="not_inherited"):
        backup._serve(folder, checksum, wait=lambda _: pytest.fail("no inherited custody"))
    assert backup._READY not in files and backup._HOLD not in files


@pytest.mark.skipif(sys.platform != "linux", reason="temporary descriptor inheritance requires Linux procfs")
def test_temporary_orphan_retains_nav_and_arm_after_real_parent_exit(tmp_path):
    import fcntl

    folder = tmp_path / "window"
    folder.mkdir(mode=0o700)
    parent_code = r"""
import os, subprocess, sys
from pathlib import Path
from time import monotonic, sleep
from scene_memory.fixed_window_locks import WindowLocks
from scripts.field619 import fixed_lock_backup as b

folder = Path(sys.argv[1])
paths = {name: folder.parent / (name + '.lock') for name in ('arm', 'body', 'nav')}
keeper = WindowLocks.acquire(paths)
info = folder.lstat()
original = dict(keeper.verify(), ref='temporary-test', directory=[info.st_dev, info.st_ino],
                receiver=[os.getpid(), max(os.geteuid(), 1), 1])
b._mark(folder, b._ORIGINAL, original)
child_code = '''
import sys
from pathlib import Path
from time import monotonic, sleep
from scripts.field619 import fixed_lock_backup as b
until = monotonic() + 5
def finite_wait(seconds):
    if monotonic() >= until:
        raise SystemExit(23)
    sleep(min(seconds, .025))
sys.addaudithook(b._audit_child)
b._serve(Path(sys.argv[1]), sys.argv[2], wait=finite_wait)
'''
# First require a complete exit handshake while the keeper is alive. Only
# the backup copy may disappear here. The original keeper must still block
# both shared and exclusive competitors when the acknowledgement arrives.
returned = folder / 'clean'
returned.mkdir(mode=0o700)
info = returned.lstat()
normal = dict(original, ref='temporary-return', directory=[info.st_dev, info.st_ino])
b._mark(returned, b._ORIGINAL, normal)
child = subprocess.Popen([sys.executable, '-E', '-s', '-B', '-c', child_code, str(returned), b.digest(normal)],
                         pass_fds=tuple(normal['keeper_fds'].values()), start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
handle = b.LockBackup(returned, normal, child)
until = monotonic() + 3
while not (returned / b._READY).exists() and monotonic() < until:
    sleep(.02)
handle.check()
b._mark(returned, b._RELEASE, dict(ref=normal['ref'], source='temporary-handback'))
handle.close_after_handback()
assert child.returncode == 0 and keeper.verify()['locks'] == normal['locks']
import fcntl
for path in paths.values():
    with path.open('rb') as attempt:
        try:
            fcntl.flock(attempt.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        raise AssertionError('premature release after backup exit')
child = subprocess.Popen([sys.executable, '-E', '-s', '-B', '-c', child_code, str(folder), b.digest(original)],
                         pass_fds=tuple(original['keeper_fds'].values()), start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
until = monotonic() + 3
while not (folder / b._READY).exists() and monotonic() < until:
    sleep(.02)
b.verify_backup(folder, original)
"""
    parent = subprocess.run([sys.executable, "-E", "-s", "-B", "-c", parent_code, str(folder)],
                            capture_output=True, text=True, timeout=6, cwd=backup._ROOT)
    assert parent.returncode == 0, parent.stderr
    until = monotonic() + 2
    while not (folder / backup._HOLD).is_file() and monotonic() < until:
        sleep(.02)
    original = backup._load(folder, backup._ORIGINAL)
    child = backup._load(folder, backup._READY)["backup"]
    release = dict(ref=original["ref"], source="manual-safe-takeover")
    backup._mark(folder, backup._RELEASE, release)
    backup._mark(folder, backup._STOP, _request(original, child, backup.digest(original), release))
    assert backup._load(folder, backup._HOLD)["status"] == "manual_safety_takeover_required"
    with pytest.raises(ValueError, match="lock_backup_interrupted"):
        backup.verify_backup(folder, original)
    sleep(.09)
    for role in ("arm", "body", "nav"):
        with (tmp_path / f"{role}.lock").open("rb") as contender, pytest.raises(BlockingIOError):
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (tmp_path / "body.lock").open("rb") as contender, pytest.raises(BlockingIOError):
        fcntl.flock(contender.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    assert not (folder / backup._ACK).exists()
    # The test-only child exits by its bounded wait. Production has no timer.
    until = monotonic() + 6
    with (tmp_path / "nav.lock").open("rb") as contender:
        while True:
            try:
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert monotonic() < until
                sleep(.05)
