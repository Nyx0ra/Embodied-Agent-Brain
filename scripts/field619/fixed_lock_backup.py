"""Keep a second reference to an explicitly reserved fixed-window lock set.

Only the authorized keeper launches this holder. The child has no transport,
controller, lock acquisition, unlock or subprocess operation. Its evidence
describes descriptor custody, never physical handback or resource release.
"""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from time import monotonic, sleep, time_ns

from scene_memory.fixed_guard_locks import check_guard_locks
from scene_memory.fixed_ownership import _stat_device
from scene_memory.fixed_window_locks import _clock, _previous_devices, _process_ticks
from scene_memory.v6_log import _matches, _require, digest


_ROOT = Path(__file__).resolve().parents[2]
_PROC = Path("/proc")
_ROLES = ("arm", "body", "nav")
_ORIGINAL = "lock-backup-original.json"
_READY = "lock-backup-ready.json"
_STOP = "lock-backup-close.json"
_ACK = "lock-backup-exit.json"
_HOLD = "lock-backup-hold.json"
_RELEASE = "release-request.json"
_LIMIT = 128 * 1024


def _private(folder, original):
    info = folder.lstat()
    _require(folder.is_absolute() and folder.resolve() == folder and stat.S_ISDIR(info.st_mode)
             and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.geteuid()
             and original.get("directory") == [info.st_dev, info.st_ino], "untrusted_lock_backup_directory")


def _load(folder, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    with os.fdopen(os.open(folder / name, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        linked = info.st_nlink == 1
        if info.st_nlink == 2:
            # The append-only record is visible once linked. Its private
            # staging name may still exist for one syscall.
            try:
                staged = (folder / f".{name}.pending").lstat()
                linked = os.path.samestat(info, staged)
            except FileNotFoundError:
                linked = os.fstat(stream.fileno()).st_nlink == 1
        _require(stat.S_ISREG(info.st_mode) and linked and info.st_uid == os.geteuid()
                 and not info.st_mode & 0o022 and 0 < info.st_size < _LIMIT, "untrusted_lock_backup_record")
        raw = stream.read(_LIMIT)
    _require(len(raw) == info.st_size, "incomplete_lock_backup_record")
    row = json.loads(raw)
    _require(isinstance(row, dict), "invalid_lock_backup_record")
    return row


def _mark(folder, name, row):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    encoded = json.dumps(row, sort_keys=True, allow_nan=False).encode()
    _require(len(encoded) < _LIMIT, "invalid_lock_backup_record")
    staged = folder / f".{name}.pending"
    fd = os.open(staged, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, folder / name, follow_symlinks=False)
    finally:
        staged.unlink()
    directory = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _identity(pid):
    _require(type(pid) is int and pid > 0, "invalid_lock_backup_identity")
    return dict(pid=pid, process_ticks=_process_ticks(pid))


def _generation(row):
    return (isinstance(row, dict) and set(row) == {"pid", "process_ticks"}
            and all(type(value) is int and value > 0 for value in row.values()))


def _expected(folder, original):
    devices = _previous_devices(original)
    fds = original.get("keeper_fds")
    _require(_generation(original.get("keeper")) and isinstance(original.get("ref"), str) and original["ref"]
             and isinstance(original.get("receiver"), list) and len(original["receiver"]) == 3
             and all(type(value) is int and value > 0 for value in original["receiver"])
             and isinstance(fds, dict) and set(fds) == set(_ROLES)
             and all(type(fd) is int and fd > 8 for fd in fds.values()) and len(set(fds.values())) == 3,
             "invalid_lock_backup_original")
    _private(folder, original)
    if "purpose" in original:
        direct = original["direct"]
        extra = (direct["stack_fd"], direct["port_fd"])
        _require(len(set((*fds.values(), *extra))) == 5 and all(type(n) is int and n > 8 for n in extra),
                 "direct_launch_reservation_unconfirmed")
    return devices


def _proof(original, identity):
    """Observe only the original role descriptors and their existing kernel rows."""
    _require(_generation(identity) and _clock() == original["clock_id"] and _identity(identity["pid"]) == identity,
             "lock_backup_process_changed")
    process = _PROC / str(identity["pid"])
    devices = _previous_devices(original)
    records = {}
    for role, fd in original["keeper_fds"].items():
        records[role] = dict(fd=fd, path_device=devices[role],
                             fd_device=_stat_device((process / "fd" / str(fd)).stat(), role),
                             fdinfo=(process / "fdinfo" / str(fd)).read_text(encoding="ascii"))
    inventory = (_PROC / "locks").read_text(encoding="ascii")
    actual = check_guard_locks(inventory, keeper=records, reserved=True)
    if "purpose" in original:
        from .fixed_launch import check_descriptors
        check_descriptors(original["direct"], identity["pid"], inventory)
    _require(actual["locks"] == original["locks"] and _identity(identity["pid"]) == identity,
             "lock_backup_descriptions_changed")
    return actual


def _parent_is_current(original):
    try:
        return _identity(original["keeper"]["pid"]) == original["keeper"]
    except (OSError, ValueError):
        return False


def _same_original(folder, original, checksum):
    _private(folder, original)
    _require(digest(original) == checksum and digest(_load(folder, _ORIGINAL)) == checksum,
             "different_lock_backup_original")


def _ready(folder, original, checksum):
    row = _load(folder, _READY)
    _require(_matches(row, status="backup_holding", original_sha256=checksum, ref=original["ref"],
                      keeper=original["keeper"], clock_id=original["clock_id"])
             and _generation(row.get("backup")) and row["backup"]["pid"] != original["keeper"]["pid"],
             "different_lock_backup_identity")
    return row["backup"]


def _active_parent(folder, original):
    _require(_parent_is_current(original) and not any(os.path.lexists(folder / name) for name in (_HOLD, _STOP, _ACK)),
             "lock_backup_interrupted")


def verify_backup(folder, original):
    """Read the same live backup generation for the active parent window."""
    _expected(folder, original)
    checksum = digest(original)
    _same_original(folder, original, checksum)
    _active_parent(folder, original)
    identity = _ready(folder, original, checksum)
    _proof(original, identity)
    _active_parent(folder, original)
    return identity


def _release_digest(folder, original):
    release = _load(folder, _RELEASE)
    _require(release.get("ref") == original["ref"], "different_lock_backup_handback")
    if "purpose" in original:
        peer = original["receiver"]
        _require(_process_ticks(peer[0]) == peer[2] and 0 <= monotonic() - release["issued_s"] < 2.5
                 and not any(os.path.lexists(folder / name) for name in
                             ("interrupted.json", "revoked.json", "stop.request", _HOLD)),
                 "withdrawn_lock_backup_handback")
    return digest(release)


class LockBackup:
    """The original keeper's handle to a distinct holder of the same three locks."""

    def __init__(self, folder, original, process):
        self._folder = folder
        self._original = original
        self._checksum = digest(original)
        self._process = process
        self._identity = None

    @classmethod
    def start(cls, folder, original):
        """Start once after acquisition and before admitting any action."""
        _require(sys.platform == "linux", "lock_backup_requires_linux")
        original = json.loads(json.dumps(original, allow_nan=False))
        _expected(folder, original)
        _require(original.get("purpose") in ("observe", "transfer")
                 and _identity(os.getpid()) == original["keeper"], "lock_backup_parent_changed")
        _proof(original, original["keeper"])
        _mark(folder, _ORIGINAL, original)
        process = subprocess.Popen([sys.executable, "-E", "-s", "-B", "-m", "scripts.field619.fixed_lock_backup",
                                    "--hold-inherited", str(folder), digest(original)],
                                   cwd=_ROOT, env={"LANG": "C.UTF-8"}, start_new_session=True, close_fds=True,
                                   pass_fds=(*original["keeper_fds"].values(), original["direct"]["stack_fd"],
                                             original["direct"]["port_fd"]),
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        backup = cls(folder, original, process)
        until = monotonic() + 3
        while not os.path.lexists(folder / _READY):
            _require(process.poll() is None and not os.path.lexists(folder / _HOLD) and monotonic() < until,
                     "lock_backup_start_unconfirmed")
            sleep(.02)
        backup.check()
        return backup

    def check(self):
        """Check child liveness and the retained lock descriptions without spawning."""
        _require(self._process.poll() is None, "lock_backup_exited")
        identity = verify_backup(self._folder, self._original)
        _require(identity["pid"] == self._process.pid and self._identity in (None, identity),
                 "different_lock_backup_identity")
        self._identity = identity
        return dict(identity)

    def close_after_handback(self):
        """Request child exit only after this keeper's explicit recorded handback."""
        original, folder = self._original, self._folder
        _require(_identity(os.getpid()) == original["keeper"], "lock_backup_parent_changed")
        identity = self.check()
        release = _release_digest(folder, original)
        request = dict(status="close_after_handback", backup=identity, keeper=original["keeper"], ref=original["ref"],
                       original_sha256=self._checksum, release_sha256=release)
        _mark(folder, _STOP, request)
        # Timeout is failure to confirm exit. Never terminate the child here.
        exit_code = self._process.wait(timeout=3)
        acknowledgement = _load(folder, _ACK)
        _require(exit_code == 0 and _matches(acknowledgement, status="backup_exit_authorized",
                 backup=identity, original_sha256=self._checksum, request_sha256=digest(request)),
                 "lock_backup_exit_unconfirmed")


def _close_request(folder, original, checksum, identity):
    try:
        request = _load(folder, _STOP)
    except FileNotFoundError:
        return False
    _same_original(folder, original, checksum)
    _require(_matches(request, status="close_after_handback", backup=identity, keeper=original["keeper"],
                      ref=original["ref"], original_sha256=checksum, release_sha256=_release_digest(folder, original))
             and _parent_is_current(original) and os.getppid() == original["keeper"]["pid"],
             "different_lock_backup_handback")
    _proof(original, identity)
    _proof(original, original["keeper"])
    _require(_parent_is_current(original) and os.getppid() == original["keeper"]["pid"], "lock_backup_parent_changed")
    _mark(folder, _ACK, dict(status="backup_exit_authorized", backup=identity, original_sha256=checksum,
                             request_sha256=digest(request), recorded_ns=time_ns()))
    return True


def _serve(folder, checksum, *, wait=sleep):
    inherited = False
    try:
        original = _load(folder, _ORIGINAL)
        _expected(folder, original)
        _same_original(folder, original, checksum)
        identity = _identity(os.getpid())
        _proof(original, identity)
        inherited = True
        _require(_parent_is_current(original) and os.getppid() == original["keeper"]["pid"],
                 "lock_backup_parent_changed")
        _mark(folder, _READY, dict(status="backup_holding", original_sha256=checksum, ref=original["ref"],
                                   keeper=original["keeper"], backup=identity, clock_id=original["clock_id"],
                                   recorded_ns=time_ns()))
        next_proof = monotonic() + .5
        while _parent_is_current(original) and os.getppid() == original["keeper"]["pid"]:
            if _close_request(folder, original, checksum, identity):
                return
            if monotonic() >= next_proof:
                _same_original(folder, original, checksum)
                _proof(original, identity)
                next_proof = monotonic() + .5
            wait(.05)
        raise ValueError("lock_backup_parent_changed")
    except Exception as error:
        if not inherited:
            # A malformed invocation has no proven custody and cannot leave
            # an unbounded holder behind. No parent can pass without READY.
            raise
        # In particular an orphan ignores all later close requests. Restore
        # authority only by explicit human takeover of the physical station.
        try:
            if original is not None:
                _private(folder, original)
                reason = str(error) if type(error) is ValueError and str(error).isidentifier() else type(error).__name__
                _mark(folder, _HOLD, dict(status="manual_safety_takeover_required", original_sha256=checksum,
                                          ref=original.get("ref"), backup_pid=os.getpid(), reason=reason,
                                          next_action="confirm_safe_takeover_in_person_and_keep_original_records",
                                          recorded_ns=time_ns()))
        except (OSError, ValueError):
            pass
        while True:
            wait(1)


def _audit_child(event, _):
    if event.startswith(("socket.", "ctypes.")) or event in (
            "subprocess.Popen", "os.fork", "os.forkpty", "os.posix_spawn", "os.exec", "os.spawn", "os.system",
            "os.kill", "os.killpg", "fcntl.flock", "fcntl.lockf"):
        raise PermissionError("operation outside lock backup custody")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--hold-inherited":
        raise SystemExit(2)
    sys.addaudithook(_audit_child)
    _serve(Path(sys.argv[2]), sys.argv[3])
