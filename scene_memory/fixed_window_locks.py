"""Hold the original advisory role locks for one authorized fixed window.

Nothing is opened on import. The caller supplies the reviewed paths and owns
process launch and physical handback. Closing drops this object's descriptor
references without unlocking references still held by another process.
"""
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
from time import monotonic, time_ns

from .fixed_guard_locks import check_guard_lock_absence, check_guard_locks, require_unlocked_devices
from .fixed_ownership import (ARM_LOCK_FD, ARM_LOCK_SOURCE, BODY_LOCK_FD, _LOCK_ROW,
                              _device, _single_flock, _stat_device)
from .v6_log import _require


_PROC = Path("/proc")
_ORDER = ("body", "nav", "arm")
_BRIDGE_FDS = {"arm": ARM_LOCK_FD, "body": BODY_LOCK_FD}


class WindowLockConflict(ValueError):
    """A sampled body conflict with the other observed acquiring PIDs and inodes."""

    def __init__(self, readers):
        super().__init__("other_body_lock_readers")
        self.body_other_readers = readers


class UnreapedProcess(ValueError):
    """A zombie is never live. Its parent can still verify the exact wait status."""
    def __init__(self, pid, ticks):
        super().__init__("window_process_unconfirmed")
        self.generation = (pid, ticks)


def _clock():
    return sha256((_PROC / "sys/kernel/random/boot_id").read_bytes()).hexdigest()[:16]


def _process_ticks(pid):
    raw = (_PROC / str(pid) / "stat").read_bytes()
    prefix, sep, tail = raw.rpartition(b") ")
    fields = tail.split()
    _require(sep and prefix.startswith(f"{pid} (".encode()) and len(fields) >= 20
             and fields[0] not in (b"X", b"x") and fields[19].isdigit()
             and int(fields[19]) > 0, "window_process_unconfirmed")
    if fields[0] == b"Z":
        raise UnreapedProcess(pid, int(fields[19]))
    return int(fields[19])


def _process_identity(order):
    pid, ticks = order
    _require(_process_ticks(pid) == ticks, "window_process_changed")
    return dict(pid=pid, process_ticks=ticks)


def _review_paths(paths):
    _require(isinstance(paths, dict) and set(paths) == set(_ORDER)
             and all(isinstance(path, Path) and path.is_absolute() for path in paths.values()),
             "invalid_window_lock_paths")
    for role, path in paths.items():
        _require(path.name and path.parent.is_dir() and path.resolve() == path, "invalid_window_lock_paths")
        if path.exists():
            _stat_device(path.lstat(), role)
    return dict(paths)


def _open_lock(path, role, fcntl, cleanup):
    # Match append/create semantics without changing file contents. O_NONBLOCK
    # avoids a blocking open if a non-regular file appears before fstat.
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    original = os.open(path, flags, 0o600)
    try:
        device = _stat_device(os.fstat(original), role)
        _require(_stat_device(path.lstat(), role) == device, "window_lock_path_changed")
        # Leave both bridge destination slots free in any child FD mapping.
        fd = fcntl.fcntl(original, fcntl.F_DUPFD_CLOEXEC, max(_BRIDGE_FDS.values()) + 1)
        cleanup.callback(os.close, fd)
        return fd, device
    finally:
        os.close(original)


def _read_fds(paths, descriptors, pid, devices):
    process = _PROC / str(pid)
    records = {}
    for role, fd in descriptors.items():
        path_device = _stat_device(paths[role].lstat(), role)
        fd_device = _stat_device((process / "fd" / str(fd)).stat(), role)
        _require(path_device == fd_device == devices[role], "window_lock_path_or_fd_changed")
        records[role] = dict(fd=fd, path_device=path_device, fd_device=fd_device,
                             fdinfo=(process / "fdinfo" / str(fd)).read_text(encoding="ascii"))
    return records


def _bridge_check_nav(pid, nav):
    # A short-lived file may close between readdir and stat. Retry the entire
    # scan once on ENOENT. Never skip an unreadable entry or a matching inode.
    for attempt in range(2):
        try:
            for descriptor in (_PROC / str(pid) / "fd").iterdir():
                info = descriptor.stat()
                if stat.S_ISREG(info.st_mode):
                    _require(_stat_device(info, "nav") != nav, "bridge_has_nav_lock_fd")
            return
        except FileNotFoundError:
            if attempt:
                raise


def _other_readers(inventory, body):
    device, info = body["path_device"], body["fdinfo"]
    _single_flock((line[5:] for line in info.splitlines() if line.startswith("lock:")),
                  device, "body", "WRITE", fdinfo=True)
    matching = []
    for line in inventory.splitlines():
        row = _LOCK_ROW.fullmatch(line.strip())
        _require(row is not None, "body_lock_evidence_unavailable")
        waiter, kind, advisory, mode, pid, major, minor, inode, start, end = row.groups()
        identity = [int(major, 16), int(minor, 16), int(inode)]
        if identity == device and (waiter, kind, advisory, mode, start, end) == (
                None, "FLOCK", "ADVISORY", "READ", "0", "EOF"):
            matching.append([int(pid), *identity])
    return matching


def _review_inventory(inventory, keeper, bridge):
    try:
        return check_guard_locks(inventory, keeper=keeper, bridge=bridge, reserved=True)
    except ValueError as error:
        if str(error) == "body_lock_conflict":
            readers = _other_readers(inventory, keeper["body"])
            if readers:
                raise WindowLockConflict(readers) from error
        raise


def _valid_generation(value):
    return (isinstance(value, tuple) and len(value) == 2
            and all(type(k) is int and k > 0 for k in value))


def _read_window(paths, descriptors, devices, keeper, clock_id, bridge):
    _require(_valid_generation(keeper) and (bridge is None or (_valid_generation(bridge) and keeper[0] != bridge[0])),
             "invalid_window_bridge_identity")
    start = monotonic()

    def identities():
        _require(_clock() == clock_id, "window_clock_changed")
        return _process_identity(keeper), _process_identity(bridge) if bridge is not None else None

    def snapshot():
        keeper_fds = _read_fds(paths, descriptors, keeper[0], devices)
        bridge_fds = None
        if bridge is not None:
            bridge_fds = _read_fds(paths, _BRIDGE_FDS, bridge[0], devices)
            _bridge_check_nav(bridge[0], devices["nav"])
        inventory = (_PROC / "locks").read_text(encoding="ascii")
        return _review_inventory(inventory, keeper_fds, bridge_fds)

    try:
        keeper_identity, bridge_identity = identities()
        first, second = snapshot(), snapshot()
        _require(first == second and identities() == (keeper_identity, bridge_identity), "window_locks_changed")
    except (OSError, UnicodeError) as error:
        raise ValueError("window_lock_evidence_unavailable") from error
    return dict(second, keeper=keeper_identity, bridge=bridge_identity, body_other_readers=[],
                nav_absent_from_bridge=bridge is not None, clock_id=clock_id,
                started_s=start, sampled_s=monotonic(), observed_unix_ns=time_ns())


def _previous_devices(previous):
    _require(isinstance(previous, dict) and previous.get("source") == ARM_LOCK_SOURCE
             and previous.get("body_mode") == "WRITE"
             and previous.get("status") in ("keeper_observed", "shared_with_bridge")
             and isinstance(previous.get("clock_id"), str) and len(previous["clock_id"]) == 16
             and isinstance(previous.get("locks"), dict) and set(previous["locks"]) == set(_ORDER)
             and all(isinstance(row, dict) and _device(row.get("path_device"))
                     for row in previous["locks"].values()), "invalid_previous_window_observation")
    devices = {role: list(previous["locks"][role]["path_device"]) for role in _ORDER}
    _require(len({tuple(device) for device in devices.values()}) == len(_ORDER), "invalid_previous_window_observation")
    return devices


def read_window_locks(paths, *, keeper, keeper_fds, bridge=None):
    """Recheck an independent keeper using its prior complete verify record.

    `keeper_fds` is the complete previous observation, including the FD map,
    boot identity and file identities. Bare descriptor numbers cannot pin
    the earlier reservation. This reader acquires no lock or descriptor copy.
    """
    previous = keeper_fds
    devices = _previous_devices(previous)
    _require(_valid_generation(keeper) and previous.get("keeper") == dict(pid=keeper[0], process_ticks=keeper[1]),
             "window_keeper_changed")
    descriptors = previous.get("keeper_fds")
    _require(isinstance(descriptors, dict) and set(descriptors) == set(_ORDER)
             and all(type(fd) is int and fd > max(_BRIDGE_FDS.values()) for fd in descriptors.values())
             and len(set(descriptors.values())) == len(_ORDER), "invalid_window_keeper_fds")
    if bridge is not None and previous.get("bridge") is not None:
        _require(_valid_generation(bridge) and previous["bridge"] == dict(pid=bridge[0], process_ticks=bridge[1]),
                 "window_bridge_changed")
    current = _read_window(_review_paths(paths), descriptors, devices, keeper, previous["clock_id"], bridge)
    _require(current["locks"] == previous["locks"], "window_locks_changed")
    return current


def read_window_absence(paths, previous):
    """Re-read the same three inodes and check both kernel tables for no locks."""
    expected = _previous_devices(previous)
    paths = _review_paths(paths)
    start = monotonic()

    def devices():
        return {role: _stat_device(paths[role].lstat(), role) for role in _ORDER}

    try:
        _require(_clock() == previous["clock_id"], "window_clock_changed")
        for _ in range(2):
            _require(devices() == expected, "guard_lock_paths_changed")
            inventory = (_PROC / "locks").read_text(encoding="ascii")
            result = check_guard_lock_absence(inventory, previous=previous, paths=devices())
        _require(_clock() == previous["clock_id"], "window_clock_changed")
    except (OSError, UnicodeError) as error:
        raise ValueError("window_lock_evidence_unavailable") from error
    return dict(result, clock_id=previous["clock_id"], started_s=start,
                sampled_s=monotonic(), observed_unix_ns=time_ns())


def review_relocated_channels(paths, previous, retired):
    """Check both generations during retrospective review only. Never a live release."""
    prior = _previous_devices(previous)
    paths = _review_paths(paths)

    def sample():
        _require(_clock() == previous["clock_id"], "window_clock_changed")
        _require(retired.resolve() == retired and not os.path.lexists(retired),
                 "retired_channel_directory_present")
        current = {}
        for role, path in paths.items():
            info = path.lstat()
            _require(info.st_nlink == 1 and path.resolve() == path, "invalid_window_lock_paths")
            current[role] = _stat_device(info, role)
        _require(current["body"] == prior["body"], "guard_lock_paths_changed")
        return current

    current = sample()
    for _ in range(2):
        inventory = (_PROC / "locks").read_text(encoding="ascii")
        require_unlocked_devices(inventory, [*prior.values(), current["arm"], current["nav"]])
        _require(sample() == current, "guard_lock_paths_changed")
    return dict(status="retired_and_current_channels_idle", previous=prior, current=current,
                clock_id=previous["clock_id"])


class WindowLocks:
    """One keeper with mutually exclusive body, arm and navigation roles."""

    def __init__(self, paths, descriptors, devices, owner, clock_id, cleanup):
        self._paths = paths
        self._descriptors = descriptors
        self._devices = devices
        self._owner = owner
        self._clock_id = clock_id
        self._cleanup = cleanup

    @classmethod
    def acquire(cls, paths):
        """Acquire the supplied original role paths in the authorized caller.

        Take the body lock before either role as the original launcher does.
        All locks are nonblocking and a failed acquisition drops every local
        descriptor. The original launcher reopens FD 7/8, so a bridge consuming
        these descriptors must use an explicitly coordinated launch path.
        """
        _require(sys.platform == "linux", "window_flock_requires_linux")
        import fcntl

        paths = _review_paths(paths)
        owner = (os.getpid(), _process_ticks(os.getpid()))
        clock = _clock()
        with ExitStack() as cleanup:
            descriptors, devices = {}, {}
            for role in _ORDER:
                descriptors[role], devices[role] = _open_lock(paths[role], role, fcntl, cleanup)
            _require(len({tuple(device) for device in devices.values()}) == len(_ORDER),
                     "window_lock_paths_alias")
            for role in _ORDER:
                try:
                    fcntl.flock(descriptors[role], fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError(f"window_{role}_lock_busy") from error
            keeper = cls(paths, descriptors, devices, owner, clock, cleanup)
            keeper.verify()
            keeper._cleanup = cleanup.pop_all()
            return keeper

    def _open(self):
        _require(self._descriptors and self._owner[0] == os.getpid(), "window_lock_keeper_inactive")

    @property
    def closed(self):
        return not self._descriptors

    def pass_bridge_fds(self):
        """Return the arm and body source FDs for explicit child inheritance."""
        self.verify()
        return tuple(self._descriptors[role] for role in _BRIDGE_FDS)

    def verify(self, *, bridge=None):
        """Verify a pair of bracketed kernel observations on the same boot.

        Bridge PID and start ticks come from the caller's independent bridge
        checkpoint. The bridge may share arm/body only. Nav is inspected in the
        keeper and checked absent from the specified bridge; procfs cannot
        exclude unobserved copies of the same open description elsewhere.
        """
        self._open()
        return _read_window(self._paths, self._descriptors, self._devices, self._owner, self._clock_id, bridge)

    def close(self):
        """Drop the keeper's references. The caller controls when to hand back."""
        _require(not self._descriptors or self._owner[0] == os.getpid(), "window_lock_keeper_inactive")
        self._descriptors.clear()
        self._cleanup.close()
