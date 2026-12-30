"""Read-only Linux evidence for the foreground bridge's inherited flocks."""
import os
from pathlib import Path
import re
import stat

from .v6_log import _matches, _require


ARM_LOCK_FD = 7
BODY_LOCK_FD = 8
BODY_LOCK_PATH = Path("/tmp/psi0-sonic-collect.lock")
ARM_LOCK_SOURCE = "linux_proc_fdinfo"
_PROC = Path("/proc")
_LOCK_ROW = re.compile(
    r"[0-9]+:\s+(?:(->)\s+)?(\S+)\s+(\S+)\s+(\S+)\s+(-?[0-9]+)\s+"
    r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9]+)\s+([0-9]+)\s+([0-9]+|EOF)"
)


def _single_flock(lines, device, kind, mode, *, fdinfo=False):
    matches = []
    for line in lines:
        row = _LOCK_ROW.fullmatch(line.strip())
        _require(row is not None, f"{kind}_lock_evidence_unavailable")
        waiter, lock_type, advisory, held_mode, pid, major, minor, inode, start, end = row.groups()
        identity = [int(major, 16), int(minor, 16), int(inode)]
        if identity != device:
            _require(not fdinfo, f"{kind}_lock_changed")
            continue
        _require((waiter, lock_type, advisory, held_mode, start, end) == (None, "FLOCK", "ADVISORY", mode, "0", "EOF"),
                 f"{kind}_lock_conflict")
        _require(int(pid) > 0, f"{kind}_lock_evidence_unavailable")
        matches.append([int(pid), *identity])
    _require(matches, f"{kind}_lock_unconfirmed")
    _require(len(matches) == 1, f"{kind}_lock_conflict")
    return matches[0]


def _lock_check(device, fd_device, locks, fdinfo, *, kind, mode):
    """Compare one path/FD stat pair and both lock inventories.

    fdinfo only lists locks on that FD's open file description. The kernel's
    acquisition PID can be that of the flock helper that already exited.
    """
    _require(_device(device) and _device(fd_device), f"{kind}_lock_evidence_unavailable")
    _require(device == fd_device, f"{kind}_lock_changed")
    fields = [line[4:].strip() for line in fdinfo.splitlines() if line.startswith("ino:")]
    _require(len(fields) == 1 and re.fullmatch(r"[0-9]+", fields[0]), f"{kind}_lock_evidence_unavailable")
    _require(int(fields[0]) == device[2], f"{kind}_lock_changed")
    fd_lines = (line[5:] for line in fdinfo.splitlines() if line.startswith("lock:"))
    fd_lock = _single_flock(fd_lines, device, kind, mode, fdinfo=True)
    global_lock = _single_flock(locks.splitlines(), device, kind, mode)
    _require(global_lock == fd_lock, f"{kind}_lock_changed")
    return dict(path_device=device, fd_device=fd_device, global_lock=global_lock, fd_lock=fd_lock)


def arm_lock_check(device, fd_device, locks, fdinfo):
    """Require the exclusive arm lock on the corresponding open description."""
    return _lock_check(device, fd_device, locks, fdinfo, kind="arm", mode="WRITE")


def body_lock_check(device, fd_device, locks, fdinfo):
    """Require one shared body lock and its presence on the bridge's FD."""
    return _lock_check(device, fd_device, locks, fdinfo, kind="body", mode="READ")


def reserved_body_check(device, fd_device, locks, fdinfo):
    """The standalone fixed station must exclude even another shared reader."""
    return _lock_check(device, fd_device, locks, fdinfo, kind="body", mode="WRITE")


def _device(identity):
    return (type(identity) is list and len(identity) == 3
            and all(type(n) is int for n in identity) and min(identity[:2]) >= 0 and identity[2] > 0)


def _stat_device(info, kind):
    _require(stat.S_ISREG(info.st_mode), f"{kind}_lock_evidence_unavailable")
    return [os.major(info.st_dev), os.minor(info.st_dev), info.st_ino]


def _read_locks(bridge_pid, resources):
    _require(type(bridge_pid) is int and bridge_pid > 0, "bridge_ownership_unconfirmed")
    process = _PROC / str(bridge_pid)

    def devices(path, number, kind):
        try:
            fd = process / "fd" / str(number)
            return _stat_device(path.lstat(), kind), _stat_device(fd.stat(), kind)
        except OSError as error:
            raise ValueError(f"{kind}_lock_evidence_unavailable") from error

    before = [devices(path, number, kind) for path, number, kind, _ in resources]
    descriptions = []
    for _, number, kind, _ in resources:
        try:
            descriptions.append((process / "fdinfo" / str(number)).read_text(encoding="ascii"))
        except (OSError, UnicodeError) as error:
            raise ValueError(f"{kind}_lock_evidence_unavailable") from error
    try:
        locks = (_PROC / "locks").read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        kind = resources[0][2] if len(resources) == 1 else "bridge"
        raise ValueError(f"{kind}_lock_evidence_unavailable") from error
    result = []
    for (path, number, kind, check), identity, info in zip(resources, before, descriptions):
        _require(devices(path, number, kind) == identity, f"{kind}_lock_changed")
        result.append(check(*identity, locks, info))
    return tuple(result)


def read_arm_lock(path, bridge_pid):
    """Stat the arm path and FD 7. Open only the kernel text inventories."""
    return _read_locks(bridge_pid, ((path, ARM_LOCK_FD, "arm", arm_lock_check),))[0]


def read_body_lock(path, bridge_pid):
    """Stat the body path and FD 8. Open only the kernel text inventories."""
    return _read_locks(bridge_pid, ((path, BODY_LOCK_FD, "body", body_lock_check),))[0]


def read_bridge_locks(arm_path, bridge_pid, *, reserved=False):
    """Use one global kernel inventory for both FD checks on the same process."""
    return _read_locks(bridge_pid, ((arm_path, ARM_LOCK_FD, "arm", arm_lock_check),
                                   (BODY_LOCK_PATH, BODY_LOCK_FD, "body",
                                    reserved_body_check if reserved else body_lock_check)))


def _lock_verified(record, **scope):
    if not _matches(record, source=ARM_LOCK_SOURCE, **scope):
        return False
    checks = record.get("checks")
    if type(checks) is not list or len(checks) != 2:
        return False
    for check in checks:
        if not isinstance(check, dict):
            return False
        path, fd = check.get("path_device"), check.get("fd_device")
        proc_lock, fd_lock = check.get("global_lock"), check.get("fd_lock")
        if not (_device(path) and _device(fd) and path == fd and all(
            type(row) is list and len(row) == 4 and type(row[0]) is int and row[0] > 0
            and _device(row[1:]) and row[1:] == path for row in (proc_lock, fd_lock)
        ) and proc_lock == fd_lock):
            return False
    return checks[0] == checks[1]


def arm_lock_verified(record):
    """Check the retained normalized before/after arm proof, including older records."""
    return _lock_verified(record, fd=ARM_LOCK_FD)


def body_lock_verified(record, *, reserved=False):
    """Require the expected body mode at both edges, never accept either one."""
    return _lock_verified(record, fd=BODY_LOCK_FD, mode="WRITE" if reserved else "READ")
