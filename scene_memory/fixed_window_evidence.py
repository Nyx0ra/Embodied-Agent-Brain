"""Read and verify a managed bridge's foreground and retained lock evidence."""
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
from subprocess import SubprocessError

from . import field_cup_return as native
from .desk_placement import _number
from .fixed_ownership import ARM_LOCK_FD, ARM_LOCK_SOURCE, BODY_LOCK_FD, _device
from .fixed_window_locks import _clock
from .topagent_effect import _external
from .v6_log import _matches, _require


_PROC = Path("/proc")
_ROLES = {"arm", "body", "nav"}
_BRIDGE_FDS = {"arm": ARM_LOCK_FD, "body": BODY_LOCK_FD}
_EXIT = (native.ZERO + "\n" + native.EXIT + "\n").encode()
STANDBY_START = "手臂控制桥正在前台运行。待机由原厂控制，执行时平滑接管。站稳并放好物品后按 Ctrl+C 退出。".encode()
_HELD = "双臂桥 平滑接管中\n双臂桥 已发权重 1，动作或保持中\n".encode()
_CYCLE = _HELD + "双臂桥 平滑交还中\n双臂桥 已发权重 0，原厂控制\n".encode()
_IDLE_EXIT = ("未启动控制发布。\n" + native.EXIT + "\n").encode()
_MAX_LOG = 1_000_000


def _positive(value):
    return type(value) is int and value > 0


def _identity(identity):
    _require(type(identity) is tuple and len(identity) == 2 and all(map(_positive, identity)),
             "managed_process_identity_required")
    return dict(pid=identity[0], process_ticks=identity[1])


def _process(identity):
    """Read a proc generation and stdin identity without opening a terminal."""
    pid = identity["pid"]
    proc = _PROC / str(pid)
    prefix, sep, tail = (proc / "stat").read_bytes().rpartition(b") ")
    fields = tail.split()
    _require(sep and prefix.startswith(f"{pid} (".encode()) and len(fields) >= 20
             and fields[0] not in (b"Z", b"X", b"x") and fields[19].isdigit()
             and int(fields[19]) == identity["process_ticks"], "managed_process_changed")
    ppid, pgrp, session, tty_nr, tpgid = map(int, fields[1:6])
    tty = (proc / "fd" / "0").stat()
    _require(stat.S_ISCHR(tty.st_mode) and tty_nr > 0 and tty.st_rdev == tty_nr
             and pgrp > 0 and session > 0 and pgrp == tpgid, "managed_foreground_unconfirmed")
    return dict(uid=proc.stat().st_uid, ppid=ppid, pgrp=pgrp, session=session, tty_nr=tty_nr,
                stdin_id=[tty.st_dev, tty.st_ino])


def _log_path(log_path):
    path = Path(log_path)
    _require(path.is_absolute() and path.resolve(strict=True) == path,
             "managed_bridge_log_changed")
    return path


def _log_info(info, owner):
    _require(info.st_uid == owner and not (info.st_mode & 0o022), "managed_bridge_log_not_private")
    return native._log_id(info)


def _foreground(keeper, bridge, path):
    foreground = _process(keeper)
    foreground.pop("ppid")
    _require(_matches(_process(bridge), ppid=keeper["pid"], **foreground),
             "managed_bridge_parent_or_terminal_changed")
    info = path.lstat()
    log_id = _log_info(info, foreground["uid"])
    fds = _PROC / str(bridge["pid"]) / "fd"
    _require(all(os.path.samestat(info, (fds / str(n)).stat()) for n in (1, 2)),
             "managed_bridge_stdout_or_stderr_unconfirmed")
    return foreground, log_id


def _log_bytes(path, *, log_id, owner, size):
    _require(_positive(size) and size <= _MAX_LOG, "managed_bridge_log_changed")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        _require(_log_info(info, owner) == log_id and info.st_size == size, "managed_bridge_log_changed")
        raw = stream.read(size + 1)
        after = os.fstat(stream.fileno())
        _require(len(raw) == size and native._log_id(after) == log_id == native._log_id(path.lstat())
                 and info.st_mtime_ns == after.st_mtime_ns and after.st_size == size,
                 "managed_bridge_log_changed")
    return raw, info.st_mtime_ns


def managed_start(root, request, *, log_path, keeper, bridge, sample=None):
    """Bracket the optional sample with live listener reads. Join its final veto before accepting."""
    from .fixed_bridge import _START

    out = dict(native._scope(request), source="bridge_stdout")
    try:
        keeper, bridge = _identity(keeper), _identity(bridge)
        _require(keeper["pid"] != bridge["pid"], "managed_bridge_parent_or_terminal_changed")
        path = _log_path(log_path)
        clock_id = _clock()
        foreground, log_id = _foreground(keeper, bridge, path)
        window = native.begin_bridge(Path(root), request, log_path=path)
        _require("reason" not in window, window.get("reason"))
        _require(_matches(window, **native._scope(request), source="bridge_stdout", pid=bridge["pid"],
                          log_id=log_id) and _positive(window.get("start_ns")), "managed_bridge_changed")
        prefix, stamp = _log_bytes(path, log_id=log_id, owner=foreground["uid"], size=window["offset"])
        held = request.get("action") == "place" or request.get("bridge_phase") == "active"
        # Anchor every child to the same startup bytes. Never discard arbitrary output.
        startup = prefix.removesuffix(_HELD) if held else prefix
        if startup.split(b"\n")[-2:] == [STANDBY_START, b""]:
            _require(prefix == startup + (_HELD if held else b""), "managed_bridge_phase_changed")
            window.update(bridge_mode="standby", bridge_phase="active" if held else "idle")
        _require(stamp <= window["start_ns"] and (window.get("bridge_mode") == "standby"
                 or prefix.split(b"\n")[-2:] == [_START, b""]),
                 "managed_bridge_startup_unconfirmed")
        socket = Path(root) / ".arm.sock"
        finish_sample = sample() if sample is not None else None
        if finish_sample is not None:
            # Last listener and channel reads both follow the lock sample.
            # Only the independent queries overlap. Recheck log and socket
            # identity, process generation and clock after both complete.
            _require(native._owner(socket) == bridge["pid"], "managed_bridge_changed")
            finish_sample()
        if sample is not None:
            _require(_log_bytes(path, log_id=log_id, owner=foreground["uid"], size=window["offset"])
                     == (prefix, stamp), "managed_bridge_log_changed")
        if finish_sample is None:
            _require(native._owner(socket) == bridge["pid"], "managed_bridge_changed")
        _require(native._identity(socket) == window["bridge_id"]
                 and _foreground(keeper, bridge, path) == (foreground, log_id)
                 and _clock() == clock_id,
                 "managed_bridge_changed")
        window["offset"] = len(startup)
        return dict(window, managed=True, process_ticks=bridge["process_ticks"], keeper=keeper,
                    foreground=foreground, prefix_sha256=sha256(startup).hexdigest(), clock_id=clock_id)
    except (OSError, SubprocessError, TypeError, KeyError, AttributeError, OverflowError):
        return dict(out, reason="bridge_source_unavailable")
    except ValueError as error:
        return dict(out, reason=str(error))


def managed_finish(root, request, window, *, log_path, exit_record):
    """Read the post-wait exit and exact stdout increment. No control is returned here."""
    from .fixed_bridge import _window

    out = window if isinstance(window, dict) else dict(native._scope(request), source="bridge_stdout")
    try:
        _window(window, request)
        keeper = window["keeper"]
        _require(_matches(window, source="bridge_stdout", managed=True) and _positive(window.get("process_ticks"))
                 and re.fullmatch(r"[0-9a-f]{64}", window.get("prefix_sha256", ""))
                 and _matches(exit_record, pid=window["pid"], process_ticks=window["process_ticks"],
                              returncode=0, keeper=keeper, log_id=window["log_id"])
                 and exit_record.keys() == {"pid", "process_ticks", "returncode", "keeper", "log_id", "observed_ns"}
                 and _positive(exit_record.get("observed_ns")) and window["start_ns"] < exit_record["observed_ns"],
                 "managed_bridge_wait_unconfirmed")
        path = _log_path(log_path)
        foreground = _process(keeper)
        foreground.pop("ppid")
        _require(foreground == window["foreground"] and _clock() == window["clock_id"],
                 "managed_keeper_changed")
        standby = window.get("bridge_mode") == "standby"
        idle = standby and window.get("purpose") == "observe"
        if standby:
            initial = window["call_id"] == "check" and window.get("bridge_phase") == "idle"
            _require((initial and window.get("purpose") in ("observe", "transfer"))
                     or (request.get("action") == "place" and window.get("bridge_phase") == "active"
                         and not idle), "managed_bridge_phase_changed")
        expected = _IDLE_EXIT if idle else (_CYCLE + _EXIT if standby else _EXIT)
        lines = ["未启动控制发布。", native.EXIT] if idle else [native.ZERO, native.EXIT]
        options = {"standby_only": True} if idle else {}
        release = native.finish_bridge(Path(root), request, window, log_path=path, **options)
        _require("reason" not in release, release.get("reason"))
        _require(_matches(release, **window, lines=lines,
                          end_offset=window["offset"] + len(expected))
                 and (not idle or release.get("publication_started") is False)
                 and _positive(release.get("end_ns")) and exit_record["observed_ns"] <= release["end_ns"],
                 "managed_bridge_release_unconfirmed")
        raw, stamp = _log_bytes(path, log_id=window["log_id"], owner=foreground["uid"], size=release["end_offset"])
        prefix, delta = raw[:window["offset"]], raw[window["offset"]:]
        _require(sha256(prefix).hexdigest() == window["prefix_sha256"] and delta == expected
                 and window["start_ns"] <= stamp <= exit_record["observed_ns"], "managed_bridge_log_changed")
        after = _process(keeper)
        after.pop("ppid")
        _require(after == foreground and _clock() == window["clock_id"]
                 and not os.path.lexists(Path(root) / ".arm.sock"), "managed_keeper_changed")
        return dict(release, exit_record=dict(exit_record))
    except (OSError, SubprocessError, TypeError, KeyError, AttributeError, OverflowError):
        return dict(out, reason="bridge_log_unavailable")
    except ValueError as error:
        return dict(out, reason=str(error))


def validate_window_evidence(window, snapshot, *, returning):
    """Verify retained WindowLocks.verify() evidence, including during handback.

    The keeper still holds all three locks. This result does not prove release.
    """
    keeper = window.get("keeper") if isinstance(window, dict) else None
    proof = snapshot.get("window_locks") if isinstance(snapshot, dict) else None
    _require(type(returning) is bool and _external(window) and _matches(window, source="bridge_stdout", managed=True)
             and isinstance(keeper, dict) and all(_positive(keeper.get(k)) for k in ("pid", "process_ticks"))
             and _positive(window.get("pid")) and _positive(window.get("process_ticks"))
             and keeper["pid"] != window["pid"] and _external(proof), "managed_window_lock_evidence_required")
    if returning:
        _require(_matches(proof, status="keeper_observed", bridge=None, nav_absent_from_bridge=False)
                 and "bridge_fds" not in proof, "managed_bridge_still_owns_locks")
    else:
        _require(_matches(proof, status="shared_with_bridge", nav_absent_from_bridge=True,
                          bridge=dict(pid=window["pid"], process_ticks=window["process_ticks"]),
                          bridge_fds=_BRIDGE_FDS), "managed_bridge_lock_identity_changed")
    _require(_matches(proof, source=ARM_LOCK_SOURCE, keeper=keeper, body_other_readers=[], body_mode="WRITE")
             and _matches(snapshot.get("channels"), arm="exclusive", body="exclusive", nav="exclusive"),
             "managed_window_ownership_unconfirmed")
    fds, locks = proof.get("keeper_fds"), proof.get("locks")
    _require(isinstance(fds, dict) and fds.keys() == _ROLES
             and all(type(fd) is int and fd >= 3 for fd in fds.values()) and len(set(fds.values())) == 3
             and isinstance(locks, dict) and locks.keys() == _ROLES, "invalid_managed_lock_record")
    devices = set()
    for row in locks.values():
        _require(isinstance(row, dict), "invalid_managed_lock_record")
        device, lock = row.get("path_device"), row.get("global_lock")
        _require(_device(device) and _matches(row, fd_device=device)
                 and type(lock) is list and len(lock) == 4 and _positive(lock[0]) and lock[1:] == device
                 and _matches(row, fd_lock=lock), "invalid_managed_lock_record")
        devices.add(tuple(device))
    _require(len(devices) == 3, "managed_lock_paths_alias")
    clock = window.get("clock_id")
    _require(isinstance(clock, str) and re.fullmatch(r"[0-9a-f]{16}", clock)
             and _matches(snapshot, clock_id=clock) and _matches(proof, clock_id=clock)
             and all(_number(row.get(key)) and row[key] >= 0 for row in (proof, snapshot)
                     for key in ("started_s", "sampled_s"))
             and 0 <= proof["sampled_s"] - proof["started_s"] <= .25
             and snapshot["started_s"] <= proof["sampled_s"] <= snapshot["sampled_s"]
             and _positive(proof.get("observed_unix_ns")) and _positive(snapshot.get("observed_unix_ns"))
             and proof["observed_unix_ns"] <= snapshot["observed_unix_ns"],
             "managed_window_lock_clock_mismatch")
    return proof


def confirm_reserved_dashboard(window, snapshot, state, *, returning):
    """The plain dashboard must see a busy station, even after the bridge exits.

    Its general diagnostic stays on hold. Only the managed owner may recognize
    the exact three write locks as its own, using the original open FDs.
    """
    proof = validate_window_evidence(window, snapshot, returning=returning)
    _require(proof["locks"] == window["reserved_locks"] and proof["keeper_fds"] == window["reserved_fds"]
             and _matches(state, current=True, channels=snapshot["channels"], status="hold",
                          blockers=["body_reserved", "inconsistent_channel_locks"]),
             "managed_window_ownership_unconfirmed")
    _require(state["signals"]["skill_socket"] == "listening"
             and state["signals"]["arm_bridge"] == ("absent" if returning else "listening"),
             "managed_bridge_state_changed")
