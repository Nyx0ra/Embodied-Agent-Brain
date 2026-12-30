"""Passive proof of the fixed-station DexHand control interval.

The bridge owns a local arm channel while active. The skill listener can
outlive it. Neither a lock nor an operator statement alone proves release.
No controller connection, key injection, logging setup or execution here.
"""
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import subprocess
import time

from . import field_cup_return as native
from .action_evidence import _id
from .desk_placement import _number
from .g1config_status import review_g1config_status
from .topagent_effect import _external
from .v6_log import _matches, _require


_START = "手臂控制桥正在前台运行。站稳并放好物品后按 Ctrl+C 退出。".encode()
_PREVIEW = ContextVar("stock_preview_pane", default=False)
_EXIT_BYTES = len((native.ZERO + "\n" + native.EXIT + "\n").encode())
_FORMAT = ("#{pid}|#{session_id}|#{window_id}|#{@g1_role}|#{pane_tty}|#{pane_id}|"
           "#{pane_pid}|#{pane_dead}|#{history_size}|#{history_limit}|#{pane_height}|"
           "#{pane_width}|#{pane_in_mode}|#{alternate_on}|#{cursor_x}|#{cursor_y}|"
           "#{remain-on-exit}|#{pane_dead_status}")
_CLOSED = dict(status="paused", control_returned=None, stop_verified=False, retry_allowed=False,
               sent=False, physical_result_verified=False, execution_authorized=False, allows_motion=False)


@contextmanager
def stock_preview_pane():
    """Require the current idle banner throughout a standalone Web preview."""
    token = _PREVIEW.set(True)
    try:
        yield
    finally:
        _PREVIEW.reset(token)


def _tmux(*args):
    return subprocess.check_output(["/usr/bin/tmux", *args], timeout=1, stderr=subprocess.DEVNULL)


def _pane(pid, *, dead):
    # Filter inside tmux. No pane content is requested until the owner matches.
    rows = _tmux("list-panes", "-a", "-f", "#{==:#{@g1_role},agent-arm}", "-F", _FORMAT).splitlines()
    _require(len(rows) == 1, "unique_arm_pane_required")
    fields = rows[0].decode("ascii").split("|")
    _require(len(fields) == 18, "invalid_arm_pane")
    server, session, window, role, tty, pane, owner, exited, count, limit, h, w, mode, alt, x, y, keep, rc = fields
    _require(role == "agent-arm" and re.fullmatch(r"/dev/pts/[0-9]+", tty)
             and re.fullmatch(r"%[0-9]+", pane) and re.fullmatch(r"@[0-9]+", window)
             and re.fullmatch(r"\$[0-9]+", session) and server.isdecimal()
             and owner == str(pid) and keep == "on", "arm_pane_owner_mismatch")
    _require(mode == alt == x == "0" and exited == ("1" if dead else "0")
             and (rc == "" or (dead and rc == "0")), "arm_pane_not_settled")
    _require(all(n.isdecimal() for n in (count, limit, h, w, y)), "invalid_arm_pane")
    _require(0 <= int(count) < int(limit) and int(y) < int(h), "arm_pane_history_unavailable")
    identity = dict(server=server, session=session, window=window, tty=tty, pane=pane,
                    height=int(h), width=int(w), limit=int(limit))
    return identity, int(count), int(y), rc


def _foreground(pid, tty):
    """Only stat the given bridge's stdout/stderr. Never open a terminal."""
    process = Path("/proc") / str(pid)
    info = Path(tty).stat()
    _require(stat.S_ISCHR(info.st_mode) and all(
        os.path.samestat(info, (process / "fd" / fd).stat()) for fd in ("1", "2")),
        "bridge_stdout_not_logged")
    # /proc/PID/stat after the command name starts at field 3. Check pgrp and tpgid.
    fields = (process / "stat").read_bytes().rsplit(b") ", 1)[-1].split()
    _require(len(fields) >= 20 and fields[2] == fields[5] == str(pid).encode()
             and fields[19].isdigit(), "bridge_foreground_unconfirmed")
    return [info.st_dev, info.st_ino], int(fields[19])


def _capture(pid, state, *, dead):
    pane, history, y, _ = state
    data = _tmux("capture-pane", "-p", "-t", pane["pane"], "-S", "-", "-E", "-")
    _require(_pane(pid, dead=dead) == state, "arm_pane_changed")
    lines = data.split(b"\n")
    _require(len(lines) == history + pane["height"] + 1 and not any(lines[history + y:]),
             "arm_pane_incomplete")
    return lines[:history + y]


def _prefix(lines):
    return sha256(b"\n".join(lines)).hexdigest()


def _begin_pane(root, request, first):
    socket = root / ".arm.sock"
    pid = native._owner(socket)
    state = _pane(pid, dead=False)
    pane, history, _, _ = state
    log_id, ticks = _foreground(pid, pane["tty"])
    lines = _capture(pid, state, dead=False)
    if _PREVIEW.get():
        from .fixed_window_evidence import STANDBY_START
        _require(lines and lines[-1] == STANDBY_START, "stock_preview_standby_unconfirmed")
    else:
        _require(lines and lines[-1] == _START, "bridge_startup_unconfirmed")
    _require(first == native._identity(socket) and native._owner(socket) == pid
             and _foreground(pid, pane["tty"]) == (log_id, ticks), "bridge_changed")
    # The only retained terminal content is a prefix hash. Offsets count rows.
    return dict(native._scope(request), source="bridge_tmux", bridge_id=first, pid=pid,
                offset=len(lines), log_id=log_id, start_ns=time.time_ns(), pane=pane,
                history_size=history, process_ticks=ticks, prefix_sha256=_prefix(lines),
                **({"stock_preview_only": True} if _PREVIEW.get() else {}))


def _exit_source(window, rc):
    """tmux 3.2a can retain its dead child with an empty pane_dead_status."""
    pid = window["pid"]
    process = Path("/proc") / str(pid)
    try:
        process.stat()
    except FileNotFoundError:
        # A reaped process has no kernel exit record. Require tmux's own zero.
        _require(rc == "0" and process.parent.is_dir(), "arm_pane_not_settled")
        return "tmux"
    raw = (process / "stat").read_bytes()
    # The comm field may itself contain spaces and closing parentheses.
    prefix, sep, tail = raw.rpartition(b") ")
    fields = tail.split()
    _require(sep and prefix.startswith(f"{pid} (".encode()) and len(fields) >= 50,
             "bridge_exit_unconfirmed")
    # Linux proc_pid_stat fields 3, 4, 22 and 52 (raw wait status).
    _require(fields[0] == b"Z", "bridge_process_present")
    _require(fields[1] == window["pane"]["server"].encode("ascii")
             and fields[19] == str(window["process_ticks"]).encode(), "bridge_changed")
    _require(fields[49] == b"0", "bridge_exit_unconfirmed")
    return "proc_zombie"


def _finish_pane(root, window):
    pid = window["pid"]
    _require(not os.path.lexists(root / ".arm.sock"), "bridge_socket_present")
    state = _pane(pid, dead=True)
    _require(state[0] == window["pane"] and state[1] >= window["history_size"], "arm_pane_changed")
    exit_source = _exit_source(window, state[3])
    lines = _capture(pid, state, dead=True)
    _require(_exit_source(window, state[3]) == exit_source, "bridge_changed")
    _require(not os.path.lexists(root / ".arm.sock"), "bridge_socket_present")
    pos = window["offset"]
    _require(_prefix(lines[:pos]) == window["prefix_sha256"], "arm_pane_history_changed")
    delta = lines[pos:]
    # Ctrl+C can be echoed by the terminal on the same line as the first print.
    if delta and delta[0].startswith(b"^C"):
        delta[0] = delta[0][2:]
        if not delta[0]:
            delta.pop(0)
    _require(delta == [native.ZERO.encode(), native.EXIT.encode()], "bridge_release_unconfirmed")
    return dict(window, lines=[native.ZERO, native.EXIT], end_ns=time.time_ns(), end_offset=len(lines),
                exit_source=exit_source, pane_dead_status=state[3])


def _regular(log_path):
    if log_path is None:
        return
    path = Path(log_path)
    _require(path.is_absolute() and path.resolve() == path and path.is_file(), "bridge_log_missing")
    native._log_id(path.lstat())


def begin_bridge(root, request, *, log_path=None):
    """Sample an existing dedicated stdout file or the proven agent-arm pane."""
    try:
        _regular(log_path)
        result = native.begin_bridge(root, request, log_path=log_path)
        if log_path is None and result.get("reason") in ("bridge_log_missing", "bridge_stdout_not_logged"):
            return _begin_pane(root, request, result["bridge_id"])
        _require(not _PREVIEW.get(), "stock_preview_pane_required")
        return result
    except (OSError, RuntimeError, subprocess.SubprocessError, UnicodeError):
        error = "bridge_source_unavailable"
    except ValueError as exc:
        error = str(exc)
    return dict(native._scope(request), reason=error)


def finish_bridge(root, request, window, *, log_path=None):
    """Verify the original bridge has gone and its private release record advanced."""
    try:
        _window(window, request)
        if window["source"] == "bridge_tmux":
            _require(log_path is None, "bridge_log_changed")
            return _finish_pane(root, window)
        _regular(log_path if log_path is not None else root / "logs" / "arm.log")
        return native.finish_bridge(root, request, window, log_path=log_path)
    except (OSError, RuntimeError, subprocess.SubprocessError, UnicodeError):
        error = "bridge_log_unavailable"
    except ValueError as exc:
        error = str(exc)
    return dict(native._scope(request), reason=error)


def _token(values, n):
    return isinstance(values, list) and len(values) == n and all(type(i) is int and i >= 0 for i in values)


def _window(row, request=None):
    _require(_external(row), "bridge_checkpoint_missing")
    _require("reason" not in row, row.get("reason") if _id(row.get("reason")) else "bridge_source_unavailable")
    _require(all(_id(row.get(k)) for k in ("run_id", "task_id", "call_id"))
             and type(row.get("scene_version")) is int and row["scene_version"] >= 0
             and row.get("source") in ("bridge_stdout", "bridge_tmux")
             and _token(row.get("bridge_id"), 3) and _token(row.get("log_id"), 2)
             and type(row.get("pid")) is int and row["pid"] > 0
             and type(row.get("start_ns")) is int and row["start_ns"] > 0
             and type(row.get("offset")) is int and row["offset"] >= 0, "invalid_bridge_checkpoint")
    if row["source"] == "bridge_tmux":
        _require(isinstance(row.get("pane"), dict) and _id(row.get("prefix_sha256"))
                 and re.fullmatch("[0-9a-f]{64}", row["prefix_sha256"])
                 and type(row.get("process_ticks")) is int and row["process_ticks"] > 0
                 and type(row.get("history_size")) is int and 0 <= row["history_size"] <= row["offset"]
                 and row["offset"] > 0, "invalid_arm_pane")
    if request is not None:
        _require(_matches(request, **native._scope(row)), "bridge_request_mismatch")


def _current(request, snapshot, window, operator, now, clock_id, returning):
    _window(window, request)
    _require(_external(request) and request.get("hand") in ("left", "right")
             and request.get("action") in ("grasp", "place")
             and (not returning or request["action"] == "place"), "invalid_bridge_request")
    preview = window.get("stock_preview_only") is True
    if preview:
        _require(not returning and request["action"] == "grasp" and window["source"] == "bridge_tmux"
                 and "managed" not in window, "stock_preview_grasp_only")
    state = review_g1config_status(snapshot, now=now, clock_id=clock_id,
                                   fixed_click=(window.get("managed") is True or preview) and not returning)
    _require(state["current"], "current_dashboard_required")
    signals, channels = state["signals"], state["channels"]
    # The web process can still expose a skill listener after control.drive exits.
    residual_web = (returning and state["blockers"] == ["arm_ownership_unconfirmed"]
                    and signals["arm_bridge"] == "absent" and signals["skill_socket"] == "listening")
    if window.get("managed") is not True:
        _require(state["status"] == "observed" or residual_web, "control_conflict")
    _require(all(signals[k] == "online" for k in ("body", "arms", "hands", "camera")),
             "feedback_unavailable")
    if window.get("managed") is True:
        from .fixed_window_evidence import confirm_reserved_dashboard
        confirm_reserved_dashboard(window, snapshot, state, returning=returning)
    elif returning:
        _require(signals["arm_bridge"] == "absent" and signals["skill_socket"] != "unknown"
                 and all(channels[k] == "not_observed" for k in ("body", "arm", "nav")),
                 "control_resources_busy")
    else:
        _require(state["dexhand_service"] == "online", "arm_or_skill_unavailable")
        _require(_matches(channels, arm="exclusive", body="shared", nav="not_observed"),
                 "channel_ownership_unconfirmed")
    link = {k: request[k] for k in (*native.SCOPE, "hand", "action")}
    holding = request["action"] == "place" and not returning
    _require(_external(operator) and _matches(operator, **link, source="operator_visual_review",
             sole_operator=True, standing_confirmed=True, workspace_clear=True, clock_id=clock_id,
             handoff="returned" if returning else "confirmed", hand_state="holding" if holding else "empty")
             and _id(operator.get("operator")) and _id(operator.get("state_ref"))
             and (not holding or _id(operator.get("holding_ref"))), "operator_confirmation_required")
    observed = operator.get("observed_monotonic_s")
    _require(_number(observed) and 0 <= observed <= now and now - observed <= .25, "operator_state_not_current")
    return dict(_CLOSED, **link, source="operator_and_bridge", operator=operator["operator"],
                state_ref=operator["state_ref"], clock_id=clock_id, window=deepcopy(window),
                **{k: deepcopy(window[k]) for k in ("bridge_id", "pid", "log_id", "offset", "start_ns")})


def _recent(snapshot, stamp, now):
    # Convert only the elapsed duration. The Unix and boot clocks have different epochs.
    age = (snapshot["observed_unix_ns"] - stamp) / 1e9
    _require(0 <= age and age + (now - snapshot["sampled_s"]) <= .25, "bridge_sample_not_current")


def review_bridge_start(request, snapshot, window, operator, *, now, clock_id, previous=None):
    """Call after begin_bridge and then read_snapshot, on the same workstation.

    Pass the grasp's approved window as previous for place. The caller separately
    links the two action receipts, same hand, operator and independent holding_ref.
    'ready' only means bridge evidence is available for pixel preflight.
    """
    try:
        result = _current(request, snapshot, window, operator, now, clock_id, False)
        _recent(snapshot, window["start_ns"], now)
        if window.get("bridge_mode") == "standby":
            _require(window.get("managed") is True and window.get("bridge_phase") ==
                     ("idle" if request["action"] == "grasp" else "active"), "managed_bridge_phase_changed")
        if request["action"] == "grasp":
            _require(previous is None, "unexpected_previous_bridge")
        else:
            _window(previous)
            _require(all(previous[k] == window[k] for k in
                         ("run_id", "task_id", "source", "pid", "bridge_id", "log_id"))
                     and previous["call_id"] != window["call_id"]
                     and previous["scene_version"] < window["scene_version"]
                     and previous["start_ns"] < window["start_ns"] and previous["offset"] == window["offset"],
                     "bridge_changed")
            if window["source"] == "bridge_tmux":
                _require(all(previous[k] == window[k] for k in
                             ("pane", "prefix_sha256", "history_size", "process_ticks")),
                         "arm_pane_changed")
            if "managed" in window or "managed" in previous:
                _require(window.get("managed") is True and previous.get("managed") is True
                         and previous.get("bridge_mode") == window.get("bridge_mode")
                         and (window.get("bridge_mode") != "standby" or previous.get("bridge_phase") == "idle")
                         and all(previous[k] == window[k] for k in
                                 ("keeper", "process_ticks", "foreground", "prefix_sha256", "clock_id",
                                  "reserved_locks", "reserved_fds", "exclusion_ref")), "managed_window_changed")
            result["holding_ref"] = operator["holding_ref"]
        return dict(result, status="ready", reason=None)
    except ValueError as exc:
        return dict(_CLOSED, reason=str(exc))
    except (KeyError, TypeError, AttributeError, OverflowError):
        return dict(_CLOSED, reason="invalid_bridge_evidence")


def review_bridge_return(request, window, release, snapshot, operator, *, now, clock_id):
    """Require the original finish_bridge proof, fresh dashboard and operator.

    This verifies the arm control handoff only. The caller records accepted_ns
    after this check. Exposure, placement and physical standstill remain separate.
    """
    try:
        result = _current(request, snapshot, window, operator, now, clock_id, True)
        _window(release, request)
        if window.get("managed") is True:
            record = release.get("exit_record")
            _require(isinstance(record, dict) and _matches(record, pid=window["pid"], returncode=0,
                     keeper=window["keeper"], process_ticks=window["process_ticks"], log_id=window["log_id"])
                     and type(record.get("returncode")) is int and type(record.get("observed_ns")) is int
                     and window["start_ns"] < record["observed_ns"] <= release["end_ns"],
                     "managed_bridge_exit_unconfirmed")
        # Older successful tmux records predate exit_source. New records must
        # identify the kernel as the source if tmux supplied no exit status.
        if "exit_source" in release or "pane_dead_status" in release:
            _require(window["source"] == "bridge_tmux"
                     and (release.get("exit_source"), release.get("pane_dead_status")) in
                     (("tmux", "0"), ("proc_zombie", ""), ("proc_zombie", "0")),
                     "bridge_exit_unconfirmed")
        # The older stdout reader drops unrelated lines. This drive emits nothing
        # on a healthy handoff beyond the two prints (plus a possible tty echo).
        increments = (2, 3) if window["source"] == "bridge_tmux" else (_EXIT_BYTES,)
        if window.get("bridge_mode") == "standby":
            from .fixed_window_evidence import _CYCLE
            _require(window.get("managed") is True and window.get("bridge_phase") == "active",
                     "managed_bridge_phase_changed")
            increments = (len(_CYCLE) + _EXIT_BYTES,)
        _require(_matches(release, **window, lines=[native.ZERO, native.EXIT])
                 and type(release.get("end_ns")) is int and release["end_ns"] > window["start_ns"]
                 and type(release.get("end_offset")) is int
                 and release["end_offset"] - window["offset"] in increments,
                 "bridge_release_unconfirmed")
        _recent(snapshot, release["end_ns"], now)
        return dict(result, status="returned", reason=None, control_returned=True,
                    end_ns=release["end_ns"], end_offset=release["end_offset"])
    except ValueError as exc:
        return dict(_CLOSED, reason=str(exc))
    except (KeyError, TypeError, AttributeError, OverflowError):
        return dict(_CLOSED, reason="invalid_bridge_evidence")
