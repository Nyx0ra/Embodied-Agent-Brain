"""Separate foreground lock owner. No command is run by module import."""
from contextlib import suppress
import errno
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic, time_ns, sleep

from scene_memory.fixed_ownership import ARM_LOCK_FD, BODY_LOCK_FD
from scene_memory.fixed_trial import bridge_identity, transfer_id
from scene_memory.fixed_window_evidence import managed_finish
from scene_memory.fixed_window_locks import UnreapedProcess, WindowLocks, read_window_absence
from scene_memory.v6_log import _matches, _require, digest
from .fixed_client import listener_identity
from .fixed_window import (_load, _mark, _private, confirm_absence, ids, now_peer, role_paths,
                           workstation_clock_id)
from .read_status import _channels


def _gate_closed(folder, name):
    return os.path.lexists(folder / name)


def _open_for_takeover(folder):
    _require(not any(_gate_closed(folder, x) for x in
                     ("stop.request", "revoked.json", "closed.json", "interrupted.json",
                      "unused.json", "exit.json", "released.json")), "cancelled_station_takeover")


def _renew(folder, original, proof, backup):
    _require(all(original[k] == proof[k] for k in ("keeper", "keeper_fds", "locks", "clock_id", "body_mode"))
             and 0 <= monotonic() - proof["started_s"] <= .25, "different_window_locks")
    pending = folder / ".renewing"
    with pending.open("x", encoding="ascii") as file:
        json.dump(dict(proof, ref=original["ref"], backup=backup), file, allow_nan=False)
    os.replace(pending, folder / "current.json")


def _registered_receiver(receiver, dex):
    _require(len(receiver) == 3 and tuple(receiver) == now_peer(receiver[0])
             and receiver[1] == os.geteuid(), "original_receiver_not_alive")
    row = listener_identity()
    _require([row[k] for k in ("pid", "uid", "process_ticks")] == receiver, "wrong_skill_endpoint")
    args = (Path("/proc") / str(receiver[0]) / "cmdline").read_bytes().split(b"\0")
    _require(args[1:] == [b"-s", b"-B", b"-u", b"-m", b"scripts.field619.fixed_station", b"--receiver", b""]
             and Path(dex).resolve() == Path(dex), "wrong_station_entry")
    return row


def _check_ordinary(home):
    g1 = home / "robot/g1config"
    channels = _channels(g1)
    _require(_matches(channels, arm="exclusive", body="exclusive", nav="exclusive",
                     handoff_session=False, interlock=False, field_pending=False), "station_channel_conflict")
    # A stale pathname is not a listener. Do not probe a navigation/control port.
    rows = subprocess.check_output(["/usr/bin/ss", "-Hxa"], text=True, timeout=.2).splitlines()
    blocked = {str(g1 / ".agent-nav/nav.sock"), str(role_paths()["nav"].parent / "nav.sock"),
               str(role_paths()["nav"].parent / "station.sock")}
    _require(not any(blocked.intersection(row.split()) for row in rows), "navigation_or_panel_present")


_PREFLIGHT_ERRORS = {
    41: "station_environment_mismatch",
    42: "station_feedback_check_failed",
    43: "station_web_check_failed",
    44: "station_dex_guard_failed",
}


def _prerequisites(home, folder):
    """Only on the later approved site. Keep original checks, never auto-start Web."""
    g1 = home / "robot/g1config"
    _require(not os.path.lexists(home / "robot/grasp/.arm.sock"), "old_arm_endpoint_present")
    # The normal demand.sh web would start a second, unguarded server.
    # Its ready condition is checked on the already guarded listener instead.
    # Leave stock output on the foreground terminal. Only persist the failed
    # step, never shell arguments, local.env or feedback from the devices.
    script = (
        'source G1Skills/configs/env.sh\n'
        '[[ -n ${USER:-} && $USER == "$(/usr/bin/id -un)" && '
        '$DEX_ROOT == "$HOME/robot/grasp" && $G1_STATE_SOCKET == "$HOME/robot/g1config/.monitor.sock" && '
        '$G1_CAMERA_SOCKET == "$DEX_ROOT/.camera.sock" && $lock == /tmp/psi0-sonic-collect.lock && '
        '${G1_NAV_ROOT:-$HOME/robot/RealWorldG1} == "$HOME/robot/RealWorldG1" ]] || exit 41\n'
        'python3 -B health.py || exit 42\n'
        'python3 -B health.py web || exit 43\n'
        '/bin/bash guard.sh dex || exit 44')
    try:
        subprocess.run(["/bin/bash", "-ec", script], cwd=g1, check=True, close_fds=True)
    except subprocess.CalledProcessError as exc:
        reason = _PREFLIGHT_ERRORS.get(exc.returncode, "station_preflight_shell_failed")
        _mark(folder, "preflight-failed.json", dict(reason=reason, pid=os.getpid(), at=time_ns()))
        raise ValueError(reason) from None


def _check_onboard_navigation():
    """Extra negative check after separate approval. Never a guarantee of ROS exclusion."""
    # The original guard.sh exempts dex from its known navigation check.
    # Use the same existing host alias and process names. Command errors,
    # missing pgrep, positive matches and SSH failures all stop here.
    check = ("command -v pgrep >/dev/null || exit 2\n"
             "pgrep -f '[g]1_navigation_node(\\.py)?( |$)|[g]1_live_desktop\\.py( |$)' >/dev/null\n"
             'test "$?" -eq 1')
    subprocess.run(["/usr/bin/ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                    "-o", "StrictHostKeyChecking=yes", "-o", "ClearAllForwardings=yes", "unitree", check],
                   check=True, timeout=8, close_fds=True)


def _verify_exit(folder, attachment, proof, exit_record):
    scope = attachment["ref"]
    initial = _load(folder, "attached.json")["bridge"]
    _require(_matches(initial, exclusion_ref=scope, keeper=proof["keeper"], reserved_locks=proof["locks"],
                      reserved_fds=proof["keeper_fds"], managed=True), "different_window_release")
    if initial.get("bridge_mode") == "standby":
        _require(_matches(initial, purpose=attachment["purpose"], call_id="check", bridge_phase="idle"),
                 "different_window_release")
    released = managed_finish(Path.home() / "robot/grasp", initial, initial,
                              log_path=folder / "bridge.log", exit_record=exit_record)
    _require("reason" not in released, "original_bridge_exit_required")
    return initial


def _ready_to_release(folder, attachment, proof, exit_record):
    """Verify original records before closing any copies, including the backup."""
    request = _load(folder, "release-request.json")
    scope = attachment["ref"]
    _require(_matches(request, ref=scope) and exit_record["returncode"] == 0, "wrong_release_scope")
    initial = _verify_exit(folder, attachment, proof, exit_record)
    if request["source"] == "guarded_station_window":
        _require(attachment["purpose"] == "transfer"
                 and not any(_gate_closed(folder, x) for x in ("interrupted.json", "revoked.json", "stop.request"))
                 and re.fullmatch(r"host-[a-f0-9]{32}", request["host"]), "unexpected_guard_return")
        parent = _load(folder, "parent.json")
        guard = _load(folder, "guard-checked.json")
        trial = folder / transfer_id(parent["parent"])
        mark = _load(trial, "guard-bound.json")
        handoff = _load(trial, "handoff.json")
        checkpoint = _load(folder / request["host"], "handback.json")
        _require(_matches(guard, parent=parent["parent"], exclusion_ref=scope,
                         checkpoint_sha256=digest(checkpoint), binding_sha256=digest(mark))
                 and digest(guard) == request["guard_sha256"] and guard["recorded_ns"] > exit_record["observed_ns"]
                 and _matches(parent, ref=scope, bridge_ref=bridge_identity(initial))
                 and mark == _load(folder, "guard-open.json") and mark["managed"] is True
                 and mark["direct_sha256"] == digest(attachment["direct"])
                 and _matches(handoff["operator"], operator=attachment["operator"], hand_state="empty",
                              handoff="returned", sole_operator=True)
                 and handoff["release"]["exit_record"] == exit_record
                 and _load(trial, "host-return.json")["envelope"]["result"]["data"]["control_returned"] is True
                 and not _gate_closed(trial, "pause.json"), "incomplete_host_handback")
    else:
        _require(_matches(request, source="no_send_empty_return", hand_state="empty",
                         operator=attachment["operator"], exit_sha256=digest(exit_record))
                 and attachment["purpose"] == "observe"
                 and not any(_gate_closed(folder, x) for x in ("interrupted.json", "revoked.json", "stop.request"))
                 and not _gate_closed(folder, "guard-checked.json")
                 and not any(folder.glob("transfer-*/*-dispatch.json"))
                 and not any(folder.glob("transfer-*/*-receiver*.json")), "cannot_confirm_no_send")
    return request


def _commit_allowed(folder, original, request):
    _require(tuple(original["receiver"]) == now_peer(original["receiver"][0])
             and _load(folder, "release-request.json") == request
             and _load(folder, "keeper.json") == original
             and 0 <= monotonic() - request["issued_s"] < 2.5
             and not os.path.lexists(Path.home() / "robot/grasp/.arm.sock")
             and not any(_gate_closed(folder, name) for name in
                         ("interrupted.json", "revoked.json", "stop.request", "lock-backup-hold.json")),
             "withdrawn_station_release")


def _release(folder, original, locks, backup, direct, request):
    from .fixed_launch import check_dropped
    proof = locks.verify()
    direct.verify()
    _require(proof["locks"] == original["locks"] and not os.path.lexists(Path.home() / "robot/grasp/.arm.sock"),
             "resource_owner_changed")
    _commit_allowed(folder, original, request)
    backup.close_after_handback()
    # An emergency stop or timeout can arrive while the backup exits. Both
    # the bind guard and all original locks are still held by this process.
    _require(locks.verify()["locks"] == original["locks"], "resource_owner_changed")
    direct.verify()
    _commit_allowed(folder, original, request)
    direct.close()
    check_dropped(original["direct"])
    locks.close()
    absence = read_window_absence(role_paths(), original)
    confirm_absence(original, absence)
    _mark(folder, "released.json", dict(ref=original["ref"], guard_sha256=request.get("guard_sha256"),
          direct_closed=digest(original["direct"]),
          source=request["source"], absence=absence, recorded_ns=time_ns()))


_INSPECTION_CODES = frozenset({
    "direct_launch_reservation_unconfirmed", "station_channel_conflict", "navigation_or_panel_present",
    "original_receiver_not_alive", "wrong_skill_endpoint", "wrong_station_entry", "skill_listener_absent",
    "bridge_owner_unknown", "unconfirmed_skill_listener", "skill_listener_changed", "host_interrupted",
    "lock_backup_exited", "different_lock_backup_identity", "lock_backup_process_changed",
    "lock_backup_descriptions_changed", "unknown_bridge_process", "window_process_changed",
    "window_lock_evidence_unavailable", "window_locks_changed", "different_window_locks",
    "bridge_exit_unconfirmed", "original_bridge_exit_required", "cancelled_station_takeover",
})


def _lock_error(error, pid):
    """Keep enough evidence for diagnosis without copying arbitrary exception text or paths."""
    cause = error.__cause__
    if str(error) != "window_lock_evidence_unavailable" or not isinstance(cause, OSError):
        return {}
    sources = {f"/proc/{pid}/{kind}/{fd}": f"{kind}/{fd}" for kind in ("fd", "fdinfo")
               for fd in (ARM_LOCK_FD, BODY_LOCK_FD)}
    return dict(lock_errno=cause.errno, bridge_descriptor=sources.get(cause.filename))


def _watch_bridge(folder, original, locks, backup, direct, driver, active, current):
    try:
        proof = locks.verify(bridge=ids(active))
    except ValueError as exc:
        detail = _lock_error(exc, driver.pid)
        fd_gone = (isinstance(exc.__cause__, FileNotFoundError) and detail.get("lock_errno") == errno.ENOENT
                   and detail["bridge_descriptor"])
        # A second race occurs if the child has exited since poll(), and
        # /proc still reports the exact child generation as unreaped.
        zombie = isinstance(exc, UnreapedProcess) and exc.generation == ids(active)
        if not (fd_gone or zombie):
            raise
        # Linux can close the child's FDs before waitpid reports its exit.
        # Publish keeper-only custody FIRST. Both live consumers reject this
        # proof for motion, and the receiver still has no exit.json to return.
        _renew(folder, original, locks.verify(), backup.check())
        print("暂停准入，核对原桥退出。", fd_gone or "unreaped", flush=True)
        _open_for_takeover(folder)
        _require(driver.wait(timeout=.12) == 0, "bridge_exit_unconfirmed")
        direct.verify()
        _check_ordinary(Path.home())
        _registered_receiver(original["receiver"], Path.home() / "robot/grasp")
        _open_for_takeover(folder)
        return True
    _renew(folder, original, proof, current)
    return False


def _foreground(folder, original, locks, backup, direct, release):
    """Never send a signal to a driver, even on timeout or lost host."""
    log = folder / "bridge.log"
    # Foreground Ctrl+C must continue to reach the original child. Only the
    # supervisor handles its own copy. Popen is deliberately not a context
    # manager, to avoid killing the child on exception or timeout.
    with log.open("xb") as output:
        info = os.fstat(output.fileno())
        direct.verify()
        fds = (*locks.pass_bridge_fds(), direct.row["port_fd"])
        driver = subprocess.Popen(["/bin/bash", str(release / "arm-stage"), str(folder)],
                                  stdin=None, stdout=output, stderr=subprocess.STDOUT, close_fds=True,
                                  pass_fds=fds, cwd=release)
    print("原桥前台检查中，原输出同步显示。请勿关闭窗口。", flush=True)
    active = None
    last_check = None
    exiting = False
    settling = False
    # Only after spawning the foreground driver. A caught handler resets on
    # exec, so Ctrl+C could kill an in-flight tmux/ss inspection in this group.
    # SIG_IGN survives exec for those helpers. The driver keeps its own handler.
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with log.open("rb") as reader:
            while True:
                data = reader.read()
                if data:
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                rc = driver.poll()
                if rc is not None:
                    _require(active is not None and rc == 0, "bridge_exit_unconfirmed")
                    exit_record = dict(active, keeper=original["keeper"], returncode=rc,
                                       log_id=[info.st_dev, info.st_ino], observed_ns=time_ns())
                    proof = locks.verify()
                    _renew(folder, original, proof, backup.check())
                    if settling:
                        _verify_exit(folder, original, proof, exit_record)
                        _open_for_takeover(folder)
                    _mark(folder, "exit.json", exit_record)
                    break
                if active is None:
                    active = dict(pid=driver.pid, process_ticks=now_peer(driver.pid)[2])
                if not exiting:
                    try:
                        if last_check is None or monotonic() - last_check > .12:
                            check = "direct"
                            direct.verify()
                            check = "ordinary"
                            _check_ordinary(Path.home())
                            check = "receiver"
                            _registered_receiver(original["receiver"], Path.home() / "robot/grasp")
                            last_check = monotonic()
                        check = "host"
                        _require(not any(_gate_closed(folder, x) for x in ("revoked.json", "stop.request")),
                                 "host_interrupted")
                        check = "backup"
                        current = backup.check()
                        # Before exec the inherited descriptions have not yet
                        # moved to 7/8. The driver publishes its mapped marker.
                        check = "bridge_locks"
                        if _gate_closed(folder, "mapped.json"):
                            _require(_matches(_load(folder, "mapped.json"), **active, ref=original["ref"]),
                                     "unknown_bridge_process")
                            settling = _watch_bridge(folder, original, locks, backup, direct, driver, active, current)
                            if settling:
                                continue
                    except (ValueError, OSError, subprocess.SubprocessError) as exc:
                        # A concurrent clean exit cannot excuse other failed checks.
                        exiting = True
                        reason = type(exc).__name__
                        code = str(exc) if type(exc) is ValueError and str(exc) in _INSPECTION_CODES else reason
                        detail = _lock_error(exc, driver.pid) if check == "bridge_locks" else {}
                        _mark(folder, "interrupted.json", dict(ref=original["ref"], reason=reason,
                                                              check=check, code=code, recorded_ns=time_ns(), **detail))
                        print("持续排他中断，停止新请求。保留原桥，按现场安全流程接管。", flush=True)
                sleep(.025)
        print("原桥已退出，等待接收端核对空手与交还证据。", flush=True)
        while True:
            current = backup.check()
            proof = locks.verify()
            _renew(folder, original, proof, current)
            if _gate_closed(folder, "release-request.json"):
                request = _ready_to_release(folder, original, proof, exit_record)
                _release(folder, original, locks, backup, direct, request)
                return
            if _gate_closed(folder, "revoked.json"):
                raise ValueError("manual_takeover_required")
            sleep(.03)
    finally:
        signal.signal(signal.SIGINT, previous)


def _retain_on_loss(folder, original, locks, direct):
    """No automatic recovery when backup custody cannot be relied upon."""
    with suppress(OSError, ValueError):
        _mark(folder, "interrupted.json", dict(ref=original["ref"], reason="manual_takeover_required",
                                              recorded_ns=time_ns()))
    with suppress(OSError):
        print("交还中断。保留剩余控制资源，需现场安全接管并按原号复核。", flush=True)
    # Keep strong references even if only some resources are still held.
    while locks is not None and direct is not None:
        with suppress(KeyboardInterrupt):
            sleep(1)


def supervise(folder, manifest, release, files, confirm):
    """Future, interactive site call only. No fallback to an unguarded driver."""
    from .fixed_lock_backup import LockBackup
    from .fixed_launch import DirectLaunch
    home = Path.home()
    owner = _load(folder, "receiver.json")
    _require(_matches(owner, manifest=manifest, directory=_private(folder), clock_id=workstation_clock_id())
             and owner["purpose"] in ("observe", "transfer") and not _gate_closed(folder, "keeper.json"),
             "wrong_or_reused_station_window")
    _registered_receiver(owner["receiver"], home / "robot/grasp")
    _open_for_takeover(folder)
    confirm(owner, "reserve")
    _open_for_takeover(folder)
    _mark(folder, "keeper-claim.json", dict(ref=owner["ref"], pid=os.getpid()))
    locks = direct = None
    try:
        locks = WindowLocks.acquire(role_paths())
        direct = DirectLaunch.acquire()
        original = dict(owner, **{k:v for k,v in locks.verify().items() if k not in owner},
                        direct=direct.row,
                        driver_files={name: value for name, value in files.items()
                                      if name.startswith("grasp/")})
        _check_ordinary(home)
        _prerequisites(home, folder)
        _open_for_takeover(folder)
        confirm(owner, "takeover")
        _check_onboard_navigation()
        _registered_receiver(owner["receiver"], home / "robot/grasp")
        _check_ordinary(home)
        _open_for_takeover(folder)
        _require(not os.path.lexists(home / "robot/grasp/.arm.sock"), "old_arm_endpoint_present")
        _mark(folder, "keeper.json", original)
        backup = LockBackup.start(folder, original)
    except BaseException:
        if direct is not None:
            direct.close()
        if locks is not None:
            locks.close()
        if not _gate_closed(folder, "keeper.json"):
            _mark(folder, "unused.json", dict(ref=owner["ref"], pid=os.getpid()))
        raise
    try:
        _foreground(folder, original, locks, backup, direct, release)
    except BaseException:
        if not locks.closed:
            _retain_on_loss(folder, original, locks, direct)
        raise
