"""A single local operator window backed by an independent foreground keeper."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
from time import monotonic, time_ns, sleep
from uuid import uuid4

from core.structured_output import strict_json
from scene_memory.fixed_trial import bridge_identity, digest, transfer_id
from scene_memory.fixed_window_evidence import managed_start, managed_finish, confirm_reserved_dashboard
from scene_memory.fixed_window_locks import _process_ticks, read_window_locks, read_window_absence
from scene_memory.g1config_status import review_g1config_status
from scene_memory.v6_log import _require, _matches
from .fixed_heartbeat import read_current
from .read_status import LEGACY_CARRY, _carry_path, read_snapshot, workstation_clock_id


def _mark(folder, name, row):
    """Publish an entire record at once to readers in the other terminal."""
    if os.name == "posix":
        from .fixed_lock_backup import _mark as publish
    else:
        from scene_memory.fixed_guard import _mark as publish
    publish(folder, name, row)


def now_peer(pid=None):
    pid = os.getpid() if pid is None else pid
    return pid, (Path("/proc") / str(pid)).stat().st_uid, _process_ticks(pid)


def role_paths():
    carry = _carry_path(Path.home() / "robot/g1config")
    return dict(arm=carry / "arm.lock", nav=carry / "nav.lock", body=Path("/tmp/psi0-sonic-collect.lock"))


def _load(folder, name):
    p = folder / name
    info = p.lstat()
    linked = info.st_nlink == 1
    if info.st_nlink == 2:
        try:
            linked = os.path.samestat(info, (folder / f".{name}.pending").lstat())
        except FileNotFoundError:
            latest = p.lstat()
            linked = latest.st_nlink == 1 and os.path.samestat(info, latest)
    _require(stat.S_ISREG(info.st_mode) and linked and 0 < info.st_size < 4_194_304
             and info.st_uid == os.geteuid() and not info.st_mode & 0o022 and p.resolve() == p,
             "untrusted_station_record")
    return strict_json(p.read_bytes())


def _private(folder):
    info = folder.lstat()
    _require(folder.resolve() == folder and stat.S_ISDIR(info.st_mode)
             and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.geteuid(),
             "station_directory_not_private")
    return [info.st_dev, info.st_ino]


def _read_preflight(folder, ref):
    host = folder / ("host-" + digest([ref, "fixed"])[:32])
    _private(host)
    _require(list(folder.glob("host-*")) == [host]
             and {item.name for item in host.iterdir()} == {"host.json", "preflight.json"}
             and _matches(_load(host, "host.json"), run_id=ref, task_id="fixed", model_requests=0),
             "original_preapproval_required")
    checkpoint = _load(host, "preflight.json")
    checksum = checkpoint.pop("sha256")
    state = checkpoint["state"]
    _require(digest(checkpoint) == checksum and _matches(state, run_id=ref, task_id="fixed"),
             "original_preapproval_required")
    if state["status"] == "waiting_approval":
        _require(_matches(state["pending"], kind="approval", skill="fixed_transfer"),
                 "original_preapproval_required")
    return checksum, state


def _pending_approval(folder, ref):
    checksum, state = _read_preflight(folder, ref)
    _require(state["status"] == "waiting_approval", "original_preapproval_required")
    return checksum


def _inspect_failed_preflight(folder, owner, failure):
    """A closed, rejected first view is not an approval or a timing trial."""
    ref = owner["ref"]
    checksum, state = _read_preflight(folder, ref)
    if state["status"] != "waiting_approval":
        calls = state["calls"]
        _require(owner["purpose"] == "observe"
                 and failure.get("reason") in ("fixed_binding_unconfirmed", "cup_context_unavailable")
                 and _matches(state, status="paused_missing_evidence", calls_made=1,
                              observations_made=0, observations=[], scene_version=0, plan=None, steps=None)
                 and _matches(state["pending"], kind="missing")
                 and set(calls) == {"fixed.c0001"}
                 and _matches(calls["fixed.c0001"], call_id="fixed.c0001", skill="observe",
                              role="observe", status="rejected", seq=1, target_call_id=None)
                 and not any(folder.glob("transfer-*"))
                 and not any(os.path.lexists(folder / n) for n in
                             ("parent.json", "guard-open.json", "guard-checked.json"))
                 and _closed_status(folder) == "closed"
                 and _matches(_load(folder, "keeper.json"), ref=ref, purpose="observe")
                 and _matches(_load(folder, "released.json"), ref=ref, source="no_send_empty_return"),
                 "unconfirmed_first_observation")
    return checksum, state["status"]


def _review_before_approval(folder, operator):
    """Only the interrupted, never approved observation can be reviewed here.

    This is a retrospective check. It cannot replace a live managed handback,
    signal a process, remove an endpoint, or make the old window executable.
    """
    owner = _load(folder, "receiver.json")
    ref = owner["ref"]
    _require(_matches(owner, operator=operator, purpose="observe", directory=_private(folder))
             and not any(os.path.lexists(folder / n) for n in (
                 "closed.json", "unused.json", "released.json", "release-request.json", "stop.request",
                 "parent.json", "guard-open.json", "guard-checked.json", "lock-backup-exit.json"))
             and not any(folder.glob("transfer-*")), "not_interrupted_preapproval_observation")
    checksum = _pending_approval(folder, ref)
    _require(_matches(_load(folder, "observation-failed.json"), ref=ref), "different_interrupted_observation")
    return dict(_interruption_exit(folder, owner), preflight_sha256=checksum, status="interrupted_before_approval")


def _review_selection_timeout(folder, operator):
    """Review only an observation that timed out before either child was registered."""
    from scene_memory.topagent_fixed import inspect_fixed_host

    archive = _archive_digest(folder)
    owner = _load(folder, "receiver.json")
    ref = owner["ref"]
    _require(_matches(owner, purpose="observe", operator=operator, directory=_private(folder)),
             "different_timeout_observation")
    parent = _load(folder, "parent.json")
    host = folder / ("host-" + digest([ref, "fixed"])[:32])
    trial = folder / transfer_id(parent["parent"])
    _private(host)
    _private(trial)
    allowed = {"receiver.json", "keeper-claim.json", "keeper.json", "lock-backup-original.json",
               "lock-backup-ready.json", "mapped.json", "bridge.json", "bridge.log", "attached.json",
               "current.json", "view1", "view2", "camera_diagnostics.jsonl", "parent.json",
               "guard-open.json", host.name, trial.name, "observation-failed.json", "interrupted.json",
               "revoked.json", "exit.json"}
    _require({p.name for p in folder.iterdir()} <= allowed
             and {p.name for p in host.iterdir()} == {"host.json", "preflight.json", "pending.json", "paused.json"}
             and {p.name for p in trial.iterdir()} - {"camera_diagnostics.jsonl"} ==
             {"run.json", "host-approval.json", "guard-bound.json", "view1", "pause.json"}
             and (trial / "view1").is_dir() and not any((trial / "view1").iterdir()),
             "conflicting_observation_evidence")
    report = inspect_fixed_host(_load(host, "paused.json"), folder)
    grasp, place = report["children"]
    _require(_matches(report, parent=parent["parent"], status="paused", reason="preview_timeout",
                      stage="view1", operator=operator, run_id=ref, receiver_guard="hold", query=None,
                      receipts=[], quarantined_replies=0, control_returned=None, resume_allowed=False,
                      retry_allowed=False, host_return_recorded=False)
             and all(_matches(child, registered=False, dispatched=False, boundary=False, completed=None)
                     for child in (grasp, place))
             and _matches(parent, ref=ref, bridge_ref=bridge_identity(_load(folder, "attached.json")["bridge"])),
             "not_unsubmitted_selection_timeout")
    guard = _load(trial, "guard-bound.json")
    _require(guard == _load(folder, "guard-open.json")
             and _matches(guard, managed=True, bridge_mode="standby", parent=report["parent"], exclusion_ref=ref,
                          sender=owner["receiver"], listener=owner["receiver"], bridge_ref=parent["bridge_ref"],
                          direct_sha256=digest(_load(folder, "keeper.json")["direct"]),
                          approval_sha256=digest(report["parent_approval"]))
             and parent["approval_sha256"] == guard["approval_sha256"]
             and _load(trial, "host-approval.json") == report["parent_approval"],
             "different_timeout_approval")
    pause = _load(trial, "pause.json")
    failure = _load(folder, "observation-failed.json")
    _require(_matches(pause, reason="preview_timeout", stage="view1", intervention_ref=None)
             and _matches(failure, ref=ref, error="ValueError", reason="preview_timeout")
             and guard["recorded_ns"] <= pause["recorded_ns"] <= failure["at"]
             <= _load(folder, "revoked.json")["at"] < _load(folder, "exit.json")["observed_ns"],
             "different_timeout_sequence")
    exited = _interruption_exit(folder, owner, selection_timeout=True)
    _require(archive == _archive_digest(folder), "interruption_evidence_changed")
    return dict(exited, status="interrupted_selection_timeout", records_sha256=archive)


def _interruption_exit(folder, owner, *, retired=None, denied=False, selection_timeout=False,
                       receiver_abort=False, failure_kind=None):
    from scene_memory import field_cup_return as native
    from scene_memory.fixed_bridge import finish_bridge
    from .fixed_launch import check_stack_absent
    from .fixed_service import require_vacant_endpoints

    ref, dex = owner["ref"], Path.home() / "robot/grasp"
    original = _load(folder, "keeper.json")
    backup = _load(folder, "lock-backup-ready.json")
    # Joint termination can leave no parent-loss record. Verify all processes
    # are gone and require the precise bridge trace for this failure class.
    _require(failure_kind is None or failure_kind in _REPLY_INTERRUPTS, "unknown_grasp_failure")
    joint_exit = denied or selection_timeout or receiver_abort or failure_kind is not None
    if joint_exit:
        _require(sum((denied, selection_timeout, receiver_abort, failure_kind is not None)) == 1 and retired is None
                 and owner["purpose"] == ("observe" if selection_timeout else "transfer")
                 and not os.path.lexists(folder / "lock-backup-hold.json")
                 and original["clock_id"] == workstation_clock_id(),
                 "different_rejected_shutdown")
    else:
        held = _load(folder, "lock-backup-hold.json")
        _require(_matches(held, ref=ref, original_sha256=digest(original), backup_pid=backup["backup"]["pid"],
                          status="manual_safety_takeover_required", reason="lock_backup_parent_changed"),
                 "different_interrupted_observation")
    _require(_matches(original, **owner) and original == _load(folder, "lock-backup-original.json")
             and _matches(backup, ref=ref, keeper=original["keeper"], original_sha256=digest(original),
                          status="backup_holding", clock_id=original["clock_id"])
             and _matches(_load(folder, "interrupted.json"), ref=ref)
             and (not os.path.lexists(folder / "revoked.json") if receiver_abort
                  else _matches(_load(folder, "revoked.json"), ref=ref)),
             "different_interrupted_observation")
    attachment = _load(folder, "attached.json")
    initial, exited = attachment["bridge"], _load(folder, "exit.json")
    bridge = dict(pid=initial["pid"], process_ticks=initial["process_ticks"], keeper=original["keeper"])
    _require(attachment["ref"] == ref and _matches(initial, managed=True, exclusion_ref=ref, run_id=ref,
             task_id="fixed", keeper=original["keeper"], reserved_locks=original["locks"],
             reserved_fds=original["keeper_fds"], clock_id=owner["clock_id"])
             and _matches(_load(folder, "bridge.json"), **bridge, ref=ref, gate_installed=True)
             and _matches(exited, **bridge, returncode=0, log_id=initial["log_id"])
             and initial["start_ns"] < exited["observed_ns"]
             and (joint_exit or exited["observed_ns"] <= held["recorded_ns"]),
             "original_bridge_exit_required")
    log = folder / "bridge.log"
    if joint_exit:
        from scene_memory.fixed_window_evidence import STANDBY_START, _IDLE_EXIT, _log_bytes
        prefix = STANDBY_START + b"\n"
        _require(_matches(initial, purpose=owner["purpose"], call_id="check", source="bridge_stdout",
                          bridge_mode="standby", bridge_phase="idle", offset=len(prefix),
                          prefix_sha256=sha256(prefix).hexdigest())
                 and backup["recorded_ns"] <= initial["start_ns"], "wrong_rejected_bridge")
        size = log.lstat().st_size if failure_kind else len(prefix) + len(_IDLE_EXIT)
        raw, stamp = _log_bytes(log, log_id=initial["log_id"], owner=os.geteuid(), size=size)
        _require(_interrupted_bridge_log(raw, initial, exited, failure_kind,
                                         interrupted_ns=_load(folder, "interrupted.json").get("recorded_ns"))
                 and stamp >= initial["start_ns"]
                 and (not (receiver_abort or failure_kind) or stamp <= exited["observed_ns"]),
                 "active_bridge_exit_not_proven" if failure_kind in _ACTIVE_INTERRUPTS
                 else "bridge_publication_not_excluded")
    else:
        end = finish_bridge(dex, initial, initial, log_path=log)
        _require("reason" not in end and end["lines"] == [native.ZERO, native.EXIT]
                 and end["end_offset"] <= 1_000_000, "original_zero_and_exit_required")
        raw = log.read_bytes()
        _require(len(raw) == end["end_offset"] and raw[initial["offset"]:] ==
                 (native.ZERO + "\n" + native.EXIT + "\n").encode()
                 and sha256(raw[:initial["offset"]]).hexdigest() == initial["prefix_sha256"],
                 "original_bridge_log_changed")
    for pid in (owner["receiver"][0], original["keeper"]["pid"], backup["backup"]["pid"], initial["pid"]):
        _require(type(pid) is int and pid > 0, "invalid_interrupted_process")
        try:
            (Path("/proc") / str(pid)).stat()
        except FileNotFoundError:
            continue
        _require(not idle and owner["purpose"] == "transfer" and pid == original["keeper"]["pid"]
                 and _terminated_keeper((Path("/proc") / str(pid) / "stat").read_bytes(), original["keeper"]),
                 "previous_station_process_present")
    require_vacant_endpoints(dex)
    check_stack_absent(original["direct"])
    extra = {}
    if retired is not None:
        from scene_memory.fixed_window_locks import review_relocated_channels
        # Migration is a property of the separately reviewed archive, never
        # a fallback for failed live lock checks or a changed boot generation.
        _require(owner["purpose"] == "transfer" and retired == LEGACY_CARRY, "unexpected_retired_channels")
        extra["channel_review"] = review_relocated_channels(role_paths(), original, dex.parent / retired)
    else:
        confirm_absence(original, read_window_absence(role_paths(), original))
    return dict(previous=folder.name, ref=ref, operator=owner["operator"], **extra,
                keeper_sha256=digest(original), log_sha256=sha256(raw).hexdigest(), exit_sha256=digest(exited),
                control_returned=None, retry_allowed=False)


def _terminated_keeper(raw, keeper):
    """Only the exact, unreaped keeper that already exited on SIGTERM."""
    fields = raw.rsplit(b") ", 1)[-1].split()
    return (raw.startswith(str(keeper["pid"]).encode() + b" (") and len(fields) >= 50
            and fields[0] == b"Z" and fields[19] == str(keeper["process_ticks"]).encode()
            and fields[49] == b"15")


def _archive_digest(folder):
    files = {}
    for p in folder.rglob("*"):
        info = p.lstat()
        _require(p.resolve() == p and (stat.S_ISDIR(info.st_mode) or
                 (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size < 4194304)),
                 "untrusted_station_record")
        if stat.S_ISREG(info.st_mode):
            files[p.relative_to(folder).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return digest(files)


def _warning_time(line):
    warning = re.fullmatch(
        rb"([0-9]{10})\.([0-9]{6}) \[0\]        tev: ddsi_udp_conn_write to "
        rb"udp/192\.0\.2\.10:7410 failed with retcode -1\n", line)
    if warning:
        return int(warning[1]) * 10**9 + int(warning[2]) * 1000
    return None


def _idle_log(raw, bridge, exited, planning_failure):
    """Offline exit evidence only. Never filter the running bridge or its saved bytes."""
    from scene_memory.fixed_window_evidence import STANDBY_START, _IDLE_EXIT
    prefix = STANDBY_START + b"\n"
    if raw == prefix + _IDLE_EXIT:
        return True
    if not planning_failure or not raw.startswith(prefix) or not raw.endswith(_IDLE_EXIT):
        return False
    lines = raw[len(prefix):-len(_IDLE_EXIT)].splitlines(keepends=True)
    if len(lines) != 2:
        return False
    previous = bridge["start_ns"]
    for line in lines:
        stamp = _warning_time(line)
        if stamp is None or not previous < stamp < exited["observed_ns"]:
            return False
        previous = stamp
    return True


_GRASP_FAILURES = {
    "planning_failure": "无可行路径 · 腕部调整余量不足",
    "active_record_failure": "untrusted_station_record",
}
_CANCELLED_PLACE = "cancelled_before_place"
_PLACE_TIMEOUT = "place_timeout"
_HANDOFF = "handoff_after_place"
_PLACED_CALLS = (_PLACE_TIMEOUT, _HANDOFF)
_RETURNED_GRASPS = (_CANCELLED_PLACE, *_PLACED_CALLS)
_ACTIVE_INTERRUPTS = ("active_record_failure", *_RETURNED_GRASPS)
_REPLY_INTERRUPTS = (*_GRASP_FAILURES, *_RETURNED_GRASPS)
_GRASP_INTERRUPTS = ("receiver_abort", *_REPLY_INTERRUPTS)


def _interrupted_bridge_log(raw, bridge, exited, kind, *, interrupted_ns=None):
    if kind in _ACTIVE_INTERRUPTS:
        from scene_memory.fixed_window_evidence import STANDBY_START, _HELD, _CYCLE, _EXIT
        if kind == _HANDOFF:
            return raw == STANDBY_START + b"\n" + _CYCLE + _EXIT
        prefix = STANDBY_START + b"\n" + _HELD
        if kind == _PLACE_TIMEOUT:
            # Only the single recorded transport warning *after* interruption.
            if not raw.startswith(prefix) or not raw.endswith(_EXIT):
                return False
            stamp = _warning_time(raw[len(prefix):-len(_EXIT)])
            return (stamp is not None and type(interrupted_ns) is int
                    and bridge["start_ns"] < interrupted_ns < stamp < exited["observed_ns"])
        return raw == prefix + _EXIT
    return _idle_log(raw, bridge, exited, kind == "planning_failure")


def _incident_kind(row):
    handoff = _matches(row, status="interrupted_handoff_after_place", query=None)
    if (_matches(row, status="interrupted_handoff_after_place" if handoff else "interrupted_place_timeout",
                 dispatched=True, accepted=True if handoff else None, completed=True if handoff else None,
                 physical_result_verified=False, place_dispatched=True, retry_allowed=False, control_returned=None)
            and _matches(row.get("last_grasp"), run_id=row.get("ref"), task_id="fixed")
            and _matches(row.get("last_place" if handoff else "query"), run_id=row.get("ref"), task_id="fixed")):
        grasp, place = row["last_grasp"], row["last_place" if handoff else "query"]
        namespace = grasp.get("call_id")
        if (isinstance(namespace, str) and re.fullmatch(r"transfer-[0-9a-f]{32}\.grasp", namespace)
                and _matches(grasp, invocation_ref=namespace + ".invoke")):
            target = namespace.removesuffix(".grasp") + ".place"
            if _matches(place, call_id=target, invocation_ref=target + ".invoke"):
                return _HANDOFF if handoff else _PLACE_TIMEOUT
        return None
    if (_matches(row, status="interrupted_grasp_" + _CANCELLED_PLACE, dispatched=True,
                 accepted=True, completed=True, physical_result_verified=False,
                 place_dispatched=False, query=None, retry_allowed=False, control_returned=None)
            and _matches(row.get("last_grasp"), run_id=row.get("ref"), task_id="fixed")):
        return _CANCELLED_PLACE
    for kind in ("receiver_abort", *_GRASP_FAILURES):
        if (_matches(row, status="interrupted_grasp_" + kind, dispatched=True)
                and row.get("accepted") is None and row.get("completed") is None):
            return kind
    if _matches(row, status="interrupted_grasp_submit", dispatched=None):
        return "expired"
    if _matches(row, status="rejected_grasp_admission", dispatched=True):
        return "denied"
    return None


def _incident_call(row):
    # Returned calls are historical identities, never pending queries.
    return row[{_CANCELLED_PLACE: "last_grasp", _HANDOFF: "last_place"}.get(_incident_kind(row), "query")]


def _quarantined_reply(folder, t, grasp, boundary, *, read, failure_kind=None):
    """Match a specific refusal or an exact failure with its own receiver record."""
    invocation = grasp["invocation_ref"]
    service = read(t, "grasp-service.json")
    dispatch = read(t, "grasp-dispatch.json")
    pause = read(t, "pause.json")
    line = (t / "grasp.line").read_bytes()
    checksum = sha256(line).hexdigest()
    failures = list(t.glob("quarantine-*.json"))
    _require(len(failures) == 1, "different_rejection_reply")
    name = failures[0].stem
    expected = {"run.json", "view1", "host-approval.json", "guard-bound.json", "pause.json",
                "grasp.json", "grasp-registration.json", "grasp-boundary.json", "grasp-wire.json",
                "grasp-dispatch.json", "grasp-service.json", "grasp.line",
                name + ".json", name + ".stdout", name + ".stderr"}
    result = dict(finished=True, status="failed", verified=False, error="fixed_request_not_admitted")
    if failure_kind is not None:
        expected.add("grasp-receiver-return.json")
        request = grasp["request"]
        result.update(action="grasp", hand="right", completed_hands=[], frame=request["frame"],
                      error=_GRASP_FAILURES[failure_kind])
        observed = read(t, "grasp-receiver-return.json")
        _require(_matches(request, action="grasp", hand="right", method="auto")
                 and _matches(observed, invocation_ref=invocation,
                              binding_sha256=digest(read(t, "guard-bound.json")))
                 and digest(observed["result"]) == digest(result)
                 and set(observed) == {"invocation_ref", "binding_sha256", "result"}
                 and pause["parent"] == read(folder, "parent.json")["parent"]
                 and 0 <= grasp["at_write_s"] - grasp["frame_stamp_s"] <= .25,
                 "different_grasp_planning_result")
    _require({p.name for p in t.iterdir()} - {"camera_diagnostics.jsonl"} == expected,
             "conflicting_grasp_evidence")
    failure = read(t, name + ".json")
    _require(_matches(dispatch, request=grasp["request"], invocation_ref=invocation,
                      sent_ns=grasp["sent_ns"], boundary_sha256=digest(boundary))
             and _matches(service, invocation_ref=invocation, line_sha256=checksum, stdout_sha256=checksum)
             and line == (t / (name + ".stdout")).read_bytes()
             and (t / (name + ".stderr")).read_bytes() == b""
             and digest(strict_json(line)) == digest(result)
             and _matches(failure, invocation_ref=invocation, request=grasp["request"],
                          stage="quarantined", exit_code=1)
             and _matches(pause, reason="missing_guarded_service_result", stage="grasp-reply",
                          intervention_ref=None)
             and boundary["checked_ns"] <= dispatch["at_write_ns"] <= dispatch["sent_ns"]
             <= service["received_ns"] <= pause["recorded_ns"] <= failure["received_ns"]
             <= read(folder, "revoked.json")["at"] < read(folder, "exit.json")["observed_ns"],
             "different_rejection_reply")


def _review_expired_grasp(folder, operator, *, retired=None):
    return _review_interrupted_grasp(folder, operator, retired=retired, denied=False)


def _bound_grasp(folder, t, owner, parent, report, *, read):
    from scene_memory.fixed_sender import _review_wire

    ref, grasp = owner["ref"], report["children"][0]
    boundary = read(t, "grasp-boundary.json")
    guard = read(t, "guard-bound.json")
    wire = _review_wire(t, dict(grasp, no_send=False, station_exclusion_ref=ref), boundary)
    _require(guard == read(folder, "guard-open.json")
             and _matches(guard, managed=True, parent=report["parent"], exclusion_ref=ref,
                          sender=owner["receiver"], listener=owner["receiver"], bridge_ref=parent["bridge_ref"],
                          direct_sha256=digest(read(folder, "keeper.json")["direct"]),
                          approval_sha256=digest(report["parent_approval"]))
             and boundary["approval"] == report["parent_approval"]
             and parent["approval_sha256"] == guard["approval_sha256"]
             and wire["receiver_binding"] == digest(guard)
             and _matches(boundary["ownership"], no_send=False), "different_grasp_registration")
    return boundary


def _receiver_abort_evidence(folder, operator, *, read=None):
    return _interrupted_grasp_evidence(folder, operator, read=read, kind="receiver_abort")


def _returned_grasp_evidence(folder, t, report, *, read, kind):
    """Completed native right-cup grasp before a narrowly classified interruption.

    The historical holding declaration does not certify the physical outcome.
    This check alone never certifies bridge exit or grants a new window.
    """
    grasp, place = report["children"]
    expected = {"run.json", "view1", "view2", "host-approval.json", "guard-bound.json",
                "pause.json", "holding.json", "camera_diagnostics.jsonl", "grasp.json",
                "grasp-registration.json", "grasp-boundary.json", "grasp-wire.json",
                "grasp-dispatch.json", "grasp-service.json", "grasp.line", "grasp-exit.json",
                "grasp-receiver.json", "grasp-receiver-return.json", "grasp.stdout", "grasp.stderr"}
    if kind in _PLACED_CALLS:
        _place_evidence(folder, t, report, read=read, expected=expected, kind=kind)
    else:
        _require(kind == _CANCELLED_PLACE and not any((t / "view2").iterdir())
                 and _matches(report, stage="view2", reason="cancelled", last_hand_state="holding",
                              last_call_id=grasp["call_id"], query=None, quarantined_replies=0)
                 and _matches(read(t, "pause.json"), reason="cancelled", stage="view2"),
                 "different_cancelled_place")
    _require({p.name for p in t.iterdir()} == expected, "conflicting_place_evidence")
    request = grasp["request"]
    call = dict(run_id=report["run_id"], task_id="fixed", call_id=grasp["call_id"],
                invocation_ref=grasp["invocation_ref"])
    held = read(t, "holding.json")
    pause = read(t, "pause.json")
    result = dict(action="grasp", hand="right", finished=True, status="completed", verified=False,
                  completed_hands=["right"], frame=request["frame"], holding_arms=True)
    line = (t / "grasp.line").read_bytes()
    checksum = sha256(line).hexdigest()
    service = read(t, "grasp-service.json")
    method = "side" if kind in _PLACED_CALLS else "auto"
    _require(_matches(report, physical_result_verified=False)
             and _matches(grasp, accepted=True, completed=True)
             and _matches(request, action="grasp", hand="right", method=method)
             and 0 <= grasp["at_write_s"] - grasp["frame_stamp_s"] <= .25
             and len(report["receipts"]) == (2 if kind == _HANDOFF else 1)
             and _matches(report["receipts"][0], **call, native_completed=True, call_link_verified=True,
                          status="needs_independent_effect", physical_result_verified=False,
                          native_status="completed", reply_sha256=checksum)
             and _matches(service, invocation_ref=call["invocation_ref"], line_sha256=checksum,
                          stdout_sha256=checksum)
             and digest(read(t, "grasp-receiver-return.json")) == digest(dict(
                 invocation_ref=call["invocation_ref"], binding_sha256=digest(read(t, "guard-bound.json")),
                 result=result))
             and digest(strict_json(line)) == digest(result) and line == (t / "grasp.stdout").read_bytes()
             and (t / "grasp.stderr").read_bytes() == b""
             and _matches(held["operator"], holding_after_call_id=call["call_id"], hand_state="holding",
                          call_id=place["call_id"], hand="right", holding_ref=report["holding_ref"])
             and _matches(pause, parent=report["parent"], intervention_ref=None)
             and grasp["sent_ns"] <= service["received_ns"] <= report["receipts"][0]["completed_ns"]
             <= held["recorded_ns"] <= pause["recorded_ns"] <= read(folder, "revoked.json")["at"],
             "different_returned_grasp")
    return call


def _place_evidence(folder, t, report, *, read, expected, kind):
    """Recheck the original side placement, preserving the distinction between reply and effect."""
    from scene_memory.fixed_sender import _review_wire

    grasp, place = report["children"]
    ref, invocation = report["run_id"], place["invocation_ref"]
    expected.update({"place.json", "place-registration.json", "place-wire.json", "place-boundary.json",
                     "place-dispatch.json", "place-plan.json", "place-receiver-return.json",
                     "place-service.json", "place.line"})
    view = t / "view2"
    _require({p.name for p in view.iterdir()} == {"camera.json", "capture.json", "color.jpg", "depth-002.png"}
             and all(p.is_file() for p in view.iterdir())
             and _matches(read(folder, "receiver.json"), grasp_method="side")
             and _matches(read(t, "run.json"), method="side")
             and _matches(report, last_call_id=place["call_id"], last_hand_state="unknown")
             and _matches(place, no_send=False, station_exclusion_ref=ref)
             and 0 <= place["at_write_s"] - place["frame_stamp_s"] <= .25, "different_side_place")
    request = place["request"]
    boundary = read(t, "place-boundary.json")
    binding = digest(read(t, "guard-bound.json"))
    wire = _review_wire(t, dict(place), boundary)
    saved = read(t, "place-plan.json")
    plan = saved["plan"]
    _require(_matches(request, action="place", hand="right", run_id=ref, call_id=place["call_id"])
             and _matches(plan, **{k: request[k] for k in ("action", "hand", "frame", "x", "y")})
             and _matches(plan["carry"], kind="side") and plan["steps"]
             and _matches(saved, invocation_ref=invocation, binding_sha256=binding,
                          place_plan_sha256=digest(plan))
             and wire["receiver_binding"] == binding and boundary["approval"] == report["parent_approval"]
             and _matches(boundary["ownership"], no_send=False), "different_side_place_plan")
    if kind == _HANDOFF:
        expected.update({"place-exit.json", "place-receiver.json", "place.stdout", "place.stderr"})
        _handoff_receipt(folder, t, report, read=read, boundary=boundary)
        return
    failures = list(t.glob("quarantine-*.json"))
    _require(len(failures) == 1, "different_place_quarantine")
    name = failures[0].stem
    expected.update({name + ".json", name + ".stdout", name + ".stderr"})
    _require(_matches(report, stage="place-reply", reason="missing_guarded_service_result", quarantined_replies=1)
             and _matches(report["query"], run_id=ref, task_id="fixed", call_id=place["call_id"],
                          invocation_ref=invocation), "different_place_timeout")
    result = dict(action="place", hand="right", finished=True, status="timeout", verified=False,
                  completed_hands=[], frame=request["frame"], estimated_depth=False, estimated_object=False,
                  error="关节未跟上目标，已请求保持")
    line = (t / "place.line").read_bytes()
    checksum = sha256(line).hexdigest()
    dispatch, service = read(t, "place-dispatch.json"), read(t, "place-service.json")
    pause, failure = read(t, "pause.json"), read(t, name + ".json")
    _require(digest(read(t, "place-receiver-return.json")) == digest(dict(
                 invocation_ref=invocation, binding_sha256=binding, result=result, place_plan_sha256=digest(plan)))
             and digest(strict_json(line)) == digest(result)
             and _matches(service, invocation_ref=invocation, line_sha256=checksum, stdout_sha256=checksum)
             and line == (t / (name + ".stdout")).read_bytes() and (t / (name + ".stderr")).read_bytes() == b""
             and _matches(failure, invocation_ref=invocation, request=request, stage="quarantined", exit_code=1)
             and _matches(pause, stage="place-reply", reason="missing_guarded_service_result")
             and _matches(dispatch, request=request, invocation_ref=invocation,
                          sent_ns=place["sent_ns"], boundary_sha256=digest(boundary))
             and grasp["sent_ns"] < read(t, "holding.json")["recorded_ns"] <= boundary["checked_ns"]
             <= dispatch["at_write_ns"] <= dispatch["sent_ns"] <= dispatch["recorded_ns"]
             <= service["received_ns"] <= pause["recorded_ns"] <= failure["received_ns"]
             <= read(folder, "revoked.json")["at"], "different_quarantined_place_timeout")


def _handoff_receipt(folder, t, report, *, read, boundary):
    # inspect_fixed_host has already replayed the sender, service and receiver.
    place = report["children"][1]
    dispatch = read(t, "place-dispatch.json")
    pause = read(t, "pause.json")
    result = read(t, "place-receiver-return.json")["result"]
    interrupted = read(folder, "interrupted.json")
    _require(_matches(report, stage="handoff", reason="operator_window_interrupted", query=None,
                      quarantined_replies=0, arm_handoff_observed=False)
             and _matches(place, accepted=True, completed=True, holding_ref=report["holding_ref"])
             and _matches(dispatch, request=place["request"], invocation_ref=place["invocation_ref"],
                          sent_ns=place["sent_ns"], boundary_sha256=digest(boundary))
             and _matches(result, action="place", hand="right", finished=True, status="completed",
                          verified=False, completed_hands=["right"], frame=place["request"]["frame"],
                          estimated_depth=False, estimated_object=False, holding_arms=False)
             and len(report["receipts"]) == 2
             and _matches(report["receipts"][1], invocation_ref=place["invocation_ref"],
                          native_completed=True, call_link_verified=True, physical_result_verified=False,
                          status="needs_independent_effect", holding_ref=report["holding_ref"],
                          estimated_depth=False, estimated_object=False)
             and _matches(pause, stage="handoff", reason="operator_window_interrupted")
             and read(t, "holding.json")["recorded_ns"] <= boundary["checked_ns"]
             <= dispatch["at_write_ns"] <= dispatch["sent_ns"] <= dispatch["recorded_ns"]
             <= read(t, "place-service.json")["received_ns"] <= report["receipts"][1]["completed_ns"]
             <= interrupted["recorded_ns"] <= pause["recorded_ns"] <= read(folder, "revoked.json")["at"],
             "different_interrupted_handoff")


def _interrupted_grasp_evidence(folder, operator, *, read=None, kind):
    """Replay an interrupted transfer. No resource/endpoint lookup or authority to continue."""
    from scene_memory.fixed_trial import _load as read_copy
    from scene_memory.topagent_fixed import inspect_fixed_host

    _require(kind in _GRASP_INTERRUPTS, "unknown_grasp_failure")
    has_reply = kind in _REPLY_INTERRUPTS
    if read is None:
        read = read_copy
    archive = _archive_digest(folder)
    owner = read(folder, "receiver.json")
    ref = owner["ref"]
    parent = read(folder, "parent.json")
    host = folder / ("host-" + digest([ref, "fixed"])[:32])
    t = folder / transfer_id(parent["parent"])
    expected = {"receiver.json", "keeper-claim.json", "keeper.json", "lock-backup-original.json",
                "lock-backup-ready.json", "mapped.json", "bridge.json", "bridge.log", "attached.json",
                "current.json", "view1", "view2", "camera_diagnostics.jsonl", "parent.json",
                "guard-open.json", host.name, t.name, "interrupted.json", "exit.json"}
    checkpoints = {"host.json", "preflight.json", "pending.json"}
    if has_reply:
        expected.add("revoked.json")
        checkpoints.add("paused.json")
        _require(_matches(owner.get("panel"), hand="right", noun="cup")
                 and _matches(read(t, "run.json"), run_id=ref, hand="right", operator=operator,
                              managed_window=ref, live_selection=True, wire_required=True),
                 "different_planning_window")
    _require(_matches(owner, purpose="transfer", operator=operator)
             and {p.name for p in folder.iterdir()} == expected
             and {p.name for p in host.iterdir()} == checkpoints
             and (has_reply or {p.name for p in t.iterdir()} == {
                 "camera_diagnostics.jsonl", "run.json", "view1", "host-approval.json", "guard-bound.json",
                 "grasp.json", "grasp-registration.json", "grasp-wire.json", "grasp-boundary.json",
                 "grasp-dispatch.json"}), "conflicting_receiver_abort_evidence")
    for view, depth, inventory in ((folder / "view1", 1, True), (folder / "view2", 2, True),
                                   (t / "view1", 1, False)):
        names = {"camera.json", "capture.json", "color.jpg", f"depth-{depth:03d}.png"}
        if inventory:
            names.add("operator-inventory.json")
        _require({p.name for p in view.iterdir()} == names and all(p.is_file() for p in view.iterdir()),
                 "conflicting_receiver_abort_evidence")
    report = inspect_fixed_host(read(host, "paused.json" if has_reply else "pending.json"), folder)
    reason = "missing_guarded_service_result" if has_reply else "missing_grasp-exit.json"
    grasp, place = report["children"]
    bridge = read(folder, "attached.json")["bridge"]
    placing = kind in _PLACED_CALLS
    place_result = True if kind == _HANDOFF else None
    _require(_matches(report, parent=parent["parent"], run_id=ref, operator=operator, status="paused",
                      host_call_status="pending", receiver_guard="hold", control_returned=None,
                      holding=None, host_return_recorded=False, query_only=True,
                      resume_allowed=False, retry_allowed=False)
             and _matches(grasp, action="grasp", registered=True, boundary=True, dispatched=True,
                          no_send=False, station_exclusion_ref=ref)
             and _matches(place, action="place", registered=placing, boundary=placing, dispatched=placing,
                          accepted=place_result, completed=place_result)
             and _matches(parent, ref=ref, bridge_ref=bridge_identity(bridge)),
             "not_pending_receiver_abort")
    extra = {}
    if kind in _RETURNED_GRASPS:
        last = _returned_grasp_evidence(folder, t, report, read=read, kind=kind)
        extra.update(last_grasp=last, place_dispatched=placing, physical_result_verified=False)
        if kind == _HANDOFF:
            extra["last_place"] = {k: place[k] for k in ("run_id", "task_id", "call_id", "invocation_ref")}
    else:
        _require(_matches(report, stage="grasp-reply", reason=reason, receipts=[],
                          quarantined_replies=int(has_reply), last_hand_state="unknown")
                 and _matches(grasp, accepted=None, completed=None)
                 and _matches(report["query"], run_id=ref, task_id="fixed", call_id=grasp["call_id"],
                              invocation_ref=grasp["invocation_ref"]), "not_pending_receiver_abort")
    boundary = _bound_grasp(folder, t, owner, parent, report, read=read)
    dispatch = read(t, "grasp-dispatch.json")
    interrupted = read(folder, "interrupted.json")
    exited = read(folder, "exit.json")
    keeper = read(folder, "keeper.json")
    backup = read(folder, "lock-backup-ready.json")
    current = read(folder, "current.json")
    raw = (folder / "bridge.log").read_bytes()
    if kind == _HANDOFF:
        # This legacy record predates errno diagnostics. Never classify a new
        # permission or unrelated file error as this retained interruption.
        _require(set(interrupted) == {"ref", "check", "reason", "code", "recorded_ns"}
                 and _matches(interrupted, ref=ref, check="bridge_locks", reason="ValueError",
                          code="window_lock_evidence_unavailable")
                 and _matches(read(folder, "revoked.json"), ref=ref, reason="ValueError")
                 and _matches(boundary["approval"], noun="cup")
                 and _matches(read(folder, "bridge.json"), ref=ref, pid=bridge["pid"],
                              process_ticks=bridge["process_ticks"], keeper=keeper["keeper"], gate_installed=True),
                 "different_handoff_interruption")
    elif has_reply:
        if kind in _GRASP_FAILURES:
            _quarantined_reply(folder, t, grasp, boundary, read=read, failure_kind=kind)
        revoked = read(folder, "revoked.json")
        _require(_matches(interrupted, ref=ref, check="host", reason="ValueError", code="host_interrupted")
                 and _matches(revoked, ref=ref, reason="ValueError")
                 and revoked["at"] <= interrupted["recorded_ns"]
                 and _matches(boundary["approval"], noun="cup"),
                 "different_planning_interruption")
    else:
        _require(_matches(interrupted, ref=ref, check="receiver", reason="FileNotFoundError",
                          code="FileNotFoundError"), "different_receiver_abort_sequence")
    _require(_matches(dispatch, request=grasp["request"], invocation_ref=grasp["invocation_ref"],
                      sent_ns=grasp["sent_ns"], boundary_sha256=digest(boundary))
             and _matches(read(t, "guard-bound.json"), bridge_mode="standby")
             and _matches(bridge, bridge_mode="standby", bridge_phase="idle", purpose="transfer")
             and _matches(read(folder, "mapped.json"), ref=ref, pid=bridge["pid"],
                          process_ticks=bridge["process_ticks"])
             and _matches(read(folder, "keeper-claim.json"), ref=ref, pid=keeper["keeper"]["pid"])
             and _matches(keeper, **owner) and keeper == read(folder, "lock-backup-original.json")
             and _matches(backup, ref=ref, keeper=keeper["keeper"], original_sha256=digest(keeper),
                          status="backup_holding", clock_id=owner["clock_id"])
             and _matches(current, ref=ref, keeper=keeper["keeper"], backup=backup["backup"],
                          locks=keeper["locks"], keeper_fds=keeper["keeper_fds"], body_mode="WRITE",
                          body_other_readers=[], nav_absent_from_bridge=False, bridge=None,
                          clock_id=owner["clock_id"], status="keeper_observed")
             and _matches(exited, pid=bridge["pid"], process_ticks=bridge["process_ticks"],
                          returncode=0, log_id=bridge["log_id"], keeper=keeper["keeper"])
             and _interrupted_bridge_log(raw, bridge, exited, kind, interrupted_ns=interrupted["recorded_ns"])
             and backup["recorded_ns"] <= bridge["start_ns"] <= boundary["checked_ns"]
             <= dispatch["at_write_ns"] <= dispatch["sent_ns"] <= dispatch["recorded_ns"]
             <= interrupted["recorded_ns"] < exited["observed_ns"] <= current["observed_unix_ns"],
             "different_receiver_abort_sequence")
    _require(archive == _archive_digest(folder), "interruption_evidence_changed")
    status = ("interrupted_" if placing else "interrupted_grasp_") + kind
    child = place if placing else grasp
    return dict(status=status, previous=folder.name, operator=operator,
                ref=ref, query=report["query"], dispatched=True, accepted=child["accepted"],
                completed=child["completed"], **extra,
                retry_allowed=False, control_returned=None, records_sha256=archive,
                keeper_sha256=digest(keeper), log_sha256=sha256(raw).hexdigest(), exit_sha256=digest(exited))


def _review_grasp_failure(folder, operator, *, kind):
    """Require independent keeper and live exit checks in addition to the archived record."""
    owner = _load(folder, "receiver.json")
    _require(_matches(owner, operator=operator, purpose="transfer", directory=_private(folder)),
             "different_interrupted_transfer")
    _private(folder / ("host-" + digest([owner["ref"], "fixed"])[:32]))
    _private(folder / transfer_id(_load(folder, "parent.json")["parent"]))
    review = _interrupted_grasp_evidence(folder, operator, read=_load, kind=kind)
    exited = (_interruption_exit(folder, owner, failure_kind=kind) if kind in _REPLY_INTERRUPTS
              else _interruption_exit(folder, owner, receiver_abort=True))
    _require(_matches(review, **exited) and review["records_sha256"] == _archive_digest(folder),
             "interruption_evidence_changed")
    return review


def _review_interrupted_grasp(folder, operator, *, retired=None, denied):
    """Unresolved submission. A separate observation does not resolve or retry it."""
    from scene_memory.topagent_fixed import inspect_fixed_host

    owner = _load(folder, "receiver.json")
    ref = owner["ref"]
    _require(_matches(owner, operator=operator, purpose="transfer", directory=_private(folder))
             and not any(os.path.lexists(folder / n) for n in (
                 "closed.json", "unused.json", "released.json", "release-request.json", "stop.request",
                 "guard-checked.json", "lock-backup-exit.json", "observation-failed.json"))
             and not any(folder.glob("arm-stream-*")), "different_interrupted_transfer")
    archive = _archive_digest(folder)
    host = folder / ("host-" + digest([ref, "fixed"])[:32])
    _private(host)
    parent = _load(folder, "parent.json")
    t = folder / transfer_id(parent["parent"])
    _private(t)
    _require(list(folder.glob("host-*")) == [host] and list(folder.glob("transfer-*")) == [t]
             and {p.name for p in host.iterdir()} == {"host.json", "preflight.json", "pending.json", "paused.json"},
             "different_interrupted_transfer")
    report = inspect_fixed_host(_load(host, "paused.json"), folder)
    grasp, place = report["children"]
    error = "missing_guarded_service_result" if denied else "expired_frame_at_submission"
    stage = "grasp-reply" if denied else "grasp-submit"
    _require(_matches(report, parent=parent["parent"], stage=stage, reason=error,
             receiver_guard="hold", status="paused", receipts=[], control_returned=None,
             resume_allowed=False, operator=operator, host_return_recorded=False)
             and _matches(grasp, registered=True, boundary=denied, dispatched=True if denied else None)
             and _matches(place, registered=False, dispatched=False)
             and _matches(report["query"], run_id=ref, invocation_ref=grasp["invocation_ref"])
             and _matches(parent, ref=ref, bridge_ref=bridge_identity(_load(folder, "attached.json")["bridge"])),
             "not_expired_grasp_submission")
    boundary = _bound_grasp(folder, t, owner, parent, report, read=_load)
    _require(denied or boundary["checked_s"] - grasp["frame_stamp_s"] > .25, "different_expired_grasp")
    if denied:
        _require(retired is None and _matches(report, quarantined_replies=1, retry_allowed=False)
                 and _matches(grasp, completed=None, no_send=False, station_exclusion_ref=ref)
                 and 0 <= grasp["at_write_s"] - grasp["frame_stamp_s"] <= .25,
                 "different_rejected_grasp")
        _quarantined_reply(folder, t, grasp, boundary, read=_load)
        exit_record = _interruption_exit(folder, owner, denied=True)
        _require(archive == _archive_digest(folder), "interruption_evidence_changed")
        return dict(exit_record, status="rejected_grasp_admission", query=report["query"],
                    dispatched=True, records_sha256=archive)
    failures = list(t.glob("quarantine-*.json"))
    _require(len(failures) == 1, "different_expired_grasp_reply")
    name = failures[0].stem
    # The independent archive digest covers ALL files, including extra
    # diagnostics. Conflicting action evidence is never a reviewable timeout.
    _require(not any(any(t.glob(pattern)) for pattern in (
        "place*", "view2*", "view3*", "*-dispatch*", "*-receiver*", "*-write-refused*",
        "*-unsent*", "*-receipt*", "*-return*", "*-result*")), "conflicting_grasp_evidence")
    failure = _load(t, name + ".json")
    unknown = _load(t, "grasp-unknown.json")
    pause = _load(t, "pause.json")
    _require(_matches(failure, invocation_ref=grasp["invocation_ref"], request=grasp["request"],
                      stage="quarantined", exit_code=1)
             and _matches(unknown, invocation_ref=grasp["invocation_ref"], sent=None,
                          reason="no_matching_write_completion") and "at_write_s" not in unknown
             and _matches(pause, reason=error, stage="grasp-submit", intervention_ref=None)
             and boundary["checked_ns"] <= pause["recorded_ns"] <= unknown["recorded_ns"]
             <= failure["received_ns"] <= _load(folder, "revoked.json")["at"] < _load(folder, "exit.json")["observed_ns"]
             and _load(t, name + ".stdout") == dict(finished=True, status="failed", verified=False, error=error)
             and (t / (name + ".stderr")).read_bytes() == b"", "different_expired_grasp_reply")
    exit_record = _interruption_exit(folder, owner, retired=retired)
    _require(archive == _archive_digest(folder), "interruption_evidence_changed")
    return dict(exit_record, status="interrupted_grasp_submit", query=report["query"],
                dispatched=None, records_sha256=archive)


def _prior_incidents(base, history):
    """A later cancellation or observation must not hide a changed old call."""
    for i, name in enumerate(history):
        folder = base / name
        has_review = os.path.lexists(folder / "previous-transfer-review.json")
        if i and not has_review:
            previous = base / history[i-1]
            if os.path.lexists(previous / "interrupted.json") or not os.path.lexists(previous / "closed.json"):
                _private(previous)
                _require(_load(previous, "receiver.json")["purpose"] == "observe",
                         "missing_interruption_review")
                if os.path.lexists(previous / "parent.json"):
                    prior = _load(folder, "previous-observation-review.json")
                    _require(_matches(prior, previous=previous.name, new_purpose="observe",
                             status="interrupted_selection_timeout", retry_allowed=False, control_returned=None,
                             hand_state="empty", source="operator_visual_review")
                             and _matches(_load(previous, "receiver.json"), ref=prior["ref"],
                                          operator=prior["operator"], purpose="observe")
                             and prior["records_sha256"] == _archive_digest(previous),
                             "interruption_evidence_changed")
        if has_review:
            _private(folder)
            prior = _load(folder, "previous-transfer-review.json")
            _require(i > 0 and prior["previous"] == history[i-1], "interruption_evidence_changed")
            previous = base / prior["previous"]
            _private(previous)
            _require(_incident_kind(prior) and _matches(prior, new_purpose="observe", retry_allowed=False,
                                  source="operator_visual_review", hand_state="empty",
                                  control_returned=None)
                     and _matches(_load(previous, "receiver.json"), ref=prior["ref"],
                                  operator=prior["operator"], purpose="transfer")
                     and _matches(_incident_call(prior), run_id=prior["ref"], task_id="fixed")
                     and prior["records_sha256"] == _archive_digest(previous),
                     "interruption_evidence_changed")
            host = previous / ("host-" + digest([prior["ref"], "fixed"])[:32])
            kind = _incident_kind(prior)
            if kind in _GRASP_INTERRUPTS or not os.path.lexists(host / "paused.json"):
                retained = _interrupted_grasp_evidence(previous, prior["operator"], read=_load, kind=kind)
                _require(_matches(prior, **retained),
                         "interruption_evidence_changed")
            yield prior


def next_window(base, *, purpose=None, operator=None, confirm_review=None, confirm_incident=None, reference=None):
    """One append-only ledger. A crash alone never frees a slot."""
    base.mkdir(mode=0o700, exist_ok=True)
    _private(base)
    previous = sorted(p.name for p in base.iterdir())
    _require(previous == [f"window-{n:08d}" for n in range(1, len(previous) + 1)],
             "broken_station_window_history")
    review = None
    if previous:
        last = base / previous[-1]
        _private(last)
        for prior in _prior_incidents(base, previous):
            if purpose == "transfer":
                later = previous[previous.index(prior["previous"])+1:]
                _require(any(_completed_observation(base / name) for name in later),
                         "completed_observation_required")
        if (purpose == "observe" and operator and confirm_incident is not None
                and not os.path.lexists(last / "closed.json") and (last / "interrupted.json").is_file()
                and _load(last, "receiver.json")["purpose"] == "transfer"):
            kind = _incident_kind(reference)
            _require(kind and _matches(reference, previous=last.name, operator=operator,
                              retry_allowed=False, control_returned=None)
                     and reference["records_sha256"] == _archive_digest(last)
                     and reference["keeper_sha256"] == digest(_load(last, "keeper.json")),
                     "independent_incident_review_required")
            retired = reference.get("retired_carry")

            def verify():
                if kind in _GRASP_INTERRUPTS:
                    _require(retired is None, "unexpected_retired_channels")
                    return _review_grasp_failure(last, operator, kind=kind)
                return _review_interrupted_grasp(last, operator, retired=retired, denied=kind == "denied")

            review = verify()
            _require(_incident_call(review) == _incident_call(reference)
                     and (kind not in _PLACED_CALLS or review["last_grasp"] == reference["last_grasp"])
                     and all(review[k] == reference[k] for k in (
                "ref", "query", "records_sha256", "keeper_sha256", "log_sha256", "exit_sha256")),
                "different_incident_review")
            _require(confirm_incident(deepcopy(review)) is True, "incident_review_required")
            _require(review == verify(), "interruption_evidence_changed")
        elif (purpose == "observe" and operator and confirm_review is not None
                and not os.path.lexists(last / "closed.json") and (last / "interrupted.json").is_file()):
            inspect = (_review_selection_timeout if os.path.lexists(last / "parent.json")
                       else _review_before_approval)
            review = inspect(last, operator)
            _require(confirm_review(dict(review)) is True, "interruption_review_required")
            _require(review == inspect(last, operator), "interruption_evidence_changed")
        else:
            _closed_status(last)
    folder = base / f"window-{len(previous) + 1:08d}"
    folder.mkdir(mode=0o700)
    _private(folder)
    if review is not None:
        name = ("previous-transfer-review.json" if _incident_kind(review)
                else "previous-observation-review.json")
        _mark(folder, name, dict(review, reviewed_ns=time_ns(),
              source="operator_visual_review", hand_state="empty", new_purpose="observe"))
    return folder


def _completed_observation(folder):
    _private(folder)
    if (not os.path.lexists(folder / "closed.json") or os.path.lexists(folder / "observation-failed.json")
            or not os.path.lexists(folder / "parent.json") or _closed_status(folder) != "closed"
            or not _matches(_load(folder, "receiver.json"), purpose="observe")):
        return False
    # A comparison alone (including an already-aligned cup) is not a timing trial.
    from scene_memory.topagent_fixed import inspect_fixed_host
    parent = _load(folder, "parent.json")["parent"]
    host = folder / ("host-" + digest([parent["run_id"], parent["task_id"]])[:32])
    _private(host)
    if os.path.lexists(host / "paused.json"):
        return False
    report = inspect_fixed_host(_load(host, "pending.json"), folder)
    return (_matches(report, parent=parent, query=None, reason="stopped_before_first_write")
            and _matches(report["children"][0], stopped_before_first_write=True, client_connection="intercepted"))


def _closed_status(folder):
    receipt = _load(folder, "closed.json")
    if receipt.get("status") == "never_armed":
        _require(receipt == unused_receipt(folder), "invalid_unused_window")
        return "never_armed"
    release = _load(folder, "released.json")
    _require(_matches(receipt, window=folder.name, status="closed", release_sha256=digest(release)),
             "unresolved_station_window")
    original = _load(folder, "keeper.json")
    expected = {"observe": "no_send_empty_return", "transfer": "guarded_station_window"}
    _require(_matches(release, ref=original["ref"], source=expected[original["purpose"]],
                     direct_closed=digest(original["direct"]))
             and not any(os.path.lexists(folder / name) for name in
                         ("revoked.json", "interrupted.json", "stop.request", "lock-backup-hold.json")),
             "unresolved_station_window")
    confirm_absence(original, release["absence"])
    return "closed"


def inspect_latest(base):
    """No device or service lookup, no retry and no mutation of a partial window."""
    result = dict(status="hold", execution_authorized=False, retry_allowed=False, sent=False,
                  sent_scope="inspection_only", device_reads=0,
                  control_returned=None, holding=None, physical_result_verified=False,
                  next_action="query_original_call_only", source="local_window_records")
    try:
        if not os.path.lexists(base):
            return dict(result, status="no_history", next_action="check_site_prerequisites")
        _private(base)
        history = sorted(p.name for p in base.iterdir())
        _require(history == [f"window-{n:08d}" for n in range(1, len(history) + 1)],
                 "broken_station_window_history")
        if not history:
            return dict(result, status="no_history", next_action="check_site_prerequisites")
        folder = base / history[-1]
        _private(folder)
        unresolved = [{k: row[k] for k in ("previous", "ref", "query", "dispatched", "retry_allowed",
                                            "accepted", "completed", "last_grasp", "last_place", "place_dispatched",
                                            "physical_result_verified") if k in row}
                      for row in _prior_incidents(base, history)]
        if unresolved:
            result.update(previous_unresolved=unresolved[-1], unresolved_history=unresolved)
        result.update(window=folder.name, markers=[n for n in (
            "keeper-claim.json", "preflight-failed.json", "keeper.json", "lock-backup-ready.json", "mapped.json", "bridge.json",
            "attached.json", "parent.json", "observation-failed.json", "exit.json", "guard-checked.json",
            "release-request.json", "lock-backup-exit.json", "released.json", "interrupted.json",
            "revoked.json", "stop.request", "lock-backup-hold.json", "closed.json")
            if os.path.lexists(folder / n)])
        if "interrupted.json" in result["markers"]:
            result["records_sha256"] = _archive_digest(folder)
        if "preflight-failed.json" in result["markers"]:
            issue = _load(folder, "preflight-failed.json")
            _require(issue["pid"] == _load(folder, "keeper-claim.json")["pid"],
                     "different_preflight_owner")
            result["preflight_failure"] = issue["reason"]
        if "closed.json" in result["markers"] and _closed_status(folder) == "never_armed":
            return dict(result, status="never_armed", next_action="check_site_prerequisites")
        owner = _load(folder, "receiver.json")
        result.update(ref=owner["ref"], purpose=owner["purpose"])
        if "observation-failed.json" in result["markers"]:
            failure = _load(folder, "observation-failed.json")
            _require(_matches(failure, ref=owner["ref"]), "wrong_failed_observation")
            code = failure.get("reason", failure.get("error"))
            if isinstance(code, str) and code.isascii() and code.isidentifier() and len(code) <= 80:
                result["observation_failure"] = code
            if "parent.json" not in result["markers"] and any(folder.glob("host-*/preflight.json")):
                result["preflight_sha256"], result["last_host_status"] = _inspect_failed_preflight(
                    folder, owner, failure)
        if "parent.json" in result["markers"]:
            from scene_memory.topagent_entry import reviewed_bridge
            parent = _load(folder, "parent.json")["parent"]
            result.update(parent=parent)
            host = folder / ("host-" + digest([parent["run_id"], parent["task_id"]])[:32])
            _private(host)
            checkpoint = next((name + ".json" for name in ("handback-interrupted", "paused", "handback", "pending")
                               if os.path.lexists(host / (name + ".json"))), None)
            _require(checkpoint, "original_checkpoint_missing")
            result.update(checkpoint=str(host / checkpoint))
            bridge, _ = reviewed_bridge()
            review = bridge.inspect_fixed_host(_load(host, checkpoint), folder)
            _require(review.get("parent") == parent and parent["run_id"] == owner["ref"], "different_window_parent")
            result.update(original={k: review.get(k) for k in (
                "status", "reason", "stage", "query", "last_hand_state", "arm_handoff_observed", "receiver_guard")},
                children=[{k: c.get(k) for k in ("call_id", "invocation_ref", "dispatched", "completed",
                           "stopped_before_first_write", "write_refused", "recorded_frame_age_ms")}
                          for c in review.get("children", [])])
        if "closed.json" in result["markers"]:
            if owner["purpose"] == "transfer":
                _require(result.get("original", {}).get("receiver_guard") == "handback_recorded",
                         "unconfirmed_transfer_return")
            return dict(result, status="closed", next_action="independent_review")
        if result.get("original", {}).get("query"):
            return dict(result, next_action="query_original_call_only")
        return dict(result, next_action="check_holding_and_control_in_person")
    except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError) as exc:
        return dict(result, reason=str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier()
                    else type(exc).__name__)


def unused_receipt(folder):
    """Never infer handback, or close a window in which a bridge could have started."""
    claim = _load(folder, "keeper-claim.json")
    _require(not any(os.path.lexists(folder / name) for name in
                     ("keeper.json", "mapped.json", "bridge.json", "bridge.log", "lock-backup-original.json",
                      "attached.json", "guard-open.json", "parent.json", "release-request.json", "released.json"))
             and not any(folder.glob("transfer-*")) and not any(folder.glob("host-*")),
             "station_may_have_been_armed")
    if claim.get("cancelled_before_claim") is not True:
        _require(_load(folder, "unused.json") == claim, "keeper_cancellation_unconfirmed")
    return dict(window=folder.name, status="never_armed", claim_sha256=digest(claim))


def cancel_unused(folder):
    """Compete for the same write-once claim as the foreground keeper."""
    try:
        _mark(folder, "keeper-claim.json", dict(cancelled_before_claim=True, pid=os.getpid()))
    except FileExistsError:
        pass
    _mark(folder, "closed.json", unused_receipt(folder))


def ids(row):
    return row["pid"], row["process_ticks"]


def _compatible(now, evidence, *, current):
    _require(evidence["clock_id"] == current and 0 <= now - evidence["started_s"] <= .25
             and evidence["started_s"] <= evidence["sampled_s"] <= now, "stale_keeper_observation")


def keeper_live(folder, startup, *, bridge):
    """Only the current generation may renew this proof. No control packets here."""
    blocked = ("interrupted.json", "released.json", "revoked.json", "closed.json", "stop.request")
    _require(not any(os.path.lexists(folder / name) for name in blocked), "fixed_window_interrupted")
    _require(_private(folder) == startup["directory"]
             and now_peer(startup["receiver"][0]) == tuple(startup["receiver"])
             and now_peer(startup["keeper"]["pid"]) == (startup["keeper"]["pid"], os.geteuid(),
                                                        startup["keeper"]["process_ticks"]),
             "station_process_changed")
    row = read_current(folder)
    _require(not any(os.path.lexists(folder / name) for name in blocked), "fixed_window_interrupted")
    _require(_matches(row, ref=startup["ref"], keeper=startup["keeper"],
                      locks=startup["locks"], keeper_fds=startup["keeper_fds"],
                      bridge=bridge, body_mode="WRITE", body_other_readers=[], nav_absent_from_bridge=bridge is not None,
                      status="keeper_observed" if bridge is None else "shared_with_bridge"),
             "keeper_not_current")
    _compatible(monotonic(), row, current=startup["clock_id"])
    return row


def _wait_record(folder, name, *, timeout=3):
    end = monotonic() + timeout
    while True:
        try:
            return _load(folder, name)
        except FileNotFoundError:
            if monotonic() >= end:
                raise ValueError("window_confirmation_missing") from None
            sleep(.025)


def confirm_absence(original, record):
    _require(_matches(record, status="absence_observed",
             paths={k: v["path_device"] for k, v in original["locks"].items()}),
             "window_resources_not_released")


class StationWindow:
    """The operator owns only the reviewed workstation, never other ROS publishers."""
    def __init__(self, folder, *, operator, manifest, purpose, panel=None, method="auto"):
        _require(purpose in ("observe", "transfer"), "fixed_window_purpose_required")
        _require(method in ("auto", "side"), "invalid_station_grasp_method")
        if os.path.lexists(folder / "previous-transfer-review.json"):
            receipt = _load(folder, "previous-transfer-review.json")
            _require(purpose == "observe" and _incident_kind(receipt)
                     and _matches(receipt, new_purpose="observe", operator=operator, retry_allowed=False,
                     control_returned=None, source="operator_visual_review", hand_state="empty"),
                     "incident_review_cannot_authorize_transfer")
        if os.path.lexists(folder / "previous-observation-review.json"):
            receipt = _load(folder, "previous-observation-review.json")
            _require(purpose == "observe" and receipt["status"] in
                     ("interrupted_before_approval", "interrupted_selection_timeout")
                     and _matches(receipt, new_purpose="observe", operator=operator, retry_allowed=False,
                                  control_returned=None, source="operator_visual_review", hand_state="empty"),
                     "observation_review_cannot_authorize_transfer")
        self.folder, self.operator = folder, operator
        self.ref = "window-" + uuid4().hex
        self.base = Path.home() / "robot"
        self.dex = self.base / "grasp"
        self.log = folder / "bridge.log"
        self.clock = workstation_clock_id()
        self.peer = now_peer()
        self.receiver = self.original = self.bridge = self.host = self.lease = None
        self.released = self.exited = False
        self.request = dict(ref=self.ref, receiver=list(self.peer), operator=operator, purpose=purpose,
                            directory=_private(folder), clock_id=self.clock, manifest=manifest)
        if panel is not None:
            self.request["panel"] = deepcopy(panel)
        if method != "auto":
            self.request["grasp_method"] = method
        _mark(folder, "receiver.json", self.request)

    def check_receiver(self):
        self.receiver.check()
        _require(self.receiver.web.started and self.receiver.worker.is_alive()
                 and self.receiver.skills.fileno() >= 0 and self.peer == now_peer()
                 and not self.receiver.app.session.stop.is_set(), "station_receiver_not_ready")

    def stop_driver(self):
        """One-way stop marker only. Never sends an instruction to hardware."""
        try:
            fd = os.open(self.folder / "stop.request", os.O_CREAT | os.O_EXCL | os.O_WRONLY
                         | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except FileExistsError:
            return
        os.close(fd)

    def wait_for_bridge(self, *, exiting):
        """Wait for B's evidence before showing a confirmation in A. Never signal the driver."""
        from scene_memory.fixed_bridge import _START
        from scene_memory.fixed_window_evidence import STANDBY_START

        blocked = ("unused.json", "stop.request", "interrupted.json", "revoked.json",
                   "closed.json", "lock-backup-hold.json")
        while True:
            _require(not any(os.path.lexists(self.folder / name) for name in blocked),
                     "station_window_interrupted")
            self.check_receiver()
            if (self.folder / "exit.json").is_file():
                _require(exiting, "bridge_exited_before_observation")
                record = _load(self.folder, "exit.json")
                result = managed_finish(self.dex, self.initial, self.initial, log_path=self.log, exit_record=record)
                _require("reason" not in result, result.get("reason", "unconfirmed_guarded_bridge_exit"))
                return
            if not exiting and (self.folder / "bridge.json").is_file():
                # bridge.json is written *before* the original hardware takeover.
                # The final line only gates the prompt. attach() verifies the actual
                # foreground process, socket owner, log, locks and backup.
                info = self.log.lstat()
                _require(stat.S_ISREG(info.st_mode) and info.st_size <= 1_048_576,
                         "managed_bridge_log_changed")
                if self.log.read_bytes().endswith((_START + b"\n", STANDBY_START + b"\n")):
                    self.attach()
                    return
            sleep(.1)

    def attach(self):
        """After both original endpoints exist. Never reuse an attachment."""
        self.check_receiver()
        record = _load(self.folder, "keeper.json")
        _require(self.original is None and _matches(record, **self.request)
                 and record["keeper"]["pid"] != self.peer[0], "different_station_keeper")
        self.original = record
        from .fixed_lock_backup import verify_backup
        self.backup = verify_backup(self.folder, record)
        self.keeper = ids(record["keeper"])
        self.bridge = _load(self.folder, "bridge.json")
        _require(_matches(self.bridge, ref=self.ref, keeper=record["keeper"], gate_installed=True)
                 and self.bridge["pid"] not in (self.keeper[0], self.peer[0]),
                 "unconfirmed_guarded_bridge")
        self.evidence(returning=False)
        self.initial = self.begin(dict(run_id=self.ref, task_id="fixed", call_id="check", scene_version=1))
        if self.initial.get("bridge_mode") == "standby":
            self.initial["purpose"] = self.request["purpose"]
        self.bridge_ref = bridge_identity(self.initial)
        _mark(self.folder, "attached.json", dict(ref=self.ref, bridge=self.initial))

    def controllers(self):
        self.check_receiver()
        if self.original is None or self.released:
            raise ValueError("no_current_keeper")
        # The hardware process can only exit after placement or in an emergency.
        exited = os.path.lexists(self.folder / "exit.json")
        if exited:
            _require(self.receiver.bindings.guard.phase == "handback" or self.exited,
                     "bridge_exited_during_action")
        if self.exited:
            _require(exited, "lost_bridge_return")
        current = keeper_live(self.folder, self.original, bridge=None if exited else
                              dict(pid=self.bridge["pid"], process_ticks=self.bridge["process_ticks"]))
        _require(current["backup"] == self.backup and _process_ticks(self.backup["pid"])
                 == self.backup["process_ticks"], "backup_lock_holder_changed")
        return []

    def evidence(self, *, returning):
        self.controllers()
        _require(returning == os.path.lexists(self.folder / "exit.json"), "bridge_phase_changed")
        proof = read_window_locks(role_paths(), keeper=self.keeper, keeper_fds=self.original,
                                  bridge=None if returning else ids(self.bridge))
        _compatible(monotonic(), proof, current=self.clock)
        return proof

    def begin(self, request, *, sample=None):
        row = managed_start(self.dex, request, log_path=self.log, keeper=self.keeper, bridge=ids(self.bridge),
                            sample=sample)
        _require("reason" not in row, row.get("reason", "unconfirmed_guarded_bridge"))
        if hasattr(self, "bridge_ref"):
            _require(bridge_identity(row) == self.bridge_ref, "bridge_changed")
        return dict(row, reserved_locks=deepcopy(self.original["locks"]),
                    reserved_fds=deepcopy(self.original["keeper_fds"]), exclusion_ref=self.ref)

    def confirm(self, window, *, sample=None):
        _require(bridge_identity(self.begin(window, sample=sample)) == bridge_identity(window)
                 and window["exclusion_ref"] == self.ref, "bridge_changed")

    def ownership(self, window):
        from .fixed_session import current_ownership
        return current_ownership(window, managed=self)

    def snapshot(self, reader, *, returning):
        row = reader()
        proof = self.evidence(returning=returning)
        _require(_matches(row["channels"], arm="exclusive", nav="exclusive", body="exclusive",
                         handoff_session=False, interlock=False, field_pending=False),
                 "channel_ownership_unconfirmed")
        # Retain the original dashboard times and extend, never reset, its age.
        return dict(row, dashboard_sampled_s=row["sampled_s"], dashboard_unix_ns=row["observed_unix_ns"],
                    sampled_s=monotonic(), observed_unix_ns=time_ns(), window_locks=proof)

    def preflight(self, *, action="grasp"):
        _require(action in ("grasp", "place"), "unknown_fixed_action")
        expected = self.initial
        if self.initial.get("bridge_mode") == "standby" and action == "place":
            _require(self.request["purpose"] == "transfer" and self.receiver.bindings.guard.phase == "place",
                     "original_grasp_receipt_required")
            expected = dict(self.initial, bridge_phase="active")
        self.confirm(expected)
        sample = self.snapshot(read_snapshot, returning=False)
        state = review_g1config_status(sample, now=monotonic(), clock_id=self.clock)
        confirm_reserved_dashboard(expected, sample, state, returning=False)
        _require(state["dexhand_service"] == "online"
                 and all(state["signals"][k] == "online" for k in ("body", "arms", "hands", "camera")),
                 "managed_preflight_blocked")
        return dict(status="diagnostic_only", blockers=[], bridge_ref=self.bridge_ref)

    def bind(self, host, approval):
        _require(self.host is None and host.trial.managed is self and host.trial.root == self.dex
                 and _matches(approval["parent"], run_id=self.ref, task_id="fixed")
                 and approval["approved_by"] == self.operator and self.receiver.bindings.guard is host.station_exclusion,
                 "unbound_fixed_station")
        self.evidence(returning=False)
        self.host, self.lease = host, [approval["parent"][k] for k in ("run_id", "task_id", "call_id")]
        _mark(self.folder, "parent.json", dict(parent=approval["parent"], ref=self.ref,
                                              bridge_ref=self.bridge_ref, approval_sha256=digest(approval)))

    def __call__(self):
        self.controllers()
        _require(self.host is not None and list(self.host.lease.owner) == self.lease,
                 "different_fixed_station_lease")
        return dict(source="guarded_station_window", exclusion_ref=self.ref, lease_owner=list(self.lease),
                    bridge_ref=self.bridge_ref, exclusive_until_handback=True, clock_id=self.clock,
                    observed_monotonic_s=monotonic())

    def finish(self, request, window):
        self.confirm_exit_phase()
        result = managed_finish(self.dex, request, window, log_path=self.log,
                                exit_record=_load(self.folder, "exit.json"))
        _require("reason" not in result, result.get("reason", "unconfirmed_guarded_bridge_exit"))
        self.exited = True
        return result

    def confirm_exit_phase(self):
        self.evidence(returning=True)
        _require(not os.path.lexists(self.dex / ".arm.sock"), "bridge_socket_present")

    def release(self, record, checkpoint):
        """The keeper must witness the same final durable host and child evidence."""
        _require(self.exited and not self.released and record["exclusion_ref"] == self.ref
                 and checkpoint.name == "handback.json" and checkpoint.parent.parent == self.folder
                 and self.host.trial.folder == self.folder / transfer_id(record["parent"]),
                 "managed_handback_incomplete")
        self.confirm_exit_phase()
        _mark(self.folder, "release-request.json", dict(ref=self.ref, issued_s=monotonic(), source="guarded_station_window",
              guard_sha256=digest(record), host=checkpoint.parent.name))
        result = _wait_record(self.folder, "released.json")
        _require(_matches(result, ref=self.ref, guard_sha256=digest(record),
                         direct_closed=digest(self.original["direct"])), "different_window_release")
        confirm_absence(self.original, result["absence"])
        confirm_absence(self.original, read_window_absence(role_paths(), self.original))
        self.released = True
        return result

    def observed_return(self):
        """The service is still closed. No action or successful transfer is inferred."""
        _require(self.request["purpose"] == "observe" and not self.released
                 and self.original["purpose"] == "observe" and self.original["ref"] == self.ref
                 and not any(os.path.lexists(self.folder / name) for name in
                             ("interrupted.json", "revoked.json", "stop.request"))
                 and self.receiver.bindings.guard.phase in ("new", "hold", "grasp"),
                 "not_an_unsent_window")
        self.receiver.bindings.guard.fail_closed("observation_finished")
        self.exited = True
        self.confirm_exit_phase()
        record = _load(self.folder, "exit.json")
        result = managed_finish(self.dex, self.initial, self.initial, log_path=self.log, exit_record=record)
        _require("reason" not in result, result.get("reason", "unconfirmed_guarded_bridge_exit"))
        _mark(self.folder, "release-request.json", dict(ref=self.ref, issued_s=monotonic(), source="no_send_empty_return",
              operator=self.operator, hand_state="empty", exit_sha256=digest(record)))
        receipt = _wait_record(self.folder, "released.json")
        _require(_matches(receipt, ref=self.ref, source="no_send_empty_return",
                         direct_closed=digest(self.original["direct"])), "wrong_window_return")
        confirm_absence(self.original, receipt["absence"])
        confirm_absence(self.original, read_window_absence(role_paths(), self.original))
        self.released = True
