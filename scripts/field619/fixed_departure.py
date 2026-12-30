"""Read back a closed station window after both terminals have exited.

No lock attempt, signal, connection, sensor lookup, or permission to reset.
The current kernel inventory is a point-in-time observation only.
"""
from hashlib import sha256
from pathlib import Path
from subprocess import SubprocessError

from scene_memory.fixed_trial import transfer_id
from scene_memory.fixed_window_evidence import STANDBY_START, _CYCLE, _EXIT, _IDLE_EXIT, _log_bytes
from scene_memory.fixed_window_locks import _process_ticks, read_window_absence
from scene_memory.v6_log import _matches, _require, digest
from .fixed_launch import check_stack_absent
from .fixed_service import require_vacant_endpoints
from .fixed_window import (_archive_digest, _load, _private, confirm_absence, inspect_latest,
                           role_paths, workstation_clock_id)


def _handback(folder, report, request):
    ref = report["ref"]
    if report["purpose"] == "observe":
        _require(_matches(request, source="no_send_empty_return", hand_state="empty",
                          operator=_load(folder, "receiver.json")["operator"],
                          exit_sha256=digest(_load(folder, "exit.json")))
                 and not any(folder.glob("transfer-*/*-dispatch.json"))
                 and not any(folder.glob("transfer-*/*-receiver*.json")), "unconfirmed_observation")
        return None
    original = report["original"]
    _require(_matches(original, query=None, arm_handoff_observed=True, last_hand_state="empty",
                      receiver_guard="handback_recorded") and len(report["children"]) == 2
             and all(_matches(c, dispatched=True, completed=True) for c in report["children"]),
             "unfinished_transfer")
    host = folder / ("host-" + digest([ref, "fixed"])[:32])
    guard = _load(folder, "guard-checked.json")
    _require(_matches(request, source="guarded_station_window", host=host.name, guard_sha256=digest(guard))
             and _matches(guard, parent=report["parent"], exclusion_ref=ref,
                          checkpoint_sha256=digest(_load(host, "handback.json")))
             and _load(folder, "released.json")["guard_sha256"] == digest(guard), "different_handback")
    trial = transfer_id(report["parent"])
    view = folder / trial / "view3"
    frame = _load(view, "capture.json")
    _require(_matches(frame, run_id=ref, task_id="fixed", observation_call_id=trial + ".view3",
                      after_call_id=trial + ".place", depth_file="depth-003.png",
                      sha256=sha256((view / "color.jpg").read_bytes()).hexdigest(),
                      depth_sha256=sha256((view / "depth-003.png").read_bytes()).hexdigest()),
             "different_post_capture")
    return frame["sha256"]


def _generations(folder, original, request):
    keeper, ref, checksum = original["keeper"], original["ref"], digest(original)
    owner = _load(folder, "receiver.json")
    pid, uid, ticks = owner["receiver"]
    ready = _load(folder, "lock-backup-ready.json")
    backup = ready["backup"]
    closing = _load(folder, "lock-backup-close.json")
    _require(_matches(owner, ref=ref, directory=_private(folder), clock_id=workstation_clock_id())
             and _matches(original, **owner) and original == _load(folder, "lock-backup-original.json")
             and _matches(ready, ref=ref, keeper=keeper, status="backup_holding",
                          clock_id=owner["clock_id"], original_sha256=checksum)
             and _matches(closing, ref=ref, keeper=keeper, backup=backup, original_sha256=checksum,
                          status="close_after_handback", release_sha256=digest(request))
             and _matches(_load(folder, "lock-backup-exit.json"), backup=backup, original_sha256=checksum,
                          status="backup_exit_authorized", request_sha256=digest(closing)),
             "different_backup_release")
    attached = _load(folder, "attached.json")
    bridge, exited = attached["bridge"], _load(folder, "exit.json")
    peer = dict(pid=bridge["pid"], process_ticks=bridge["process_ticks"])
    prefix = STANDBY_START + b"\n"
    expected = prefix + (_IDLE_EXIT if owner["purpose"] == "observe" else _CYCLE + _EXIT)
    _require(attached["ref"] == ref and _matches(bridge, managed=True, exclusion_ref=ref, run_id=ref,
             purpose=owner["purpose"], keeper=keeper, clock_id=owner["clock_id"], bridge_mode="standby",
             offset=len(prefix), prefix_sha256=sha256(prefix).hexdigest())
             and _matches(_load(folder, "bridge.json"), **peer, ref=ref, keeper=keeper, gate_installed=True)
             and _matches(exited, **peer, keeper=keeper, returncode=0, log_id=bridge["log_id"]),
             "different_bridge_exit")
    raw, stamp = _log_bytes(folder / "bridge.log", log_id=bridge["log_id"], owner=uid, size=len(expected))
    _require(raw == expected and bridge["start_ns"] <= stamp <= exited["observed_ns"],
             "different_bridge_log")
    return dict(receiver=dict(pid=pid, process_ticks=ticks), keeper=keeper, backup=backup, bridge=peer)


def _gone(generations):
    _require(len({g["pid"] for g in generations.values()}) == 4, "duplicate_process_identity")
    for role, item in generations.items():
        pid, ticks = item["pid"], item["process_ticks"]
        _require(all(type(n) is int and n > 0 for n in (pid, ticks)), "invalid_process_generation")
        try:
            actual = _process_ticks(pid)
        except FileNotFoundError:
            continue
        _require(actual != ticks, role + "_still_present")


def departure(base: Path) -> dict:
    """Inspect only the latest window and retain the retry ban on historical calls."""
    out = dict(status="hold", sent=False, execution_authorized=False, retry_allowed=False,
               reset_authorized=False, physical_result_verified=False, control_returned=None)
    stage = "最新窗口或历史中断记录"
    try:
        _private(base)
        history = sorted(p.name for p in base.iterdir())
        _require(history and history[-1] == f"window-{len(history):08d}", "no_latest_window")
        folder = base / history[-1]
        _private(folder)
        before = _archive_digest(folder)
        report = inspect_latest(base)
        out.update(window=folder.name, window_status=report["status"])
        _require(_matches(report, status="closed", window=folder.name, retry_allowed=False)
                 and report["purpose"] in ("observe", "transfer")
                 and report.get("original", {}).get("query") is None, "window_not_closed")
        prior = report.get("unresolved_history", [])
        _require(all(_matches(row, retry_allowed=False) and row["ref"] != report["ref"]
                     for row in prior), "previous_call_unconfirmed")
        out.update(ref=report["ref"], purpose=report["purpose"],
                   previous_no_retry=[row["ref"] for row in prior])
        stage = "交还原件与本轮验效留存"
        original = _load(folder, "keeper.json")
        request = _load(folder, "release-request.json")
        _require(_matches(original, ref=report["ref"], purpose=report["purpose"])
                 and _matches(request, ref=report["ref"]), "different_window")
        photo = _handback(folder, report, request)
        stage = "原桥与主备交还记录"
        peers = _generations(folder, original, request)
        stage = "本轮接收端、主备持锁端和桥进程"
        _gone(peers)
        stage = "技能、手臂和 Web 占用"
        require_vacant_endpoints(Path.home() / "robot/grasp")
        stage = "原四把锁与本次开机标识"
        check_stack_absent(original["direct"])
        confirm_absence(original, read_window_absence(role_paths(), original))
        stage = "复检期间的窗口和原件一致性"
        _require(_archive_digest(folder) == before and _private(folder) == original["directory"]
                 and history == sorted(p.name for p in base.iterdir()), "station_window_changed")
        view = "第三张图已留存，效果待独立复核。" if photo else "无发送观察，无放后验效图。"
        return dict(out, status="resources_clear", view3_sha256=photo,
                    message="本轮交还记录齐全，复检时四进程已退、四锁和技能、手臂、Web 接口无占用。"
                    + view + "旧号禁止重发。此结果不授权复位或动作。")
    except (ValueError, LookupError, TypeError, AttributeError, OSError, SubprocessError,
            ImportError, RuntimeError, OverflowError) as exc:
        code = str(exc)
        reason = (code if isinstance(exc, ValueError) and code.isascii() and code.isidentifier()
                  and len(code) <= 80 else type(exc).__name__)
        return dict(out, reason=reason, message=f"暂停，未能确认{stage}。核对原号，勿复位、勿重发。")
