"""Read a 619 G1config handoff/logs export. Never issue an action or a receipt.

G1config 1ddb0c9 / 0ac769e. The shared-camera client reports a ZMQ publish,
not actuator acceptance. The native files contain no Agent call id, camera
frame id, weight digest, independent standstill or observation of the result.
"""
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
import re

from .topagent_skills import DOCUMENTED, SHELF
from .v6_log import _matches


_STEP = DOCUMENTED[SHELF]
_CLIENT = (
    f"{SHELF} {_STEP}",
    "共享 RGB 在线 (480, 640, 3)",
    "已连接模型，等待相机和身体、双手反馈。",
    f"{SHELF} · {_STEP} 步已就绪。等 SONIC 持权后在交接栏按 Enter 执行。",
    "首个策略动作已发出。",
)
_SPORT = (
    r"7110 返回 0，已进入 1000。SONIC 正向平滑 0\.5 秒。",
    "已允许 VLA 输出。",
    "已关闭 VLA 输入，切回 SONIC 站立。",
    r"7111\(2\) 返回 0，回读 80[12]，用户写端已停止。",
    r"sport 7101\(501\) 返回 0，回读 501，目标 501",
    "已回到宇树常规运控 501。",
)


def _read(directory, name):
    path = directory / name
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("non-regular handoff file")
    if not path.exists():
        return None
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("unexpected log size")
    return path.read_text(encoding="utf-8")


def _sport(lines):
    # sport_handoff.log() uses the local workstation wall clock to seconds.
    local = timezone(timedelta(hours=8))
    times, messages = [], []
    for line in lines:
        if line[19:20] != " ":
            raise ValueError("missing sport timestamp")
        dt = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=local)
        times.append(int(dt.timestamp()))
        messages.append(line[20:])
    return times, messages


def _check_window(row, times, request, ended_ns):
    start = request.get("started_ns")
    if (("started_ns" in request and (type(start) is not int or start <= 0))
            or (ended_ns is not None and (type(ended_ns) is not int or ended_ns <= 0))
            or (start is not None and ended_ns is not None and start >= ended_ns)):
        row["issues"].append("invalid_window")
    elif times and (start is not None or ended_ns is not None):
        # Copies lose mtime. Compare only logged seconds, never infer identity.
        row["time_compatible"] = ((start is None or min(times) >= start // 10**9)
                                  and (ended_ns is None or max(times) <= ended_ns // 10**9))
        if not row["time_compatible"]:
            row["issues"].append("outside_window")


def review_shelf_return(logs_dir, *, request=None, ended_ns=None):
    """Review one exported session, never guess which check.* belongs to a call.

    Optionally pass the existing handoff.json and a same-clock end bound in
    Unix ns. False flags mean evidence is insufficient, not that nothing ran.
    A report must never be passed to TopAgent as a control receipt.
    """
    issues = []
    row = dict(status="missing", directory=None, issues=issues,
               selection_reported=False, shared_rgb_reported=False, ready_reported=False,
               go_reported=False, policy_output_reported=False, return_501_reported=False,
               request_matches_selection=None, time_compatible=None,
               agent_call_linked=False, control_returned=False,
               execution_authorized=False, physical_result_verified=False)
    root = Path(logs_dir)
    try:
        if root.is_symlink():
            raise ValueError("linked root")
        runs = [p for p in root.iterdir() if p.name.startswith("check.")] if root.is_dir() else []
        if not runs:
            return dict(row, issues=["no_check_directory"])
        if len(runs) != 1:  # rig.py opens a second directory on RelayStopped.
            return dict(row, status="ambiguous", issues=["multiple_check_directories"])
        directory = runs[0]
        if (not re.fullmatch(r"check\.[A-Za-z0-9_]{8}", directory.name)
                or directory.is_symlink() or not directory.is_dir()):
            raise ValueError("invalid session")
        row["directory"] = directory.name
        client, sport, relay = [(_read(directory, name + ".log") or "").splitlines()
                                for name in ("client", "sport", "relay")]
        markers = {k: _read(directory, k) for k in ("ready", "go", "stop")}
    except (OSError, ValueError, OverflowError):
        return dict(row, status="conflict", issues=["invalid_native_files"])
    try:
        times, messages = _sport(sport)
    except (ValueError, OverflowError, OSError):
        # A damaged timestamp must not conceal the client's publish report.
        times, messages = [], []
        issues.append("invalid_sport_timestamp")

    selections = [line for line in client if re.fullmatch(r"[a-z][a-z_0-9]* [0-9]+", line)]
    row["selection_reported"] = selections == [_CLIENT[0]]
    row["shared_rgb_reported"] = _CLIENT[1] in client
    row["ready_reported"] = _CLIENT[3] in client and markers["ready"] == ""
    row["go_reported"] = _SPORT[1] in messages and markers["go"] == ""
    row["policy_output_reported"] = _CLIENT[-1] in client
    if request is not None and selections:
        row["request_matches_selection"] = (row["selection_reported"]
                                            and _matches(request, task=SHELF, step=_STEP))
        if not row["request_matches_selection"]:
            issues.append("request_mismatch")
    if request is not None and not isinstance(request, dict):
        issues.append("invalid_request")
    else:
        _check_window(row, times, request or {}, ended_ns)

    if selections and not row["selection_reported"]:
        issues.append("unexpected_selection")
    events = [line for line in client if line in _CLIENT]
    if events != list(_CLIENT[:len(events)]) or any(
            ("步已就绪" in line and line != _CLIENT[3])
            or (line.startswith("共享 RGB 在线") and line != _CLIENT[1]) for line in client):
        issues.append("client_sequence_conflict")
    if any(v not in (None, "") for v in markers.values()):
        issues.append("invalid_marker")
    # enable_ai can switch to 501 before takeover. An idle exit can also
    # report 501. Neither belongs to the release sequence after 7110.
    first = next((i for i, line in enumerate(messages) if line.startswith("7110 ")), len(messages))
    stages = [i for line in messages[first:] for i, pattern in enumerate(_SPORT)
              if re.fullmatch(pattern, line)]
    row["return_501_reported"] = stages == list(range(len(_SPORT)))
    if (stages != sorted(set(stages)) or times != sorted(times)
            or (first < len(messages) and _SPORT[1] in messages[:first])):
        issues.append("handoff_order_conflict")
    if any(re.search(r"^(7110|7111)|^sport 7101\(501\)", line)
           and not any(re.fullmatch(pattern, line) for pattern in _SPORT)
           for line in messages):
        issues.append("handoff_rpc_conflict")
    if re.search(r"暂停策略输出|状态重新推理|Traceback|中继停发|DDS 写入失败|指令超时|"
                 r"resumed_from_live_lowcmd|尚未确认退出|未确认进入 501", "\n".join(client + relay + messages)):
        issues.append("interrupted_session")
    writes = [line for line in relay if line.startswith("body_writes=")]
    if issues:
        row["status"] = "conflict"
    for flag in ("selection", "shared_rgb", "ready", "go", "policy_output", "return_501"):
        if not row[flag + "_reported"]:
            issues.append("missing_" + flag)
    if markers["stop"] != "":  # Also touched in finally on abort. Never sufficient.
        issues.append("missing_stop")
    number = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    summary = len(writes) == 1 and re.fullmatch(
        rf"body_writes=[1-9][0-9]* max_leg_step_deg={number} max_abs_roll_pitch_deg={number}",
        writes[0])
    if not summary or not all(isfinite(float(v)) for v in summary.groups()):
        issues.append("missing_relay_writes")
    if row["status"] != "conflict":
        row["status"] = "incomplete" if issues else "native_trace_only"
    return row


if __name__ == "__main__":
    import argparse
    import json

    from core.structured_output import strict_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs_dir", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--ended-ns", type=int)
    args = parser.parse_args()
    request = strict_json(args.request.read_bytes()) if args.request else None
    if args.request and not isinstance(request, dict):
        parser.error("expected a handoff object")
    result = review_shelf_return(args.logs_dir, request=request, ended_ns=args.ended_ns)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "native_trace_only" else 1)
