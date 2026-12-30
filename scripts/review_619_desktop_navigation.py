"""Compare the saved 619 desktop and controller logs without attaching a host call."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from math import inf, nextafter
from pathlib import Path
import re

from scene_memory.posnav_review import review_desktop_navigation_log, review_navigation_log
from scripts.review_619_stations import ARCHIVE, _controller_window


DESKTOP = Path("data/station/nav-window.log")
CONTROLLER = ARCHIVE / "G1_NAV_1224_1324.log"
FIELD_DAY = "2026-12-24"
FIELD_ZONE = timezone(timedelta(hours=8))
_ROS_STAMP = re.compile(r"^\[[A-Z]+\] \[(\d+)\.(\d{9})\] \[g1_navigation\]: G1_NAV ")


def _line(rows, number):
    return rows[number - 1].strip()


def _desktop_event(lines, line, **data):
    stamp = _line(lines, line).split(" ", 2)[:2]
    iso = datetime.strptime(" ".join(stamp), "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=FIELD_ZONE)
    epoch_ns = int(iso.replace(microsecond=0).timestamp()) * 10**9 + iso.microsecond * 1000
    return dict(line=line, local_time=iso.isoformat(timespec="milliseconds"), epoch_ns=epoch_ns, **data)


def _desktop_groups(lines, parsed):
    adjustments = [row for row in parsed["adjustments"] if _line(lines, row["line"]).startswith(FIELD_DAY)]
    relevant_replies = {row["line"]: row for row in parsed["start_replies"]}
    for n, adjustment in enumerate(adjustments):
        first = adjustment["line"]
        after = adjustments[n + 1]["line"] if n + 1 < len(adjustments) else len(lines) + 1
        starts, replies, ends = [], [], []
        for number in range(first + 1, after):
            text = _line(lines, number)
            if not text.startswith(FIELD_DAY):
                continue
            if "/g1/navigation/start 已发出请求" in text:
                starts.append(_desktop_event(lines, number))
            if number in relevant_replies:
                reply = {k: v for k, v in relevant_replies[number].items() if k != "line"}
                replies.append(_desktop_event(lines, number, **reply))
            if " end after " in text:
                phase, reason = text.split(" end after ", 1)[1].split(": ", 1)
                ends.append(_desktop_event(lines, number, phase=phase, reason=reason))
        yield dict(adjustment=_desktop_event(lines, **adjustment),
                   navigation_start_events=starts, start_reply_events=replies, terminal_events=ends)


def _controller_stamp(lines, number):
    match = _ROS_STAMP.match(_line(lines, number))
    if match is None:
        raise ValueError(f"controller line {number} has no original ROS log timestamp")
    s, ns = map(int, match.groups())
    local = datetime.fromtimestamp(s, FIELD_ZONE).strftime("%Y-%m-%dT%H:%M:%S")
    return dict(line=number, local_time=f"{local}.{ns:09d}+08:00", epoch_ns=s * 10**9 + ns)


def _delta_ms(later, earlier):
    return (later - earlier) / 1_000_000


def _comparable_goal(desk, controller):
    yaw = desk["yaw"]
    return (desk["x"] == controller["x"] and desk["y"] == controller["y"]
            and controller["yaw"] in (yaw, nextafter(yaw, -inf), nextafter(yaw, inf)))


def _compare(desktop, trace, lines):
    start = _controller_stamp(lines, trace["first_line"])
    terminal = _controller_stamp(lines, trace["last_line"])
    adjustment_ns = desktop["adjustment"]["epoch_ns"]
    timing = dict(request_minus_adjustment_ms=_delta_ms(start["epoch_ns"], adjustment_ns))
    if len(desktop["navigation_start_events"]) == 1:
        launch, = desktop["navigation_start_events"]
        timing["request_minus_desktop_start_ms"] = _delta_ms(start["epoch_ns"], launch["epoch_ns"])
    if len(desktop["start_reply_events"]) == 1:
        reply, = desktop["start_reply_events"]
        timing["reply_goal_stamp_minus_adjustment_ms"] = _delta_ms(reply["goal_stamp_ns"], adjustment_ns)
    outcomes = [dict(desktop_line=row["line"], same_reason=row["reason"] == trace["reason"],
                     desktop_minus_controller_ms=_delta_ms(row["epoch_ns"], terminal["epoch_ns"]))
                for row in desktop["terminal_events"]]
    yaw_delta = trace["goal"]["yaw"] - desktop["adjustment"]["adjusted_goal"]["yaw"]
    return dict(trace, controller_minus_desktop_yaw_rad=yaw_delta,
                request_log=start, terminal_log=terminal, time_comparison=timing,
                desktop_terminal_comparisons=outcomes)


def review_desktop_navigation(desktop=DESKTOP, controller=CONTROLLER):
    """Compare full-precision goals; never choose a run by timestamps."""
    desktop, controller = Path(desktop), Path(controller)
    desktop_lines = desktop.read_text(encoding="utf-8-sig").splitlines()
    controller_lines = controller.read_text(encoding="utf-8-sig").splitlines()
    parsed_desktop = review_desktop_navigation_log(desktop_lines)
    parsed_controller = review_navigation_log(controller_lines)
    window = _controller_window(parsed_controller["traces"], controller.as_posix())
    groups, matched = [], set()
    for group in _desktop_groups(desktop_lines, parsed_desktop):
        goal = group["adjustment"]["adjusted_goal"]
        candidates = [_compare(group, trace, controller_lines) for trace in window["traces"]
                      if _comparable_goal(goal, trace["goal"])]
        matched.update(candidate["run"] for candidate in candidates)
        groups.append(dict(group, controller_goal_candidates=candidates, same_invocation_verified=False))
    other = [_desktop_event(desktop_lines, i, text=row.split(" ", 2)[-1])
             for i, row in enumerate(desktop_lines, 1) if row.startswith(FIELD_DAY)
             and any(endpoint in row for endpoint in ("/g1/live_bev/start", "/g1/navigation/stop"))]
    return dict(status="offline_diagnostics", field_day=FIELD_DAY, display_timezone="UTC+08:00",
                sources=dict(desktop=desktop.as_posix(), controller=window["source"]),
                clock_comparison="display_and_ros_timestamps_only_no_clock_alignment_proof",
                controller_window={k: window[k] for k in ("start", "end_exclusive", "selection")},
                selection="exact_xy_equal_or_adjacent_binary64_yaw_no_time_or_reply_id_join",
                desktop_context="events_between_adjustments_without_explicit_invocation_link",
                groups=groups, desktop_map_and_stop_events=other,
                unmatched_controller_runs=[row["run"] for row in window["traces"] if row["run"] not in matched],
                malformed_lines=dict(desktop=parsed_desktop["malformed_lines"],
                                     controller=parsed_controller["malformed_lines"]),
                original_host_call_verified=False, runtime_map_verified=False, stop_verified=False,
                control_handoff_verified=False, sent=False, execution_authorized=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", type=Path, default=DESKTOP)
    parser.add_argument("--controller", type=Path, default=CONTROLLER)
    parser.add_argument("--output", type=Path, help="Write a new report. Defaults to stdout.")
    args = parser.parse_args(argv)
    try:
        report = review_desktop_navigation(args.desktop, args.controller)
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    body = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(body + "\n")
    else:
        print(body)
    return 2 if not report["groups"] or any(report["malformed_lines"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
