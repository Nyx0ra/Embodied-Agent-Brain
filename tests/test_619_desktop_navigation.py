"""Require exact goal comparison while leaving both logs' IDs and clocks unlinked."""
import json
from math import inf, nextafter

import pytest

from scripts.review_619_desktop_navigation import CONTROLLER, DESKTOP, main, review_desktop_navigation


def test_duplicate_goal_candidates_are_never_picked_by_time_or_reply_id(tmp_path):
    desktop = tmp_path / "nav-window.log"
    desktop.write_text(
        "2026-12-24 13:17:04,299 goal adjusted 0.05 m: (1.05, 2.0, 1.0) -> (1.0, 2.0, 1.0)\n"
        "2026-12-24 13:17:04,310 /g1/navigation/start 已发出请求，等待反馈… [state=idle]\n"
        "2026-12-24 13:17:04,320 start result via navigation status: "
        "{'goal_stamp_ns': 1798089424299000000, 'reply_id': 1, 'success': True}\n"
        "2026-12-24 13:17:07,000 end after plan: same text\n", encoding="utf-8")
    controller = tmp_path / "controller.log"

    def ros(stamp, **row):
        return f"[INFO] [{stamp}] [g1_navigation]: G1_NAV {json.dumps(row)}\n"

    adjacent_yaw = nextafter(1., inf)
    controller.write_text("".join(
        ros(f"179808942{3+run}.121234567", run=run, event="request",
            pose_stamp_ns=(1798089423+run)*10**9, goal=[x, 2., yaw])
        + ros(f"179808942{3+run}.201234567", run=run, event="rejected", reason="same text")
        for run, x, yaw in ((1, 1., 1.), (2, 1., adjacent_yaw), (3, 1.000001, 1.),
                            (4, 1., nextafter(adjacent_yaw, inf)))), encoding="utf-8")
    out = tmp_path / "report.json"
    assert main(["--desktop", str(desktop), "--controller", str(controller), "--output", str(out)]) == 0
    report = json.loads(out.read_bytes())
    group, = report["groups"]
    assert [candidate["run"] for candidate in group["controller_goal_candidates"]] == [1, 2]
    assert group["start_reply_events"][0]["reply_id"] == 1 and report["unmatched_controller_runs"] == [3, 4]
    assert not group["same_invocation_verified"] and not report["stop_verified"]


def test_saved_station_log_has_ten_goal_candidates_and_distinct_source_ids():
    if not DESKTOP.is_file() or not CONTROLLER.is_file():
        pytest.skip("optional 619 originals")
    report = review_desktop_navigation()
    assert not any(report["malformed_lines"].values()) and not report["unmatched_controller_runs"]
    assert len(report["groups"]) == 10
    first, *_, last = report["groups"]
    assert first["adjustment"]["line"] == 59 and first["terminal_events"] == first["start_reply_events"] == []
    assert first["controller_goal_candidates"][0]["time_comparison"]["request_minus_adjustment_ms"] > 500_000
    assert all(len(group["controller_goal_candidates"]) == 1 and not group["same_invocation_verified"]
               for group in report["groups"])
    assert sum(group["controller_goal_candidates"][0]["controller_minus_desktop_yaw_rad"] != 0
               for group in report["groups"]) == 6
    assert last["start_reply_events"][0]["reply_id"] == 1383981762179
    assert last["controller_goal_candidates"][0]["run"] == 1383979320157
    assert last["controller_goal_candidates"][0]["distance_m"] == pytest.approx(.131519, abs=1e-6)
    assert not report["original_host_call_verified"] and not report["control_handoff_verified"]
