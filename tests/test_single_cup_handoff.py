"""One controlled 619 station review. No process, sensor or command calls."""
from copy import deepcopy
from math import nan

import pytest

from scene_memory.single_cup_handoff import review_handoff, station_for_goal
from single_cup_handoff_cases import handoff_case
from test_posnav_phases import field20, linked, trial


def test_plan_to_stopped_to_closed_window_has_distinct_evidence(field20):
    case = handoff_case(field20, offset_ns=10**9)
    original = deepcopy(case)
    plan = case["plan"]
    station = plan["station"]
    assert station_for_goal(station["goal"], station_id="desk", map_version="map",
                            position_tolerance_m=.05, yaw_tolerance_rad=.17) == station
    result = review_handoff(plan)
    assert result["status"] == "planned" and result["argv"] == ["bash", "run.sh", "nav", *case["capture"]["args"]]
    stop = dict(case["handoff"])
    stop.pop("control_events")
    stopped = review_handoff(plan, capture=case["capture"], handoff=stop)
    assert stopped["status"] == "stop_confirmed" and stopped["stop_verified"] and not stopped["ready_for_fixed"]
    review = review_handoff(plan, capture=case["capture"], handoff=case["handoff"], inventory=case["inventory"])
    assert review["status"] == "arrival_review" and not review["ready_for_fixed"]
    fixed = review_handoff(**dict(case, returned=None))
    assert fixed["status"] == "ready_for_fixed" and fixed["ready_for_fixed"], fixed
    assert fixed["navigation"]["request_id"] == plan["navigation_call_id"]
    assert fixed["navigation"]["transport_request_id"] == plan["request_id"]
    for key in ("image_sha256", "camera_session", "clock_id", "exposure_ns", "frame_id"):
        assert fixed[key] == case["inventory"][key]
    final = review_handoff(**case)
    assert final["status"] == "ready_for_navigation" and final["ready_for_navigation"], final
    assert final["fixed_parent"]["run_id"] != plan["run_id"]
    assert final["localization_recheck_required"] and not final["ready_for_fixed"]
    assert case == original
    for row in (result, stopped, review, fixed, final):
        assert not any(row[k] for k in ("sent", "retry_allowed", "execution_authorized",
                                         "physical_result_verified", "allows_motion"))


@pytest.mark.parametrize(("path", "value"), [
    ("plan.station.goal.yaw", nan), ("plan.request_id", "other"), ("capture.args", ["goal"]),
    ("capture.motion_update.reply.request_id", "other"), ("capture.timed_out", True),
    ("handoff.stop_events.BalanceStand.status", "unknown"), ("handoff.control_events.receiver_accepted.at_ns", 18),
    ("backend_exit.at_ns", 18), ("backend_exit.onboard_navigation_present", True),
    ("backend_exit.channels.nav", "exclusive"), ("backend_exit.controller_session", "other"),
    ("backend_exit.navigation_listener", True), ("backend_exit.active_controllers", ["nav"]),
    ("returned.window.original.last_hand_state", "holding"), ("returned.window.original.query", {"id": "late"}),
    ("returned.window.original.receiver_guard", "hold"), ("returned.window.status", "never_armed"),
    ("returned.link.arrival_image_sha256", "e"*64), ("returned.link.operation_call_id", "different"),
    ("returned.site.lease_owner", ["other"]), ("returned.site.at_ns", 60), ("returned.site.pending", True),
    ("returned.closed.release_sha256", "other"), ("returned.released.ref", "window-other")
])
def test_missing_or_foreign_stage_blocks_next_operation(field20, path, value):
    case = handoff_case(field20)
    node = case
    *keys, key = path.split(".")
    for component in keys:
        node = node[component]
    node[key] = value
    result = review_handoff(**case)
    assert result["status"] == "paused" and result["blocked_at"] and result["reason"]
    assert not result["ready_for_fixed"] and not result["ready_for_navigation"]


def test_handoff_cannot_skip_a_stage_or_restore_an_uncertain_place(field20):
    case = handoff_case(field20)
    assert review_handoff(**dict(case, backend_exit=None))["status"] == "paused"
    case["returned"]["window"]["children"][1]["completed"] = None
    assert review_handoff(**case)["reason"] == "original_grasp_and_place_required"
