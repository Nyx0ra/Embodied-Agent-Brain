"""Controlled records only. No robot, display, camera or service calls."""
from copy import deepcopy

import pytest

from scene_memory.cup_arrival import review_cup_arrival
from scene_memory.single_cup_handoff import review_handoff
from single_cup_handoff_cases import handoff_case
from test_cup_perception import _view
from test_posnav_phases import field20, linked, trial


@pytest.fixture
def arrival(field20):
    rows = handoff_case(field20)
    rows.pop("returned")
    data, plan = rows["inventory"], rows["plan"]
    view = _view()
    pair = view["capture"]
    # Controlled headers exercising the pinned B camera profile.
    pair["serial"] = "123456789012"
    for key in ("dexhand", "baseline_dexhand"):
        pair[key]["meta"]["serial_number"] = pair["serial"]
    pair.update({k: data[k] for k in ("run_id", "task_id", "observation_call_id", "map_version")})
    data.update(source_kind="dexhand", source_id=pair["serial"], camera_session=pair["session"],
                frame_id=pair["frame_id"], web_frame_id=pair["web_frame_id"], frames=[pair["frame_id"]],
                image_sha256=pair["sha256"], depth_sha256=pair["depth_sha256"], robot_station="desk",
                pose_id="desk-stance-1", objects={}, after_call_id=None,
                evidence_ref="dexhand:{serial}:{session}:{frame_id}".format(**pair),
                device_timestamp_ms=pair["device_timestamp_ms"])
    data.pop("relation_evidence")
    rows["handoff"]["observation_link"].update(
        {k: data[k] for k in ("image_sha256", "evidence_ref", "after_call_id")})
    nav = review_handoff(**rows)["navigation"]
    reg = {k: v for k, v in plan.items() if k != "station"}
    reg.update({k: data[k] for k in ("image_sha256", "depth_sha256", "clock_id", "pose_id", "map_version",
                                     "exposure_ns", "observation_call_id", "evidence_ref")})
    reg.update(station_id="desk", coordinate_frame=plan["station"]["frame_id"],
               backend_exit_ref=rows["backend_exit"]["source_ref"], pose_after_settle=nav["pose_after_settle"],
               table="B", fixed_view_verified=True, direction_verified=True, participant_left="image_right",
               no_intervening_motion=True, independent_of_executor=True, calibration_ref="calibration-B",
               source_ref="registered-observer")
    return dict(rows, registration=reg, view=view)


def test_settled_registered_arrival_reads_pixels_without_permitting_grasp(arrival):
    original = deepcopy(arrival)
    row = review_cup_arrival(**arrival)
    assert row["status"] == "candidate" and row["slot"] == "center", row
    assert row["navigation_call_id"] == "nav-2" and row["request_id"] == "dispatch"
    assert row["recorded_time_only"] and not row["ready_for_fixed"]
    assert not any(row[k] for k in ("allows_motion", "sent", "execution_authorized", "physical_result_verified"))
    assert "x" not in row and arrival == original
    assert review_cup_arrival(**arrival, unresolved="prior")["status"] == "query_original_only"


@pytest.mark.parametrize(("path", "value"), [
    ("capture.motion_update.reply.request_id", "other"),
    ("handoff.stop_events.BalanceStand.status", "unknown"),
    ("handoff.stop_events.StopMove.at_ns", 24),
    ("handoff.control_events.receiver_accepted.at_ns", 18),
    ("backend_exit", None),
    ("backend_exit.onboard_navigation_present", True),
    ("registration", None),
    ("registration.transform_version", "other"),
    ("registration.pose_after_settle.x", 1.02),
    ("registration.participant_left", "image_left"),
    ("registration.fixed_view_verified", False),
    ("registration.no_intervening_motion", False),
    ("registration.source_ref", "nav-exit"),
    ("inventory.exposure_ns", 15),
    ("inventory.objects", {"cup": dict(noun="cup", bbox_xyxy=[62, 210, 144, 340])}),
    ("view.capture.observation_call_id", "other"),
    ("view.capture.session", "other"),
    ("view.depth", b"unpaired"),
])
def test_unverified_view_or_handoff_never_gives_a_slot(arrival, path, value):
    *keys, field = path.split(".")
    obj = arrival
    for k in keys:
        obj = obj[k]
    obj[field] = value
    row = review_cup_arrival(**arrival)
    assert row["status"] == "paused" and row["reason"] and "slot" not in row, row
    assert not row["ready_for_fixed"] and not row["allows_motion"]
