"""Contract examples only. G1_NAV and g1_transport are distinct sources."""
from copy import deepcopy
import json
from math import pi

import pytest

from scene_memory.posnav_review import review_navigation_log, review_posnav
from scene_memory.topagent_stations import review_station_view
from test_operation_view import limits, CUP
from test_topagent_observation_needs import frame, item


@pytest.fixture
def trial():
    scope = dict(run_id="run", task_id="task", navigation_call_id="nav-2", clock_id="steady")
    meta = dict(station_id="desk", frame_id="navmap", map_version="map", unit="m", angle_unit="rad")
    goal = dict(x=1., y=2., yaw=pi-.01)
    pose = dict(x=1.02, y=2., yaw=-pi+.01)
    station = dict(meta, goal=goal, position_tolerance_m=.05, yaw_tolerance_rad=.17)
    raw = dict(status="completed", reason="Final approach completed", stop_verified=False,
               pose=list(pose.values()), distance_m=.02, yaw_error_rad=.02)
    capture = dict(scope, **meta, goal=deepcopy(goal), reply=raw, source_ref="paired-reply", arrived_ns=10)

    def event(kind, stamp):
        return dict(scope, kind=kind, source_ref="ref/" + kind, status="completed", at_ns=stamp)

    nav = dict(scope, **meta, measured=True, final_pose=pose, alignment_error_m_rad=[.01, .01],
               arrival_ref=capture["source_ref"], stop_ref="independent-stop", arrived_ns=10,
               standstill_ns=15, stop_events=dict(StopMove=event("StopMove", 12),
                                                 BalanceStand=event("BalanceStand", 14)),
               control_events=dict(control_released=event("control_released", 16),
                                   receiver_accepted=event("receiver_accepted", 17)))
    data = dict(frame(item("cup", "cup", color="blue", bbox_xyxy=[290, 200, 350, 280])),
                image_size=[640, 480], timestamp_source="exposure", exposure_ns=18,
                clock_id="steady", after_call_id="nav-2")
    return dict(capture=capture, handoff=nav, stations={"desk": station}, inventory=data)


def full(trial):
    original = deepcopy(trial)
    result = review_station_view(**trial, skill="retrieve_cup", target=CUP,
                                 envelope=limits(trial["inventory"]))
    assert trial == original
    assert result["sent"] is result["execution_authorized"] is result["allows_motion"] is False
    return result


def cli_capture(trial, reply=None, returncode=0):
    capture = trial["capture"]
    terminal = capture.pop("reply")
    capture.update(stdout=json.dumps(terminal if reply is None else reply, ensure_ascii=False) + "\n",
                   returncode=returncode, args=[str(capture["goal"][axis]) for axis in ("x", "y", "yaw")])
    return capture


def test_real_transport_shape_requires_extra_controller_and_camera_sources(trial):
    assert review_posnav(trial["capture"])["status"] == "paused"
    result = full(trial)
    assert result["status"] == "host_review" and result["within_envelope"] is True
    assert result["navigation"]["status"] == "confirmed"
    assert result["navigation"]["yaw_error_rad"] == pytest.approx(.02)
    assert result["navigation"]["nav_evidence_ref"] == "paired-reply"
    trial["inventory"]["objects"]["cup"]["bbox_xyxy"] = [70, 180, 90, 210]
    assert full(trial)["status"] == "reselect_station"


@pytest.mark.parametrize("reply,code,reason", [
    (dict(status="pending", reason="请在 619 地图初始化定位", queued=False), 2, "navigation_preparing"),
    (dict(status="busy"), 1, "navigation_busy"),
    (dict(status="unknown", reason="停止未确认", interlock=True), 1, "navigation_state_unknown"),
    (dict(status="offline"), 1, "navigation_offline"),
    (dict(status="failed", reason="navigation_busy"), 1, "navigation_failed"),
    (dict(status="idle", ready=True, pose=[1, 2, 0]), 0, "navigation_idle"),
    (dict(status="idle", ready=False, pose=None), 0, "navigation_idle"),
    (dict(status="unlocked"), 0, "navigation_interlock_acknowledged"),
    (dict(status="stop_requested"), 0, "navigation_stop_requested"),
])
def test_g1config_saved_states_hold_original_call(trial, reply, code, reason):
    cli_capture(trial, reply, code)
    result = full(trial)
    nav = result["navigation"]
    assert result["status"] == nav["status"] == "paused"
    assert nav["reason"] == reason
    assert nav["transport_status"] == reply["status"] and nav["transport_reason"] == reply.get("reason")
    assert nav["request_id"] == "nav-2" and nav["nav_evidence_ref"] == "paired-reply"
    assert nav["arrival_verified"] is nav["stop_verified"] is nav["retry_allowed"] is False
    if reply["status"] == "pending":
        assert nav["queued"] is False
    if reply["status"] == "idle":
        assert nav["localization_ready"] is reply["ready"]


def test_g1config_completed_requires_independent_evidence_and_explicit_goal(trial):
    capture = cli_capture(trial)
    nav = review_posnav(capture, stations=trial["stations"])
    assert nav["transport_status"] == "completed" and nav["stop_verified"] is False
    assert nav["reason"] == "same_call_handoff_required"
    assert full(trial)["status"] == "host_review"
    capture["args"] = ["goal"]
    result = full(trial)
    assert result["status"] == "paused" and result["navigation"]["reason"] == "explicit_sent_goal_required"


@pytest.mark.parametrize("change,reason", [
    (dict(returncode=1), "g1config_exit_status_mismatch"),
    (dict(returncode=False), "g1config_exit_status_mismatch"),
    (dict(stdout='{"status":"completed","status":"idle"}'), "invalid_g1config_json"),
    (dict(stdout='{"status":"completed","pose":[NaN,0,0]}'), "invalid_g1config_json"),
    (dict(stdout='{"status":"completed",'), "invalid_g1config_json"),
    (dict(stdout='{"status":"pending","queued":true}', returncode=2), "invalid_g1config_queue_state"),
    (dict(reply={}), "original_g1config_stdout_required"),
    (dict(args=["2", "2", str(pi-.01)]), "sent_goal_mismatch"),
    (dict(args=["1", "2", "nan"]), "invalid_g1config_goal"),
    (dict(args=["1", "2", "7"]), "invalid_g1config_goal"),
    (dict(goal=dict(x=True, y=2, yaw=pi-.01)), "sent_goal_mismatch"),
])
def test_g1config_malformed_or_conflicting_capture_pauses(trial, change, reason):
    cli_capture(trial).update(change)
    view = full(trial)
    assert view["status"] == "paused"
    assert view["navigation"]["reason"] == reason
    assert view["navigation"]["retry_allowed"] is False


@pytest.mark.parametrize("delta", [
    dict(status="running"), dict(status="ready"), dict(status="failed"),
    dict(status="unconfirmed_stop"), dict(reason="fine_passage_blocked"),
    dict(interlock=True), dict(outcome="not_reached"), dict(feedback_error="stale"),
    dict(navigation_call_id="prior"),
    dict(stop_verified=True), dict(pose=[True, 2, 1]), dict(pose=[1, 2, 0]),
    dict(distance_m=-1), dict(yaw_error_rad=.04), dict(synthetic=True)])
def test_termination_never_overrides_failure(trial, delta):
    trial["capture"]["reply"].update(delta)
    assert full(trial)["status"] == "paused"


@pytest.mark.parametrize("mutate", [
    lambda t: t["capture"].update(navigation_call_id="other"),
    lambda t: t["capture"].update(source_ref="foreign"),
    lambda t: t["capture"].update(map_version="old"),
    lambda t: t["capture"].update(interlock=True),
    lambda t: t["capture"]["goal"].update(x=2.),
    lambda t: t["handoff"].update(alignment_error_m_rad=[.04, .01]),
    lambda t: t["handoff"].update(station_id="wrong"),
    lambda t: t["handoff"].update(stop_verified=False),
    lambda t: t["handoff"]["stop_events"].pop("BalanceStand"),
    lambda t: t["handoff"]["stop_events"]["StopMove"].update(at_ns=14),
    lambda t: t["handoff"]["control_events"]["receiver_accepted"].update(task_id="other"),
    lambda t: t["handoff"]["control_events"]["control_released"].update(source_ref="independent-stop"),
    lambda t: t["handoff"]["control_events"]["control_released"].update(at_ns=14),
    lambda t: t["handoff"]["control_events"]["receiver_accepted"].update(at_ns=19),
    lambda t: t["inventory"].update(timestamp_source="write"),
    lambda t: t["inventory"].update(exposure_ns=17),
    lambda t: t["inventory"].update(after_call_id="prior"),
    lambda t: t["inventory"].update(observation_call_id="nav-2"),
    lambda t: t["inventory"].update(robot_station="prior"),
    lambda t: t["inventory"].update(clock_id="device"),
])
def test_unlinked_arrival_or_stale_camera_never_reaches_skill_review(trial, mutate):
    mutate(trial)
    assert full(trial)["status"] == "paused"


def test_controller_log_preserves_rejection_incomplete_and_local_run_scope():
    def line(run, kind, **fields):
        return "[ros] G1_NAV " + json.dumps(dict(run=run, event=kind, **fields))
    lines = ["comment", line(237, "request", goal=[1, 2, 0], map_stamp_ns=50),
             line(237, "start"), line(238, "request", goal=[4, 5, 0]),
             line(237, "command", body_gap_m=.08, reason="obstacle_wait"),
             line(238, "rejected", reason="inflated"),
             line(237, "end", pose=[1.05, 2, 0], map_stamp_ns=91, reason="Final approach completed"),
             line(239, "end"), line(240, "request", goal=[1, True, 0]), "G1_NAV {bad"]
    result = review_navigation_log(lines)
    finished, rejected, lost, bad = result["traces"]
    assert finished["map_stamps_ns"] == [50, 91]
    assert finished["distance_m"] == pytest.approx(.05)
    assert finished["status"] == "command_ended" and finished["stop_verified"] is False
    assert finished["min_body_gap_m"] == .08 and finished["commands"] == 1
    assert finished["changes"][2]["reason"] == "obstacle_wait"
    assert rejected["reason"] == "inflated" and rejected["status"] == "rejected"
    assert lost["status"] == "incomplete_trace" and bad["status"] == "invalid_trace"
    assert result["malformed_lines"] == [10] and result["execution_authorized"] is False
