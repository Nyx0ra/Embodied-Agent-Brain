"""Contract examples only. G1_NAV and g1_transport are distinct sources."""
from copy import deepcopy
import json
from math import pi

import pytest

from scene_memory.operation_view import review_arrived_view
from scene_memory.posnav_review import review_navigation_log, review_posnav
from scene_memory.topagent_stations import review_station_view
from scripts.review_619_stations import main, review_navigation_archive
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


@pytest.fixture
def linked(trial):
    """A retained caller association. The controller does not emit a host ID."""
    cap, data = trial["capture"], trial["inventory"]
    scope = {k: cap[k] for k in ("run_id", "task_id", "navigation_call_id", "clock_id")}

    def line(event, **fields):
        return "G1_NAV " + json.dumps(dict(run=51, event=event, **fields))

    lines = [line("request", goal=list(cap["goal"].values())), line("start"),
             line("command", pose_stamp_ns=120), line("end", reason=cap["reply"]["reason"],
                                                     pose=cap["reply"]["pose"], pose_stamp_ns=130)]
    log = dict(controller_session="boot-9", frame_id="navmap", map_version="map",
               source_ref="navigation.log", lines=lines)
    cap["controller_link"] = dict(scope, arrival_ref=cap["source_ref"], run=51, controller_session="boot-9",
                                  source_ref="host-dispatch-2", log=log)
    cli_capture(trial)
    data["after_call_id"] = "object-action"
    trial["handoff"]["observation_link"] = dict(scope, source_ref="observation-link", **{k: data[k] for k in (
        "observation_call_id", "after_call_id", "exposure_ns", "image_sha256", "evidence_ref")})
    return dict(trial, require_controller=True)


@pytest.fixture
def arrival_and_refresh(linked):
    data = linked["inventory"]
    data.update(robot_station="desk", pose_id="desk-pose-1")
    data["objects"]["cup"].update(instance_id="blue-instance", identity_method="physical_marker",
                                  identity_verified=True, identity_ref="marker-review")
    arrival = review_posnav(**linked)
    assert arrival["controller_verified"] and arrival["status"] == "confirmed"
    latest = deepcopy(data)
    new = dict(evidence_ref="coral:camera:cam:5", observation_call_id="call5", image_sha256="b"*64)
    latest.update(new, observation_id="obs5", after_call_id=None, frame_id=5, frames=[5], exposure_ns=25,
                  device_timestamp_ms=105., scene_version=4)
    latest["relation_evidence"].update(new)
    return arrival, data, latest


def arrived(data, arrival, *, oid="cup", **options):
    return review_arrived_view(data, skill="move_slot", object_id=oid, arrival=arrival,
                               envelope=limits(data, oid=oid, skill="move_slot"), **options)


def test_arrival_review_survives_a_new_camera_frame_without_rewriting_navigation(arrival_and_refresh):
    arrival, data, latest = arrival_and_refresh
    before = deepcopy(arrival)
    assert arrived(data, arrival)["status"] == "host_review"
    latest["objects"]["updated-id"] = latest["objects"].pop("cup")
    latest["objects"]["updated-id"]["id"] = "updated-id"
    for after_call in (None, "other-object-action"):
        latest["after_call_id"] = after_call
        result = arrived(latest, arrival, oid="updated-id")
        assert result["status"] == "host_review", result
        assert result["arrival_observation_call_id"] == data["observation_call_id"]
        assert result["observation_call_id"] == "call5" and result["request_id"] == "nav-2"
        assert result["target_id"] == "updated-id" and not result["allows_motion"]
    assert arrival == before


@pytest.mark.parametrize("change,reason", [
    ("station", "arrival_station_or_camera_changed"), ("map", "arrival_station_or_camera_changed"),
    ("clock", "arrival_station_or_camera_changed"), ("pose", "same_station_base_pose_required"),
    ("no_pose", "same_station_base_pose_required"), ("refreshed", "fresh_same_station_exposure_required"),
    ("older", "fresh_same_station_exposure_required"), ("overlap", "fresh_same_station_exposure_required"),
    ("nav_reused", "fresh_same_station_exposure_required"), ("controller", "controller_linked_arrival_required"),
    ("foreign_instance", "arrival_target_identity_conflict"), ("no_identity", "unverified_instance"),
    ("changed_original", "arrival_frame_changed"), ("changed_same_id", "arrival_target_identity_conflict"),
])
def test_arrival_is_not_a_blanket_clearance_for_other_views(arrival_and_refresh, change, reason):
    arrival, original, latest = arrival_and_refresh
    if change == "station":
        latest["robot_station"] = "long"
    elif change == "map":
        latest["map_version"] = "other"
    elif change == "clock":
        latest["clock_id"] = "another"
    elif change == "pose":
        latest["pose_id"] = "manually-moved"
    elif change == "no_pose":
        latest.pop("pose_id")
    elif change == "refreshed":
        latest["scene_version"] = original["scene_version"]
    elif change == "older":
        latest["device_timestamp_ms"] = original["device_timestamp_ms"]
    elif change == "overlap":
        latest["exposure_error_ns"] = latest["exposure_ns"] - original["exposure_ns"]
    elif change == "nav_reused":
        latest["after_call_id"] = arrival["request_id"]
    elif change == "controller":
        arrival["controller_verified"] = False
    elif change == "foreign_instance":
        latest["objects"]["cup"]["instance_id"] = "another-cup"
    elif change == "no_identity":
        latest["objects"]["cup"]["identity_method"] = "tracker"
    elif change == "changed_original":
        latest = original
        latest["objects"]["cup"]["bbox_xyxy"][0] += 1
    else:
        latest["objects"]["cup"]["color"] = "white"
    result = arrived(latest, arrival)
    assert result["reason"] == reason and result["status"] != "host_review", result
    assert result["within_envelope"] is None


def test_arrival_and_later_frame_each_need_their_own_calibrated_reach(arrival_and_refresh):
    arrival, original, latest = arrival_and_refresh
    stale = limits(original, skill="move_slot")
    result = review_arrived_view(latest, skill="move_slot", object_id="cup", arrival=arrival, envelope=stale)
    assert result["status"] == "needs_skill_evidence"
    latest["objects"]["cup"]["bbox_xyxy"] = [450, 200, 500, 300]
    assert arrived(latest, arrival)["reason"] == "center_outside_profile"
    assert arrived(latest, arrival, attempts=1)["reason"] == "budget_exhausted"


def test_rekeying_a_same_colour_replacement_cannot_reuse_arrival_identity(arrival_and_refresh):
    arrival, _, latest = arrival_and_refresh
    latest["objects"]["other"] = dict(latest["objects"].pop("cup"), id="other", instance_id="other-blue")
    result = arrived(latest, arrival, oid="other")
    assert result["reason"] == "arrival_target_identity_conflict"
    assert result["status"] == "paused"


def test_controller_correlation_preserves_native_action_and_plain_observe(linked):
    data = linked["inventory"]
    for action in ("object-action", None):
        data["after_call_id"] = linked["handoff"]["observation_link"]["after_call_id"] = action
        view = review_station_view(**linked, target=CUP, skill="retrieve_cup", envelope=limits(data))
        nav = view["navigation"]
        assert view["status"] == "host_review" and nav["status"] == "confirmed"
        assert nav["controller_verified"] and nav["controller_run"] == 51 and nav["request_id"] == "nav-2"
        assert nav["after_call_id"] == action and not nav["sent"] and not nav["retry_allowed"]
    linked["capture"].pop("controller_link")
    assert review_posnav(**linked)["reason"] == "controller_link_required"


def test_controller_failures_and_reused_local_runs_never_upgrade_a_reply(linked):
    log = linked["capture"]["controller_link"]["log"]
    original = list(log["lines"])
    for bad in (original + original, original[:-1], original + ["G1_NAV {bad"],
                original[:-1] + [original[-1].replace("Final approach completed", "body_clearance timeout")],
                original[:-1] + [original[-1].replace("1.02", "1.03")]):
        log["lines"] = bad
        nav = review_posnav(**linked)
        assert nav["blocked_at"] == "controller" and nav["status"] == "paused"
        assert nav["arrival_verified"] is nav["retry_allowed"] is False
    log.update(lines=original, controller_session="old")
    assert review_posnav(**linked)["reason"] == "same_controller_log_required"
    log.update(controller_session="boot-9", map_version="old")
    assert review_posnav(**linked)["reason"] == "same_controller_log_required"


def test_last_verified_stage_survives_unknown_stop_and_stale_frame(linked):
    linked["inventory"]["exposure_error_ns"] = 1  # lower bound coincides with handover
    nav = review_posnav(**linked)
    assert nav["blocked_at"] == "camera" and nav["control_returned"] and not nav["fresh_frame"]
    linked["inventory"].pop("exposure_error_ns")
    linked["handoff"]["observation_link"]["after_call_id"] = "foreign"
    assert review_posnav(**linked)["reason"] == "same_call_observation_link_required"
    del linked["handoff"]["control_events"]["receiver_accepted"]
    nav = review_posnav(**linked)
    assert nav["blocked_at"] == "handoff" and nav["stop_verified"] and not nav["control_returned"]
    del linked["handoff"]["stop_events"]["StopMove"]
    nav = review_posnav(**linked)
    assert nav["blocked_at"] == "stop" and nav["arrival_verified"] and not nav["stop_verified"]
    linked["handoff"]["alignment_error_m_rad"] = [.05, .01]
    nav = review_posnav(**linked)
    assert nav["blocked_at"] == "arrival" and not nav["arrival_verified"]


def test_missing_navigation_archive_cannot_confirm_stop_or_arrival(tmp_path):
    report = review_navigation_archive(tmp_path)
    assert set(report["errors"]) == {"map", "controller"}
    assert report["status"] == "paused" and report["reason"] == "archive_incomplete"
    assert not report["execution_authorized"] and not report["physical_result_verified"]


def test_desktop_adjustment_and_start_reply_are_kept_apart_from_controller_run(tmp_path, capsys):
    controller = tmp_path / "controller.log"
    desktop = tmp_path / "nav-window.log"
    controller.write_text('G1_NAV {"run": 42, "event": "request", "goal": [1.4, 2.0, 0.0]}\n',
                          encoding="utf-8")
    desktop.write_text(
        "2026-12-24 13:24:15,066 goal adjusted 0.10 m: (1.5, 2.0, 0.0) -> (1.4, 2.0, 0.0)\n"
        "2026-12-24 13:24:17,785 start result via navigation status: "
        "{'goal_stamp_ns': 1798089855066406865, 'reply_id': 42, 'success': True}\n"
        "2026-12-24 13:24:20,000 goal adjusted 0.05 m: (1.5, 2.0, 0.0) -> (1.45\n",
        encoding="utf-8")
    assert main(["log", "--log", str(controller), "--desktop-log", str(desktop)]) == 2
    result = json.loads(capsys.readouterr().out)
    screen = result["desktop"]
    assert screen["adjustments"] == [dict(line=1, backoff_m=.1, drawn_goal=dict(x=1.5, y=2., yaw=0.),
                                          adjusted_goal=dict(x=1.4, y=2., yaw=0.))]
    assert screen["malformed_lines"] == [3]
    assert screen["start_replies"] == [dict(line=2, goal_stamp_ns=1798089855066406865, reply_id=42, success=True)]
    assert screen["request_correlation"] == "desktop_records_have_no_host_call_or_controller_run"
    assert result["traces"][0]["run"] == 42 and not result["traces"][0]["completion_reported"]
    assert result["physical_result_verified"] is screen["execution_authorized"] is False


def test_desktop_unpaired_ends_are_diagnostics_only(tmp_path, capsys):
    desktop, controller = tmp_path / "desktop.log", tmp_path / "controller.log"
    controller.write_text("", encoding="utf-8")
    desktop.write_text("2026-12-28 18:22:05,665 end after walk: One-cell goal clearance blocked [goal_clearance_blocked]\n"
                       "2026-12-28 18:25:11,683 end after fine_yaw_settle: Final approach completed\n",
                       encoding="utf-8")
    assert main(["log", "--log", str(controller), "--desktop-log", str(desktop)]) == 0
    result = json.loads(capsys.readouterr().out)
    screen = result["desktop"]
    assert not result["traces"] and not screen["stop_verified"] and not screen["control_returned"]
    assert [row["completion_reported"] for row in screen["terminal_events"]] == [False, True]
    assert not screen["execution_authorized"] and not screen["retry_allowed"]


def test_station_view_cli_needs_an_explicit_controller_run_link(trial, tmp_path, capsys):
    context = tmp_path / "context.json"
    inventory = tmp_path / "inventory.json"
    data = trial.pop("inventory")
    inventory.write_text(json.dumps(data), encoding="utf-8")
    context.write_text(json.dumps(dict(trial, skill="retrieve_cup", target=CUP, envelope=limits(data),
                                       require_controller=False)), encoding="utf-8")
    assert main(["view", "--review", str(inventory), "--context", str(context)]) == 2
    nav = json.loads(capsys.readouterr().out)["navigation"]
    assert nav["blocked_at"] == "controller" and nav["reason"] == "controller_link_required"
    assert nav["arrival_verified"] is nav["stop_verified"] is nav["control_returned"] is False
