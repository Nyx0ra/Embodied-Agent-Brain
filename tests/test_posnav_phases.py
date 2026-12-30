"""Candidate Agent projection plus one archived phase-one Action result."""
from copy import deepcopy
import json
from math import cos, sin
from pathlib import Path
from zipfile import ZipFile

import pytest

from scene_memory.handoff_review import pose_errors
from scene_memory.posnav_phases import read_action_result, review_navigation_phases
from scene_memory.posnav_review import FIELD20, FIELD20_FRAME, review_posnav
from scene_memory.topagent_stations import review_station_view
from test_operation_view import CUP, limits
from test_posnav_review import linked, trial


def test_archived_619_action_arrived_outside_requested_tolerance():
    original = Path("data/navigation/arrival.zip")
    if not original.is_file():
        pytest.skip("optional 12/11 original 619 navigation")
    with ZipFile(original) as archive:
        name, = [n for n in archive.namelist() if n.endswith("03_navigation/g1_request.jsonl")]
        rows = [json.loads(line) for line in archive.read(name).splitlines() if line.strip()]
    request, = [r for r in rows if r["type"] == "agent_call"]
    result, = [r["raw"] for r in rows if r["type"] == "navigation_event" and r["raw"]["type"] == "result"]
    decoded = read_action_result(result)
    assert decoded["action_arrived"] and decoded["transport_request_id"] == request["request_id"]
    assert decoded["pose_frame_id"] == "scene" != request["coordinate_frame"]
    assert decoded["internal_error_m"] > request["goal16"]["pos_tol"]
    assert "pose_after_settle" not in decoded and "stop_verified" not in decoded


def _stamped(pose, stamp):
    q = dict(x=0., y=0., z=sin(pose["yaw"] / 2), w=cos(pose["yaw"] / 2))
    sec, ns = divmod(stamp, 10**9)
    return dict(header=dict(frame_id="navmap", stamp=dict(sec=sec, nanosec=ns)),
                pose=dict(position=dict(x=pose["x"], y=pose["y"], z=0.), orientation=q))


def add_action_updates(cap, handoff, request_id, motion_ref):
    """All IDs and times here are controlled inputs, not G1 configuration."""
    t = cap["arrived_ns"]
    for key in ("stdout", "returncode", "args"):
        del cap[key]
    cap.update(request_id=request_id, transform_version="registered-4", ros_clock_id=cap["clock_id"],
               started_ns=t-9, deadline_ns=t+10, reviewed_ns=t+9, max_age_ns=6)
    for record in (cap["controller_link"], handoff):
        record.update(request_id=cap["request_id"], transform_version=cap["transform_version"])
    meta = {k: cap[k] for k in ("run_id", "task_id", "navigation_call_id", "clock_id",
                                 "frame_id", "map_version", "transform_version")}
    pose = handoff["final_pose"]
    error, _ = pose_errors(cap["goal"], pose)
    result = dict(success=True, reason="arrived", internal_error=error, final_pose=_stamped(pose, t-1))
    first = dict(request_id=cap["request_id"], type="result", data=dict(ros_goal_status=4, result=result))
    motion = dict(state="estimated_stationary", source="FAST-LIO", start_ns=t+1, end_ns=t+4)
    second = dict(request_id=cap["request_id"], motion_observation=motion,
                  physical_stop_confirmed=None, control_handoff_confirmed=None,
                  pose_after_settle=_stamped(dict(pose, x=pose["x"]+.01), t+4))
    cap["action_updates"] = [
        dict(meta, source_ref=cap["source_ref"], at_ns=t, reply=first),
        dict(meta, source_ref=motion_ref, arrival_ref=cap["source_ref"], at_ns=t+5, reply=second)]


@pytest.fixture
def pair(linked):
    add_action_updates(linked["capture"], linked["handoff"], "transport-3", "odometry")
    return linked


def test_two_estimates_retain_distinct_poses_and_only_external_records_can_complete_handoff(pair):
    before = deepcopy(pair)
    cap = pair["capture"]
    phases = review_navigation_phases(cap, stations=pair["stations"])
    assert phases["request_id"] == "nav-2" and phases["transport_request_id"] == "transport-3"
    assert phases["action_arrived"] and phases["settled_estimate_in_tolerance"]
    assert phases["final_pose"]["x"] == 1.02 and phases["pose_after_settle"]["x"] == 1.03
    assert phases["yaw_error_rad"] == pytest.approx(.02)
    assert phases["physical_stop_confirmed"] is phases["control_handoff_confirmed"] is None
    assert phases["status"] == "paused" and phases["reason"] == "independent_stop_required"
    assert review_navigation_phases(cap, stations=pair["stations"]) == phases
    assert review_posnav(cap, stations=pair["stations"])["reason"] == "same_call_handoff_required"
    view = review_station_view(**pair, skill="retrieve_cup", target=CUP, envelope=limits(pair["inventory"]))
    nav = view["navigation"]
    assert nav["status"] == "confirmed" and view["status"] == "host_review"
    assert nav["controller_verified"] and nav["stop_verified"] and nav["control_returned"] and nav["fresh_frame"]
    assert nav["physical_stop_confirmed"] and nav["control_handoff_confirmed"]
    assert nav["stop_ref"] == "independent-stop" and nav["release_ref"] != nav["acceptance_ref"]
    assert nav["sent"] is nav["execution_authorized"] is nav["retry_allowed"] is False
    assert pair == before


@pytest.mark.parametrize("state", ["observing", "observed_moving", "data_insufficient", "estimated_stationary"])
def test_observation_without_settled_pose_is_retained_but_never_upgrades(pair, state):
    second = pair["capture"]["action_updates"][1]["reply"]
    second["motion_observation"] = dict(state=state)
    second.pop("pose_after_settle")
    result = review_posnav(**pair)
    assert result["status"] == "paused" and result["action_arrived"] and not result["stop_verified"]
    assert result["motion_state"] == state and "pose_after_settle" not in result
    if state == "estimated_stationary":
        assert result["reason"] == "settled_pose_unconfirmed"


def test_first_result_pause_and_replay_do_not_create_a_new_request(pair):
    cap = pair["capture"]
    terminal, observation = cap["action_updates"]
    cap["action_updates"] = [terminal]
    report = review_posnav(**pair)
    assert report["reason"] == "awaiting_motion_observation" and report["action_arrived"]
    cap["reviewed_ns"] = cap["deadline_ns"]
    assert review_posnav(**pair)["reason"] == "motion_observation_timeout"
    for updates in ([terminal, terminal], [observation, terminal], [terminal, observation, observation]):
        cap["action_updates"] = updates
        report = review_posnav(**pair)
        assert report["status"] == "paused" and not report["retry_allowed"]


@pytest.mark.parametrize("target,change", [
    ("capture", dict(request_id="other")), ("capture", dict(ros_clock_id="unbound")),
    ("capture", dict(timed_out=True)), ("capture", dict(reviewed_ns=21)),
    ("capture", dict(max_age_ns=4)), ("capture", dict(reply={})),
    ("first", dict(request_id="old")), ("status", dict(ros_goal_status=3)),
    ("result", dict(success=1)), ("result", dict(reason="timeout")),
    ("result", dict(internal_error=.4)), ("result", dict(internal_error=float("nan"))),
    ("row", dict(navigation_call_id="other")), ("row", dict(clock_id="stale")),
    ("row", dict(map_version="old-grid")),
    ("row", dict(transform_version="old")), ("row", dict(arrival_ref="other")),
    ("row", dict(timed_out=True)),
    ("row", dict(at_ns=10)), ("row", dict(source_ref="ref/StopMove")),
    ("second", dict(request_id="older")), ("second", dict(physical_stop_confirmed=True)),
    ("motion", dict(start_ns=10)), ("motion", dict(source="planned")),
    ("motion", dict(state="observed_moving")), ("motion", dict(end_ns=17)),
    ("header", dict(frame_id="scene")), ("header", dict(stamp=dict(sec=0, nanosec=9))),
    ("position", dict(x=1.06)), ("position", dict(x=1.045)), ("position", dict(y=True)),
    ("orientation", dict(z=0., w=1.)),
])
def test_bad_or_foreign_evidence_blocks_even_with_separate_stop_and_release(pair, target, change):
    cap = pair["capture"]
    first, row = cap["action_updates"][0]["reply"], cap["action_updates"][1]
    second = row["reply"]
    pose = second["pose_after_settle"]
    sources = dict(capture=cap, first=first, status=first["data"], result=first["data"]["result"],
                   row=row, second=second, motion=second["motion_observation"],
                   header=pose["header"], **pose["pose"])
    sources[target].update(change)
    report = review_posnav(**pair)
    assert report["status"] == "paused" and not report["execution_authorized"] and not report["retry_allowed"]


@pytest.mark.parametrize("field", ["request_id", "transform_version"])
def test_both_independent_links_must_name_the_exact_request_and_transform(pair, field):
    for row, stage in ((pair["capture"]["controller_link"], "controller"), (pair["handoff"], "arrival")):
        original = row.pop(field)
        assert review_posnav(**pair)["blocked_at"] == stage
        row[field] = "unrelated"
        assert review_posnav(**pair)["blocked_at"] == stage
        row[field] = original


def test_phase_gate_enforces_controller_stop_release_and_exposure(pair):
    cap = pair["capture"]
    link = cap.pop("controller_link")
    assert review_posnav(**dict(pair, require_controller=False))["reason"] == "controller_link_required"
    cap["controller_link"] = link
    stop = pair["handoff"]["stop_events"].pop("BalanceStand")
    report = review_posnav(**pair)
    assert report["blocked_at"] == "stop" and report["physical_stop_confirmed"] is None
    pair["handoff"]["stop_events"]["BalanceStand"] = stop
    cap["action_updates"][1]["at_ns"] = 17
    report = review_posnav(**pair)
    assert report["reason"] == "motion_observation_before_release_required"
    assert report["physical_stop_confirmed"] and report["control_handoff_confirmed"] is None
    cap["action_updates"][1]["at_ns"] = 15
    cap["reviewed_ns"] = 17
    assert review_posnav(**pair)["reason"] == "exposure_after_action_review"


def test_conflicting_nested_links_do_not_override_the_original_request(pair):
    cap, handoff = pair["capture"], pair["handoff"]
    for item in (cap["controller_link"]["log"], handoff["stop_events"]["StopMove"],
                 handoff["control_events"]["receiver_accepted"], handoff["observation_link"]):
        item["request_id"] = "other"
        assert review_posnav(**pair)["status"] == "paused"
        del item["request_id"]
    log = cap["controller_link"]["log"]["lines"]
    log[0] = log[0].replace('"request"', '"request", "transform_version":"wrong"')
    assert review_posnav(**pair)["reason"] == "controller_trace_required"


def test_phases_command_reports_an_estimate_without_an_arm_permission(tmp_path, pair, capsys):
    from scripts.review_619_stations import main

    capture, stations = tmp_path / "capture.json", tmp_path / "stations.json"
    stations.write_text(json.dumps(pair["stations"]), encoding="utf-8")
    args = ["phases", "--capture", str(capture), "--stations", str(stations)]
    for count, code in ((2, 0), (1, 2)):
        cap = pair["capture"]
        capture.write_text(json.dumps(dict(cap, action_updates=cap["action_updates"][:count])), encoding="utf-8")
        assert main(args) == code
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "paused" and report["action_arrived"] and not report["execution_authorized"]
        assert report["settled_estimate_in_tolerance"] is (count == 2)


@pytest.fixture
def field20(linked):
    """G1config command shape. All correlations and observations are controlled."""
    cap, handoff = linked["capture"], linked["handoff"]
    cli = {k: cap[k] for k in ("args", "stdout", "returncode")}
    add_action_updates(cap, handoff, "dispatch", "odometry")
    _, motion = cap.pop("action_updates")
    cap.update(cli, motion_update=motion)
    link = cap["controller_link"]
    lines = link["log"]["lines"]
    for i, t in ((2, 8), (3, 9)):
        lines[i] = lines[i].split('"pose_stamp_ns"')[0] + '"pose_stamp_ns": ' + str(t) + '}'
    for row in (cap, handoff, linked["stations"]["desk"], link["log"], motion,
                motion["reply"]["pose_after_settle"]["header"]):
        row["frame_id"] = FIELD20_FRAME
    meta = {k: cap[k] for k in ("request_id", "navigation_call_id", "clock_id")}
    cap["arm_handoff"] = dict(meta, action="release_for_navigation", at_ns=2, source_ref="before-nav",
                              reply=dict(status="completed", finished=True, arm_phase="idle"))
    status = dict(navigation_build=FIELD20, active=False, controller_reason="Final approach completed",
                  goal_inflation_cells=1, final_goal=list(cap["goal"].values()),
                  internal_error_m=.02, final_yaw_error_rad=.02)
    cap["navigation_status"] = dict(meta, controller_session=link["controller_session"], run=link["run"],
                                    source_ref="board-status", arrival_ref=cap["source_ref"], at_ns=10, reply=status)
    return linked


def test_field20_cli_separate_arrival_estimate_stop_and_new_exposure(field20, tmp_path, capsys):
    from scripts.review_619_stations import main
    before = deepcopy(field20)
    cap = field20["capture"]
    report = review_station_view(**field20, skill="retrieve_cup", target=CUP, envelope=limits(field20["inventory"]))
    assert report["status"] == "host_review", report
    result = report["navigation"]
    assert result["navigation_build"] == FIELD20 and result["transport_stop_verified"] is False
    assert result["physical_stop_confirmed"] and result["control_handoff_confirmed"] and result["fresh_frame"]
    assert result["pre_navigation_release_ref"] != result["release_ref"]
    assert result["final_pose_stamp_ns"] == 9 and result["settled_pose_stamp_ns"] == 14
    assert "ros_goal_status" not in result and not result["execution_authorized"]
    assert field20 == before
    stations, capture = tmp_path / "stations.json", tmp_path / "capture.json"
    stations.write_text(json.dumps(field20["stations"]), encoding="utf-8")
    capture.write_text(json.dumps(cap), encoding="utf-8")
    assert main(["phases", "--capture", str(capture), "--stations", str(stations)]) == 0
    phases = json.loads(capsys.readouterr().out)
    assert phases["settled_estimate_in_tolerance"] and not phases["stop_verified"]
    assert phases["physical_stop_confirmed"] is None and not phases["sent"]
    cap.pop("motion_update")
    result = review_posnav(**field20)
    assert result["action_arrived"] and result["reason"] == "awaiting_motion_observation"
    assert not result["stop_verified"] and not result["retry_allowed"]


@pytest.mark.parametrize("target,change", [
    ("capture", dict(args=["goal"])), ("capture", dict(action_updates=[])),
    ("capture", dict(navigation_status=None)), ("capture", dict(frame_id="scene")),
    ("capture", dict(started_ns=9)), ("capture", dict(timed_out=True)),
    ("status", dict(request_id="other")), ("status", dict(run=52)), ("status", dict(at_ns=17)),
    ("status", dict(source_ref="odometry")), ("status", dict(controller_session="old")),
    ("raw", dict(navigation_build="old")), ("raw", dict(goal_inflation_cells=True)),
    ("raw", dict(final_goal=[1., 2., 0.])), ("raw", dict(active=True)),
    ("raw", dict(internal_error_m=None)), ("raw", dict(final_yaw_error_rad=.11)),
    ("raw", dict(physical_stop_confirmed=True)),
    ("arm", dict(arm_phase="hold")), ("arm", dict(finished=False)),
    ("motion", dict(request_id="other")), ("events", dict(control_released=None)),
    ("events", dict(receiver_accepted=None)), ("stop", dict(StopMove=None)),
    ("inventory", dict(exposure_ns=17)), ("inventory", dict(exposure_ns=20)),
])
def test_field20_never_loans_a_handoff_to_another_motion_or_old_frame(field20, target, change):
    cap, nav = field20["capture"], field20["handoff"]
    status = cap["navigation_status"]
    dict(capture=cap, status=status, raw=status["reply"], arm=cap["arm_handoff"]["reply"],
         motion=cap["motion_update"]["reply"], events=nav["control_events"], stop=nav["stop_events"],
         inventory=field20["inventory"])[target].update(change)
    result = review_posnav(**field20)
    assert result["status"] == "paused" and not result["fresh_frame"] and not result["execution_authorized"]


@pytest.mark.parametrize("state,echo", [("completed", True), ("unknown", True), ("unknown", False)])
def test_move_cannot_reuse_arrival_or_turn_a_zero_velocity_request_into_a_stop(linked, state, echo):
    pulse = dict(status=state, stop_verified=False)
    if echo:
        pulse.update(direction="left")
    else:
        linked["capture"]["command"] = "move"
    if state == "completed":
        pulse.update(velocity=[0, .16, 0], duration_s=1.2)
    linked["capture"].update(stdout=json.dumps(pulse), args=["left"], returncode=int(state != "completed"))
    result = review_posnav(**linked)
    assert result["reason"] == "movement_requires_new_arrival" and result["previous_station_invalidated"]
    assert not result["retry_allowed"] and not result["stop_verified"] and not result["control_returned"]


def test_missing_field20_sources_cannot_revert_to_a_legacy_handoff(field20):
    cap = field20["capture"]
    for key in ("arm_handoff", "navigation_status", "motion_update"):
        cap.pop(key)
    assert review_posnav(**field20)["reason"] == "field20_navigation_status_required"


def test_field20_end_sample_cannot_borrow_the_previous_pose_timestamp(field20):
    lines = field20["capture"]["controller_link"]["log"]["lines"]
    lines[-1] = lines[-1].replace(', "pose_stamp_ns": 9', '')
    assert review_posnav(**field20)["reason"] == "stale_or_unbound_field20_pose"
