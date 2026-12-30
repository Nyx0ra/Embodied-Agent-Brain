"""Examples exercise a frozen wire contract, not live station actions."""
import json
import os

import pytest

from scene_memory.g1config_status import review_g1config_status
from scene_memory.topagent_stations import review_station_pixel
from scripts.field619 import read_status
from scripts.review_619_stations import main
from test_dexhand_camera import fake
from test_g1config_dexhand import frame_case, review_case
from test_operation_view import limits
from test_posnav_review import trial, linked
from fixture_619_status import snapshot


def current(snapshot, now=30.10, clock="c" * 16):
    return review_g1config_status(snapshot, now=now, clock_id=clock)


def test_fixed_click_cannot_stand_in_for_full_status(snapshot):
    snapshot["source"] = "g1config.dashboard.fixed_click"
    kwargs = dict(now=30.10, clock_id="c" * 16, fixed_click=True)
    assert not review_g1config_status(snapshot, **kwargs)["current"]
    for row in snapshot["rows"][4:7]:
        row[1:] = [None, "not_sampled"]
    assert not current(snapshot)["current"]
    result = review_g1config_status(snapshot, **kwargs)
    assert result["current"] and result["signals"]["imu"] == "unknown"
    assert result["signals"]["odometry"] == result["signals"]["cloud_publisher"] == "unknown"
    assert not review_g1config_status(snapshot, **dict(kwargs, now=31.0))["current"]


def test_six_online_is_not_ownership_or_two_listeners(snapshot):
    result = current(snapshot)
    assert result["current"] and result["camera_reported_online"]
    assert result["control_owner"] == "unknown" and not result["control_returned"]
    assert not result["execution_authorized"] and not result["physical_result_verified"]
    assert not result["stop_verified"] and result["dexhand_service"] == "offline"
    snapshot["rows"][-1][2] = "状态未知"
    assert current(snapshot)["dexhand_service"] == "unknown"


def test_saved_sample_can_never_be_current_on_another_workstation(snapshot, tmp_path):
    source = tmp_path / "source.json"
    out = tmp_path / "report.json"
    source.write_text(json.dumps(snapshot), encoding="utf-8")
    assert main(["status", "--snapshot", str(source), "--output", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "archived" and not result["current"]
    assert current(snapshot, clock="a" * 16)["status"] == "unknown"
    for now in (29, 30.07, 30.29, True, float("nan")):
        assert not current(snapshot, now)["current"]


@pytest.mark.parametrize("key, value", [
    ("field_pending", True), ("handoff_session", True), ("handoff_session", None),
    ("interlock", True), ("nav", "unknown"), ("body", "exclusive"), ("arm", "exclusive")
])
def test_locks_and_handoff_only_veto(snapshot, key, value):
    snapshot["channels"][key] = value
    result = current(snapshot)
    assert result["status"] == "hold" and result["blockers"]
    assert result["control_owner"] == "unknown"


@pytest.mark.parametrize("bad", [
    ["G1 本体", True, "501 ms"], ["G1 本体", 1, "0 ms"], ["D435i", True, "RGB-D"],
    ["G1 本体", True, "-8 ms"], [], ["新标签", True, "0 ms"],
])
def test_bad_row_cannot_turn_green(snapshot, bad):
    snapshot["rows"][0] = bad
    assert current(snapshot)["status"] == "unknown"


def test_passive_lock_observation_never_creates_missing_lock(tmp_path, monkeypatch):
    path = tmp_path / "lock"
    assert read_status._lock_mode(path, "") == "unknown" and not path.exists()
    path.touch()
    monkeypatch.setattr(os, "major", lambda dev: 0, raising=False)
    monkeypatch.setattr(os, "minor", lambda dev: 10, raising=False)
    line = f"1: FLOCK ADVISORY WRITE 78 00:0a:{path.stat().st_ino} 0 EOF"
    assert read_status._lock_mode(path, line) == "exclusive"
    assert read_status._lock_mode(path, line.replace("WRITE", "READ")) == "shared"
    assert read_status._lock_mode(path, line.replace("00:0a", "00:0b")) == "not_observed"
    assert read_status._lock_mode(path, None) == "unknown"


def test_no_launch_after_upstream_drift(tmp_path, monkeypatch):
    root = tmp_path / "robot" / "g1config"
    root.mkdir(parents=True)
    (root / "dashboard.py").write_text("unexpected", encoding="utf-8")
    monkeypatch.setattr(read_status.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(read_status, "workstation_clock_id", lambda: "a" * 16)
    monkeypatch.setattr(read_status.subprocess, "run", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(ValueError, match="reader_changed"):
        read_status.read_snapshot()


@pytest.fixture
def station_case(linked, frame_case, snapshot):
    # Controlled, independently timed example. The current DexHand archive alone
    # has no clock mapping for exposure. Do not assign this to an archived run.
    case = review_case(frame_case)
    data = case["observation"]["data"]
    scope = dict(run_id=data["run_id"], task_id=data["task_id"])
    trial = linked
    trial["handoff"].pop("observation_link")  # This observation is directly after the navigation call.
    for row in (trial["capture"], trial["capture"]["controller_link"], trial["handoff"],
                *trial["handoff"]["control_events"].values(), *trial["handoff"]["stop_events"].values()):
        row.update(scope)
    timing = dict(timestamp_source="exposure", exposure_ns=18, clock_id="steady", after_call_id="nav-2",
                  map_version="map")
    case["capture"].update(timing)
    case["observation"]["target_call_id"] = "nav-2"
    data.update(timing, image_size=[640, 480], receipt_sha256="b" * 64, model="test")
    data["objects"] = {key: dict(item, id=key) for key, item in data["objects"].items()}
    snapshot["rows"][-2:] = [["手臂桥", True, "监听中"], ["DexHand", True, "Skill 接口"]]
    snapshot["channels"].update(body="shared", arm="exclusive")
    case["host_state"].pop("service_status")
    envelope = dict(limits(data, "cup-A"), center_xyxy_px=[200, 125, 320, 235])
    return dict(case, navigation_capture=trial["capture"], handoff=trial["handoff"],
                stations=trial["stations"], skill="retrieve_cup", envelope=envelope,
                clock_id="c" * 16, snapshot=snapshot)


def test_one_complete_station_to_pixel_preview_and_stop_veto(station_case):
    result = review_station_pixel(**station_case)
    assert result["status"] == "preview", result["reason"]
    assert result["pixel"]["preview"]["frame"] == 80001
    assert not result["sent"] and not result["execution_authorized"]
    assert result["station"]["navigation"]["controller_verified"]
    assert review_station_pixel(**station_case, require_controller=False)["status"] == "paused"
    del station_case["handoff"]["stop_events"]["BalanceStand"]
    assert review_station_pixel(**station_case)["status"] == "paused"


@pytest.mark.parametrize("missing", ["handoff", "frame", "interlock", "camera", "exposure", "bridge"])
def test_no_implicit_handoff_or_motion(station_case, missing):
    snapshot = station_case["snapshot"]
    if missing == "handoff":
        del station_case["host_state"]["handoff"]
    elif missing == "frame":
        station_case["request"]["frame"] = 92
    elif missing == "interlock":
        snapshot["channels"]["interlock"] = True
    elif missing == "camera":
        snapshot["rows"][3][1] = False
    elif missing == "exposure":
        del station_case["capture"]["exposure_ns"]
    else:
        snapshot["rows"][-2] = ["手臂桥", None, "未监听"]
    result = review_station_pixel(**station_case)
    assert result["status"] == "paused" and not result["allows_motion"] and not result["retry_allowed"]
