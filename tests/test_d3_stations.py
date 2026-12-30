"""Geometric and host contracts with explicit example calibration, not field parameters."""
from math import atan2, pi
import os
from pathlib import Path

import numpy as np
import pytest

from scene_memory.d3_scene import load_d3_scene
from scene_memory.d3_stations import observation_stations, saved_camera_lens
from scene_memory.topagent_stations import inspect_map, preview_station
from scripts.review_619_stations import diagnose_identity
from test_d3_scene import archive, bundle


@pytest.fixture
def scene(tmp_path, bundle):
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    bundle["scene_graph"][0].update(bbox_center=[.1, 1.1, .8], bbox_extent=[.1, .1, .2])
    return load_d3_scene(archive(tmp_path, bundle))


@pytest.fixture
def camera():
    return dict(source_id="test-camera", calibration_ref="example", unit="m", optical_axes="right_down_forward",
                intrinsics=dict(fx=312, fy=312, cx=320, cy=240, image_width=640, image_height=480),
                optical_from_floor_flu=[[0, -1, 0, 0], [0, 0, -1, .9], [1, 0, 0, 0], [0, 0, 0, 1]])


@pytest.fixture
def registered(scene, camera):
    rule = dict(source_map_version=scene.map_id, target_frame_id="nav", target_map_version="nav1",
                unit="m", angle_unit="rad", reference_point="radar_imu", source_ref="owner",
                valid_interval_s=[0, 50], translation_m=[.5, 1], yaw_rad=pi/2,
                position_error_m=.01, yaw_error_rad=.01)
    registration = dict(frame_id="nav", map_version="nav1", clock_id="steady", interval_s=[3, 5],
                        alignment=dict(clocks={}, frames={scene.coordinate_frame: rule}))
    grid = dict(cells=np.zeros((200, 200), dtype=np.int8), origin=[-5, -5], resolution=.05,
                fmm_inflation_cells=5, frame_id="nav", map_version="nav1", unit="m",
                clock_id="steady", map_stamp_ns=4_000_000_000)

    def owner(cells, origin, resolution, pose, radius, limit):
        assert limit == 0 and radius == 5
        return (pose, 0.) if pose[1] > 1 else None

    return dict(registration=registration, camera=camera, grid=grid, backoff=owner)


def test_target_heading_and_parent_standoff_stay_in_scene_frame(scene):
    report = observation_stations(scene, 1)
    assert report["anchor_id"] == 0 and report["target_id"] == 1
    assert report["sampled"] == report["candidate_count"] == 144
    candidate = report["candidates"][0]
    assert candidate["scene_pose"] == pytest.approx(dict(x=.7, y=1., yaw=atan2(.1, -.6)))
    assert candidate["map_pose"] is candidate["projected_centre_px"] is None
    assert report["visible"] is report["reachable"] is None
    assert not report["sent"] and not report["execution_authorized"]
    for unknown in (True, 4, "1"):
        with pytest.raises(ValueError):
            observation_stations(scene, unknown)


def test_projection_and_rejection_are_not_visibility_proof(scene, camera):
    result = observation_stations(scene, 1, camera=camera)
    for point in result["candidates"]:
        assert point["projected_centre_px"][0] == pytest.approx(320)
        assert point["projected_centre_px"][1] > 240
    assert result["visible"] is None
    camera["optical_from_floor_flu"][1][3] = 4.
    result = observation_stations(scene, 1, camera=camera)
    assert not result["candidates"] and result["excluded"]["projected_centre_outside"] == 144
    camera["optical_from_floor_flu"][1][2] = 1
    with pytest.raises(ValueError):
        observation_stations(scene, 1, camera=camera)


def test_grid_uses_owner_filter_at_exact_projected_pose(scene, registered):
    report = observation_stations(scene, 1, **registered)
    assert 0 < report["excluded"]["grid_rejected"] < 144
    assert report["grid_screened"] and report["reachable"] is None
    first = report["candidates"][0]
    assert first["map_pose"]["x"] == pytest.approx(-.5)
    assert first["map_pose"]["y"] == pytest.approx(1.7)
    assert first["alignment_error_m_rad"][0] > .01
    registered["backoff"] = lambda *a, **k: ((0, 0, 0), .1)
    assert not observation_stations(scene, 1, **registered)["candidates"]


@pytest.mark.parametrize("problem", ("map", "grid", "scale", "stale", "grid_time", "registration", "camera"))
def test_missing_or_changed_sources_never_fall_back_to_identity(scene, registered, problem):
    reg = registered["registration"]
    if problem == "map":
        reg["alignment"]["frames"][scene.coordinate_frame]["source_map_version"] = "old"
    if problem == "grid":
        registered["grid"]["map_version"] = "old"
    if problem == "scale":
        registered["grid"]["resolution"] = .1
    if problem == "stale":
        reg["interval_s"] = [49, 51]
    if problem == "grid_time":
        registered["grid"]["map_stamp_ns"] = 5000
    if problem == "registration":
        registered.pop("registration")
    if problem == "camera":
        registered["camera"]["optical_axes"] = "x_forward"
    with pytest.raises(ValueError):
        observation_stations(scene, 1, **registered)


def test_native_host_discovery_does_not_claim_binding(scene):
    pytest.importorskip("agent_v1.scene_bridge.binding")
    if not os.environ.get("AGENT_V1_BRAIN_ROOT"):
        pytest.skip("pinned host provider required")
    result = inspect_map(scene, [dict(target_label="shelf"), dict(target_label="cup")])
    rack, cup = result["queries"]
    assert rack["candidate_ids"] == ["o2"] and rack["selected_object_id"] is None
    assert cup["status"] == "target_missing" and cup["followup"] == "search_again"
    assert result["execution_authorized"] is False


def test_619_static_grid_is_a_negative_control_only():
    root = Path("data/619-navigation")
    graph, reference = root / "scene.zip", root / "619_go2base.npz"
    if not graph.exists() or not reference.exists():
        pytest.skip("optional original 619 graph and workstation grid")
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    scene = load_d3_scene(graph)
    reports = [observation_stations(scene, i) for i in (71, 73, 48)]
    comparison = diagnose_identity(scene, reports, reference.read_bytes())
    assert comparison["centres"] == 90 and len(comparison["outside_ids"]) == 22
    assert {71, 48, 88}.issubset(comparison["outside_ids"])
    assert [r["within_grid"] for r in comparison["samples"]] == [0, 54, 0]
    assert comparison["registration_verified"] is comparison["execution_authorized"] is False
    assert all(c["map_pose"] is None for r in reports for c in r["candidates"])
    with pytest.raises(ValueError, match="unrecognised"):
        diagnose_identity(scene, reports, b"different baseline")


def test_real_dexhand_lens_gives_an_angle_but_no_mount_pose():
    root = Path("data/619-a/observe-A-sample")
    if not root.is_dir():
        pytest.skip("optional original 619 A capture")
    lens = saved_camera_lens(root)
    assert lens["frame_id"] == 296 and lens["extrinsics_verified"] is False
    assert lens["intrinsics"]["image_width"] == 640 and lens["intrinsics"]["image_height"] == 480
    assert np.degrees(lens["fov_xy_rad"]) == pytest.approx([55.74, 43.30], abs=.04)
    assert "optical_from_floor_flu" not in lens


def test_host_preview_converts_exactly_once_and_never_guesses_start(scene, registered):
    host = pytest.importorskip("agent_v1.navigation")
    bridge_status = dict(type="status", protocol=host.PROTOCOL, coordinate_frame="nav",
                         map_version=registered["registration"]["map_version"])
    start = host.Pose2D(0., 0., 0., "nav", "test-localization")
    kwargs = dict(registered, source_action_id="check", bridge_status=bridge_status)
    assert preview_station(scene, 1, 0, start=None, **kwargs)["packet"] is None
    preview = preview_station(scene, 1, 0, start=start, **kwargs)
    assert preview["packet"]["goal"]["g_x"] == pytest.approx(-.5)
    assert preview["packet"]["goal"]["g_y"] == pytest.approx(1.7)
    assert preview["packet"]["operator_confirmed"] is preview["execution_authorized"] is False
    with pytest.raises(ValueError, match="bridge_map_version_required"):
        preview_station(scene, 1, 0, start=start, **dict(
            kwargs, bridge_status={k: v for k, v in bridge_status.items() if k != "map_version"}))
    with pytest.raises(ValueError, match="bridge_map_mismatch"):
        preview_station(scene, 1, 0, start=start,
                        **dict(kwargs, bridge_status=dict(bridge_status, map_version="another-grid")))
    with pytest.raises(ValueError, match="excluded"):
        preview_station(scene, 1, 72, start=start, **kwargs)
    kwargs["registration"]["alignment"]["frames"][scene.coordinate_frame]["position_error_m"] = .2
    with pytest.raises(ValueError, match="limits"):
        preview_station(scene, 1, 0, start=start, **kwargs)
