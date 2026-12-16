"""Directed synthetic calibration and clock bounds for recorded input."""

from copy import deepcopy
from math import pi

import pytest

from scene_memory.v6_alignment import normalize_interval, validate_alignment
from scene_memory.v6_navigation import arrival
from test_v6_navigation import capture_case


def _clock(offset_s, source_ref, valid_source_s, uncertainty_s=.01):
    return dict(target_clock_id="run-clock", source_ref=source_ref, valid_source_s=valid_source_s,
                offset_s=offset_s, uncertainty_s=uncertainty_s)


def _fixture():
    scope, capture, nav = capture_case()
    nav["goal"] = dict(x=8., y=21., yaw=.2 + pi / 2)
    capture.update(clock_id="navigation-host", interval_s=[12., 13.])
    correlation = capture["correlation"]
    correlation.update(frame_id="bridge-map", map_version="bridge-v1", ros_frame_id="scene", ros_map_version="ros-v2",
                       ros_clock_id="navigation-ros", reference_point="radar_imu")
    for key in ("request", "accepted", "response"):
        capture[key]["coordinate_frame"] = "bridge-map"
    capture["response"]["data"]["result"]["final_pose"]["header"]["frame_id"] = "scene"
    frame = dict(target_frame_id=nav["frame_id"], target_map_version=nav["map_version"],
                 unit="m", angle_unit="rad", reference_point="radar_imu", valid_interval_s=[1.9, 3.1],
                 translation_m=[10., 20.], yaw_rad=pi / 2, position_error_m=.005, yaw_error_rad=.005)
    registry = dict(clocks={"navigation-host": _clock(-10., "sync/host", [10., 15.]),
                            "navigation-ros": _clock(-98.5, "sync/ros", [99., 103.])},
                    frames={"bridge-map": dict(frame, source_ref="survey/bridge", source_map_version="bridge-v1"),
                            "scene": dict(frame, source_ref="survey/ros", source_map_version="ros-v2")})
    return scope, capture, nav, registry


def test_directed_alignment_converts_measured_pose_and_keeps_capture_unchanged():
    scope, capture, nav, registry = _fixture()
    before = deepcopy((capture, registry))
    row = arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)
    assert row["final_pose"] == pytest.approx(dict(x=7.98, y=21.01, yaw=.22 + pi / 2))
    assert row["interval_s"] == pytest.approx([1.99, 3.01])
    assert row["frame_id"] == nav["frame_id"] and row["map_version"] == nav["map_version"]
    assert (capture, registry) == before


def test_owner_profile_is_required_and_separate_from_capture():
    scope, capture, nav, registry = _fixture()
    capture["alignment"] = registry
    with pytest.raises(ValueError, match="clock or interval"):
        arrival(scope, capture, nav, clock_id="run-clock")
    registry["frames"].pop("scene")
    with pytest.raises(ValueError, match="source frame or map"):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)


def test_legacy_capture_cannot_name_a_distinct_ros_clock_without_registration():
    scope, capture, nav = capture_case()
    capture["correlation"]["ros_clock_id"] = "navigation-ros"
    with pytest.raises(ValueError, match="clock or interval"):
        arrival(scope, capture, nav, clock_id="run-clock")


def test_explicit_shared_clock_requires_pose_inside_navigation_interval():
    scope, capture, nav = capture_case()
    capture["correlation"].update(ros_clock_id="run-clock", reference_point="radar_imu")
    with pytest.raises(ValueError, match="pose time"):
        arrival(scope, capture, nav, clock_id="run-clock")


def test_rotational_registration_error_can_exceed_position_tolerance():
    scope, capture, nav, registry = _fixture()
    registry["frames"]["scene"]["yaw_error_rad"] = .015
    with pytest.raises(ValueError, match="aligned measured pose exceeds"):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)


@pytest.mark.parametrize(("path", "value", "error"), [
    (("clocks", "navigation-ros", "offset_s"), -99., "pose time"),
    (("clocks", "navigation-host", "uncertainty_s"), .7, "frame alignment validity"),
    (("clocks", "navigation-host", "valid_source_s"), [10., 12.9], "clock alignment validity"),
    (("clocks", "navigation-ros", "valid_source_s"), [100.5, 102.], "clock alignment validity"),
    (("clocks", "navigation-ros", "source_ref"), "host/capture-1", "clock alignment source"),
    (("frames", "scene", "source_ref"), "host/capture-1", "frame alignment source"),
    (("frames", "scene", "source_map_version"), "old-ros-map", "source frame or map"),
    (("frames", "scene", "target_map_version"), "wrong-target", "frame alignment registration"),
    (("frames", "scene", "reference_point"), "base", "frame alignment registration"),
    (("frames", "scene", "unit"), "cm", "frame alignment registration"),
    (("frames", "scene", "valid_interval_s"), [2., 3.1], "frame alignment validity"),
    (("frames", "scene", "position_error_m"), .04, "measured pose exceeds"),
    (("frames", "scene", "yaw_error_rad"), .04, "measured pose exceeds"),
    (("frames", "bridge-map", "yaw_rad"), -pi / 2, "request goal differs"),
])
def test_unregistered_inconsistent_or_uncertain_alignment_is_refused(path, value, error):
    scope, capture, nav, registry = _fixture()
    group, source, key = path
    registry[group][source][key] = value
    with pytest.raises(ValueError, match=error):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)


def test_unknown_source_clock_and_native_reference_point_fail_closed():
    scope, capture, nav, registry = _fixture()
    capture["correlation"].pop("ros_clock_id")
    with pytest.raises(ValueError, match="source clock"):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)
    capture["correlation"]["reference_point"] = "base"
    with pytest.raises(ValueError, match="reference point"):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)


def test_unresolved_host_event_order_cannot_accept_a_pose_in_its_possible_interval():
    scope, capture, nav, registry = _fixture()
    registry["clocks"]["navigation-host"]["uncertainty_s"] = .7
    for calibration in registry["frames"].values():
        calibration["valid_interval_s"] = [1., 4.]
    with pytest.raises(ValueError, match="clock interval is negative or unresolved"):
        arrival(scope, capture, nav, clock_id="run-clock", alignment=registry)


def test_clock_normalization_for_other_modules_has_conservative_bounds():
    registry = dict(clocks={"camera": _clock(2., "camera-sync", [0., 30.], .125)}, frames={})
    validate_alignment(registry, clock_id="run-clock")
    kwargs = dict(source_clock_id="camera", clock_id="run-clock", alignment=registry, source_ref="camera/frame-1")
    start, end = normalize_interval([6., 7.], **kwargs)
    assert start <= 7.875 and end >= 9.125
    with pytest.raises(ValueError, match="source clock has no owner alignment"):
        normalize_interval([6., 7.], **dict(kwargs, source_clock_id="unknown"))
    with pytest.raises(ValueError, match="validity"):
        normalize_interval([29., 31.], **kwargs)
    assert normalize_interval([6., 7.], **dict(kwargs, source_clock_id="run-clock")) == [6., 7.]
