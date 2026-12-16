"""Original bytes and declared grid checks for the task 05 view adapter."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from scene_memory.v6_rgbd import attach_rgbd, inspect_rgbd


def _png(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    return output.getvalue()


def _ref(data):
    return "sha256:" + sha256(data).hexdigest()


@pytest.fixture
def capture():
    rgb = _png(np.zeros((2, 3, 3), np.uint8))
    depth = np.array([[0, 350, 1026], [256, 3000, 65535]], np.uint16)
    camera = dict(width=3, height=2, frame_id="camera_color_optical_frame",
                  K=[11., 0, 1., 0, 12., .5, 0, 0, 1], D=[0] * 5,
                  R=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                  P=[11., 0, 1., 0, 0, 12., .5, 0, 0, 0, 1, 0], distortion_model="plumb_bob")
    return rgb, depth, camera


def test_inspect_and_attach_preserve_raw_samples_and_evidence(capture):
    rgb, samples, camera = capture
    raw_depth, raw_camera = _png(samples), json.dumps(camera).encode()
    metrics = inspect_rgbd(rgb, raw_depth, raw_camera)
    assert metrics == dict(frame_ref=_ref(rgb), depth_ref=_ref(raw_depth), camera_ref=_ref(raw_camera),
                           width=3, height=2, intrinsics=[11., 12., 1., .5],
                           valid_depth_pixels=5, depth_min_mm=256, depth_max_mm=65535)
    json.dumps(metrics, allow_nan=False)

    view = dict(frame_ref=_ref(rgb), depth_ref=_ref(raw_depth), registered=False,
                excluded=np.zeros(samples.shape, bool))
    calibration = dict(shape=[2, 3], intrinsics=[11., 12., 1., .5], verified=False)
    attached = attach_rgbd(view, calibration, rgb, raw_depth, raw_camera)
    assert attached is not view
    assert set(attached) - set(view) == {"depth_mm"}
    assert "depth_mm" not in view
    assert attached["registered"] is False and calibration["verified"] is False
    assert attached["excluded"] is view["excluded"]
    assert attached["depth_mm"].dtype == np.uint16
    np.testing.assert_array_equal(attached["depth_mm"], samples)


def test_inspect_preserves_unknown_for_all_zero_depth(capture):
    rgb, samples, camera = capture
    summary = inspect_rgbd(rgb, _png(np.zeros_like(samples)), json.dumps(camera).encode())
    assert summary["valid_depth_pixels"] == 0
    assert summary["depth_min_mm"] is summary["depth_max_mm"] is None


@pytest.mark.parametrize("key", ["frame_ref", "depth_ref", "intrinsics", "shape", "depth_mm"])
def test_attach_rejects_unbound_or_conflicting_inputs(capture, key):
    rgb, samples, camera = capture
    raw_depth, raw_camera = _png(samples), json.dumps(camera).encode()
    view = dict(frame_ref=_ref(rgb), depth_ref=_ref(raw_depth))
    calibration = dict(shape=[2, 3], intrinsics=[11., 12., 1., .5])
    if key in view:
        view[key] = _ref(b"other bytes")
    elif key in calibration:
        calibration[key][0] += 1
    else:
        view[key] = np.zeros_like(samples)
    with pytest.raises(ValueError, match=key if key in view else "calibration"):
        attach_rgbd(view, calibration, rgb, raw_depth, raw_camera)


@pytest.mark.parametrize("problem", ["nonfinite", "projection", "dimensions", "distortion", "duplicate"])
def test_inspect_rejects_invalid_camera_info(capture, problem):
    rgb, samples, camera = capture
    if problem == "nonfinite":
        camera["K"][0] = float("nan")
    elif problem == "projection":
        camera["P"][3] = 1
    elif problem == "dimensions":
        camera["width"] = True
    elif problem == "distortion":
        camera["D"][2] = .1
    raw_camera = json.dumps(camera).encode()
    if problem == "duplicate":
        raw_camera = b'{"width": 3, ' + raw_camera[1:]
    with pytest.raises(ValueError, match="camera_info"):
        inspect_rgbd(rgb, _png(samples), raw_camera)


@pytest.mark.parametrize("problem", ["gray_rgb", "8bit_depth", "wrong_size", "truncated", "bad_crc"])
def test_inspect_rejects_wrong_png_format_or_dimensions(capture, problem):
    rgb, samples, camera = capture
    raw_depth = _png(samples)
    if problem == "gray_rgb":
        rgb = raw_depth
    elif problem == "8bit_depth":
        raw_depth = _png(samples.astype(np.uint8))
    elif problem == "wrong_size":
        raw_depth = _png(samples[:, :2])
    elif problem == "truncated":
        raw_depth = raw_depth[:-1]
    else:
        raw_depth = raw_depth[:-13] + bytes([raw_depth[-13] ^ 1]) + raw_depth[-12:]
    with pytest.raises(ValueError, match="PNG"):
        inspect_rgbd(rgb, raw_depth, json.dumps(camera).encode())
