"""Bind original 619 RGB-D bytes to a task 05 view for evidence intake."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image

from .desk_placement import _vector


def _ref(data):
    return "sha256:" + sha256(data).hexdigest()


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate camera_info key")
    return result


def _camera(data):
    try:
        info = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_object)
    except (UnicodeError, ValueError) as exc:
        raise ValueError("invalid camera_info JSON") from exc
    if not isinstance(info, dict):
        raise ValueError("expected camera_info object")
    width, height = info.get("width"), info.get("height")
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("invalid camera_info dimensions")
    k, p = info.get("K"), info.get("P")
    if not _vector(k, 9) or not _vector(p, 12):
        raise ValueError("invalid camera_info K or P")
    fx, cx, fy, cy = k[0], k[2], k[4], k[5]
    if (min(fx, fy) <= 0 or k != [fx, 0, cx, 0, fy, cy, 0, 0, 1]
            or p != [fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]):
        raise ValueError("camera_info K and P must describe the same pinhole grid")
    if "D" in info:
        d = info["D"]
        if not isinstance(d, list) or not _vector(d, len(d)) or any(d):
            raise ValueError("camera_info declares nonzero or invalid distortion")
    if "R" in info:
        r = info["R"]
        if not _vector(r, 9) or r != [1, 0, 0, 0, 1, 0, 0, 0, 1]:
            raise ValueError("camera_info declares nonidentity or invalid rectification")
    return width, height, [fx, fy, cx, cy]


def _png(data, size, *, depth):
    label = "depth" if depth else "RGB"
    # Pillow's mode by itself can hide conversion from a different PNG bit depth.
    bit_depth_and_color = b"\x10\x00" if depth else b"\x08\x02"
    if (data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
            or data[24:26] != bit_depth_and_color
            or not data.endswith(b"\x00\x00\x00\x00IEND\xae\x42\x60\x82")):
        raise ValueError(f"invalid {label} PNG format")
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != size or image.get_format_mimetype() != "image/png" or "transparency" in image.info:
                raise ValueError(f"invalid {label} PNG dimensions or color encoding")
            image.verify()
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            image.load()
            if depth:
                return np.array(image, dtype=np.uint16)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"invalid {label} PNG data") from exc


def _decode(rgb_bytes, depth_bytes, camera_bytes):
    if any(not isinstance(data, bytes) for data in (rgb_bytes, depth_bytes, camera_bytes)):
        raise ValueError("expected original RGB, depth and camera_info bytes")
    width, height, intrinsics = _camera(camera_bytes)
    _png(rgb_bytes, (width, height), depth=False)
    depth = _png(depth_bytes, (width, height), depth=True)
    summary = dict(frame_ref=_ref(rgb_bytes), depth_ref=_ref(depth_bytes), camera_ref=_ref(camera_bytes),
                   width=width, height=height, intrinsics=intrinsics)
    return summary, depth


def inspect_rgbd(rgb_bytes, depth_bytes, camera_bytes):
    """Describe the declared grid and valid uint16 depths. Zero is missing."""
    summary, depth = _decode(rgb_bytes, depth_bytes, camera_bytes)
    valid = depth[depth != 0]
    return dict(summary, valid_depth_pixels=int(valid.size),
                depth_min_mm=int(valid.min()) if valid.size else None,
                depth_max_mm=int(valid.max()) if valid.size else None)


def attach_rgbd(view, calibration, rgb_bytes, depth_bytes, camera_bytes):
    """Return a view with decoded depth bound to the caller's image digests.

    Same-run association, registration, exposure timing, source masks and
    independent evidence remain the caller's inputs to the 05 evidence gate.
    """
    if not isinstance(view, dict) or not isinstance(calibration, dict):
        raise ValueError("expected view and calibration objects")
    summary, depth = _decode(rgb_bytes, depth_bytes, camera_bytes)
    for key in ("frame_ref", "depth_ref"):
        if not isinstance(view.get(key), str) or view[key] != summary[key]:
            raise ValueError(f"original RGB-D bytes do not match {key}")
    shape, intrinsics = calibration.get("shape"), calibration.get("intrinsics")
    if (not isinstance(shape, list) or any(type(n) is not int for n in shape)
            or shape != [summary["height"], summary["width"]]
            or not _vector(intrinsics, 4) or intrinsics != summary["intrinsics"]):
        raise ValueError("camera_info dimensions or intrinsics disagree with calibration")
    if "depth_mm" in view:
        existing = view["depth_mm"]
        if (not isinstance(existing, np.ndarray) or existing.dtype != np.uint16
                or not np.array_equal(existing, depth)):
            raise ValueError("existing depth_mm disagrees with original depth PNG")
    return dict(view, depth_mm=depth)
