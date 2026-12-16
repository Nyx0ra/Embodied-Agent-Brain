"""Pixel evidence for reviewing cup proposals, never a mask of a known object.

Input frames come from v6_perception. Pixel runs [y, left, right) index
the original RGB grid. Z samples are co-located raster values only. There
is no assertion of registration, common exposure, axis, ID or cup contents.
"""
from io import BytesIO

import numpy as np
from PIL import Image

from .action_evidence import _id
from .tabletop_semantics import LABELS
from .v6_perception import _plane, _require, _sha


def _depth(frame, planes):
    pins = frame.get("plane_sha256")
    if pins is None and planes is None:
        return None, None, np.zeros((frame["height"], frame["width"]), dtype=bool)
    required = {"depth", "depth_source", "body_mask"}
    _require(isinstance(planes, dict) and required <= planes.keys() <= required | {"dynamic"}
             and all(type(v) is bytes for v in planes.values())
             and pins == {key: _sha(v) for key, v in planes.items()}, "wrong or incomplete planes")
    z = _plane(planes["depth"], frame, np.uint16)
    source = _plane(planes["depth_source"], frame, np.uint8)
    _require((source <= 4).all() and np.array_equal(source == 0, z == 0)
             and ((z == 0) | ((z >= 350) & (z <= 4500))).all(), "invalid source or depth")
    excluded = np.zeros_like(z, bool)
    for key in ("body_mask", "dynamic"):
        if key in planes:
            mask = _plane(planes[key], frame, np.uint8)
            _require(np.isin(mask, [0, 255]).all(), "invalid exclusion mask")
            excluded |= mask != 0
    return z, (source == 1) & (z >= 350) & (z <= 3000) & ~excluded, excluded


def _runs(mask, x, y):
    rows, edges = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    return np.column_stack((rows[::2] + y, edges[::2] + x, edges[1::2] + x)).tolist()


def _box(box, width, height):
    _require(isinstance(box, list) and len(box) == 4 and all(type(i) is int for i in box)
             and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height,
             "invalid proposal boundary")
    x, y, r, b = box
    return np.s_[y:b, x:r]


def _review(cup, colors, coverage, z, retained, excluded):
    h, w = coverage.shape
    box = cup["bbox_xyxy"]
    x, y, r, b = box
    roi = _box(box, w, h)
    overlap = coverage[roi] > 1
    available = ~(overlap | excluded[roi])
    if "reflected_box" in cup:
        # Require support in both detections when two views are available.
        u, v, s, t = cup["reflected_box"]
        yy, xx = np.ogrid[y:b, x:r]
        available &= (xx >= u) & (xx < s) & (yy >= v) & (yy < t)

    pad = max(2, min(r - x, b - y) // 4)
    outer = np.s_[max(0, y-pad):min(h, b+pad), max(0, x-pad):min(w, r+pad)]
    context = (coverage[outer] == 0) & ~excluded[outer]
    n_context = int(context.sum())
    area = int(available.sum())
    gaps = list(cup["gaps"])
    if overlap.any():
        gaps.append("shared_proposal_pixels")
    if n_context < 9:
        gaps.append("insufficient_surround")
    if not area:
        gaps.append("no_exclusive_pixels")
    result, hints = {}, []
    for color, pixels in colors.items():
        inside = available & pixels[roi]
        count = int(inside.sum())
        base = float(pixels[outer][context].mean()) if n_context else None
        fraction = count / area if area else None
        # Uncalibrated review heuristics only. Uniform backgrounds and tiny
        # highlights cannot by themselves support a colour suggestion.
        if n_context >= 9 and count >= 9 and fraction - base >= .10:
            hints.append(color)
        samples, quantiles, depth_runs = None, None, None
        if z is not None:
            valid = inside & retained[roi]
            samples = int(valid.sum())
            depth_runs = _runs(valid, x, y)
            if samples:
                quantiles = (np.percentile(z[roi][valid], [5, 50, 95]) / 1000).tolist()
        result[color] = dict(pixels=count, runs=_runs(inside, x, y), retained_px=samples,
                             retained_runs=depth_runs, z_m_p05_median_p95=quantiles,
                             fraction=fraction, surround_fraction=base)
    hint = "unknown" if not hints else hints[0] if len(hints) == 1 else "ambiguous"
    if hint in ("unknown", "ambiguous"):
        gaps.append("no_single_color_contrast")
    return dict(proposal_index=cup["proposal_index"], bbox_xyxy=list(box), status=cup["status"],
                reason=cup["reason"], overlap_px=int(overlap.sum()), eligible_px=area,
                retained_px=int((retained[roi] & available).sum()) if retained is not None else None,
                color_hint=hint, colors=result, gaps=gaps)


def review_regions(frame, rgb: bytes, *, planes=None):
    """Review only cup proposals in one already validated archived frame.

    When hashes are present use all corresponding PNG byte strings, including
    the optional dynamic mask. Do not silently fall back to unmasked RGB.
    """
    _require(_id(frame["frame_id"]) and type(rgb) is bytes and _sha(rgb) == frame["image_sha256"],
             "mismatched RGB frame")
    w, h = frame["width"], frame["height"]
    with Image.open(BytesIO(rgb)) as image:
        _require(image.size == (w, h) and image.mode == "RGB" and getattr(image, "n_frames", 1) == 1,
                 "invalid RGB grid")
        red, green, blue = np.asarray(image, dtype=np.int16).transpose(2, 0, 1)
    peak = np.maximum(np.maximum(red, green), blue)
    floor = np.minimum(np.minimum(red, green), blue)
    colors = dict(blue=(blue >= 80) & (blue - red >= 35) & (blue - green >= 20),
                  # Separate review channel. A cyan surface never establishes a blue cup.
                  cyan=(blue >= 80) & (blue - red >= 35) & (green - red >= 35) & (np.abs(blue - green) < 20),
                  white=(floor >= 180) & (peak - floor <= 25))
    z, retained, excluded = _depth(frame, planes)
    coverage = np.zeros((h, w), dtype=np.int32)
    keys, cups = set(), []
    for item in frame["candidates"]:
        label, index = item["label"], item["proposal_index"]
        _require(label in LABELS and type(index) is int and index >= 0 and (label, index) not in keys,
                 "invalid proposal label or index")
        keys.add((label, index))
        coverage[_box(item["bbox_xyxy"], w, h)] += 1
        if "reflected_box" in item:
            _box(item["reflected_box"], w, h)
        if label == "cup":
            cups.append(item)
    return dict(scope="archived_cup_pixel_review_v1", frame_id=frame["frame_id"],
                image_sha256=frame["image_sha256"], facts={}, execution_authorized=False,
                physical_result_verified=False, regions=[
                    _review(cup, colors, coverage, z, retained, excluded) for cup in cups])
