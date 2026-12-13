"""Suggest where to look again from closed elliptical edges, regardless of colour.

The score measures geometric fit only. Cups, plates and printed disks may all
produce proposals. A missing or interrupted contour gives no negative evidence.
"""
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage

from .station_frame import validate_rgb_image


def _fit(mask, offset, gx, gy, magnitude):
    """Fit the second moments of a filled region and check its actual boundary."""
    y, x = np.nonzero(mask)
    center = np.array([[x.mean()], [y.mean()]])
    points = np.stack((x, y)) - center
    # The variances of a uniformly filled ellipse are its squared radii / 4.
    values, basis = np.linalg.eigh((points @ points.T) * (4 / x.size))
    if values[0] < 100 or values[1] > 16 * values[0]:
        return None
    radii = np.sqrt(values)[:, None]
    y, x = np.nonzero(mask & ~ndimage.binary_erosion(mask))
    boundary = basis.T @ (np.stack((x, y)) - center) / radii
    error = np.abs(np.linalg.norm(boundary, axis=0) - 1)
    typical, tail = np.quantile(error, [.90, .99])
    if typical > .08 or tail > .13:
        return None

    # Look along normals on the original gradient field. Morphological closing
    # can propose a contour, but cannot supply support for a missing arc.
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    unit = np.stack((np.cos(angles), np.sin(angles)))
    contour = center + np.asarray(offset)[:, None] + basis @ (radii * unit)
    normals = basis @ (unit / radii)
    normals /= np.linalg.norm(normals, axis=0)
    samples = contour[:, None, :] + normals[:, None, :] * np.arange(-2, 5)[None, :, None]
    x, y = np.rint(samples).astype(int)
    h, w = magnitude.shape
    if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h:
        return None
    strength = magnitude[y, x]
    aligned = np.abs(gx[y, x] * normals[0] + gy[y, x] * normals[1])
    supported = ((strength >= 6) & (aligned >= .93 * strength)).any(axis=0)
    if supported.mean() < .94 or not (supported | np.roll(supported, 1) | np.roll(supported, 2)).all():
        return None
    return round(float(supported.mean() * (1 - typical)), 4)


def _overlap(a, b):
    ax, ay, ar, ab = a
    bx, by, br, bb = b
    intersection = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    return intersection / ((ar - ax) * (ab - ay) + (br - bx) * (bb - by) - intersection)


def rim_candidates(data: bytes) -> list[dict]:
    """Return at most eight rim hints in original image half-open pixel coordinates."""
    media = "image/png" if isinstance(data, bytes) and data.startswith(b"\x89PNG") else "image/jpeg"
    width, height = validate_rgb_image(data, media)
    with Image.open(BytesIO(data)) as image:
        image.thumbnail((800, 800))
        grey = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = grey.shape
    if min(h, w) < 30:
        return []
    gy, gx = np.gradient(ndimage.gaussian_filter(grey, 1.0))
    magnitude = np.hypot(gx, gy)
    proposals = []
    for level in (4, 8, 12):
        edges = ndimage.binary_closing(magnitude > level, iterations=2)
        labels, count = ndimage.label(~edges)
        for index, (ys, xs) in enumerate(ndimage.find_objects(labels, count), 1):
            x, y, r, b = xs.start, ys.start, xs.stop, ys.stop
            if x == 0 or y == 0 or r == w or b == h or min(r - x, b - y) < 20:
                continue
            mask = ndimage.binary_fill_holes(labels[ys, xs] == index)
            if not .42 < mask.mean() < .91:
                continue
            score = _fit(mask, (x, y), gx, gy, magnitude)
            if score is not None:
                box = [x * width // w, y * height // h,
                       (r * width + w - 1) // w, (b * height + h - 1) // h]
                proposals.append({"bbox_xyxy": box, "score": score})

    # One physical edge can occur at several thresholds or have a double lip.
    result = []
    for row in sorted(proposals, key=lambda p: (-p["score"], p["bbox_xyxy"])):
        if not any(_overlap(row["bbox_xyxy"], other["bbox_xyxy"]) > .55 for other in result):
            result.append(row)
            if len(result) == 8:
                break
    return result
