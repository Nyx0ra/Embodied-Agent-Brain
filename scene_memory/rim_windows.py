"""Reference-only arc windows for a known pink bowl behind a pale upright.

Input boxes use full display coordinates. Output windows are local to the
shelf region, so one selection can be reused unchanged after registration.
"""
from math import ceil, floor

import numpy as np
from scipy import ndimage

from .split_rim import compare_rims
from .visual_change import _box


def _post(rgb, left, right, top, bottom):
    # The edges facing the post must terminate along two nearly parallel lines.
    # A bright patch between two separate curved objects is insufficient.
    rows = np.flatnonzero((left.sum(axis=1) >= 8) & (right.sum(axis=1) >= 8))
    if len(rows) < max(40, .5*(bottom-top)):
        return None
    start = left.shape[1] - left[rows, ::-1].argmax(axis=1)
    stop = right[rows].argmax(axis=1)
    widths = stop-start
    if np.any(widths <= 0) or not 5 <= np.median(widths) <= .35*(bottom-top):
        return None
    r, g, b = rgb.transpose(2, 0, 1)
    pale = (g >= 140) & (abs(r-g) < 45) & (abs(g-b) < 50)
    if np.mean([pale[y, a:c].mean() >= .7 for y, a, c in zip(rows, start, stop)]) < .8:
        return None
    slopes, offsets = np.polyfit(rows, np.stack([start, stop], axis=1), 1)
    residuals = abs(np.outer(rows, slopes) + offsets - np.column_stack([start, stop]))
    if (max(abs(slopes)) > .25 or abs(slopes[0]-slopes[1]) > .08
            or np.quantile(residuals, .9, axis=0).max() > 2.5):
        return None
    edges = np.outer([top, bottom-1], slopes) + offsets
    if (edges[:, 1]-edges[:, 0]).min() < 4:
        return None
    # Reserve the entire swept strip, with extra room for the gradient kernel.
    return floor(edges[:, 0].min())-5, ceil(edges[:, 1].max())+5


def select_rim_windows(reference_rgb, region, reference_box):
    """Choose both windows once. Never infer a missing side or use later frames."""
    def unknown(reason):
        return dict(windows_xyxy=None, reason=reason)

    if (reference_rgb.ndim != 3 or reference_rgb.shape[2] != 3 or not reference_rgb.size
            or reference_rgb.dtype.kind not in "ui" or reference_rgb.min() < 0 or reference_rgb.max() > 255):
        raise ValueError("expected an integer RGB reference in 0..255")
    h, w = reference_rgb.shape[:2]
    x, y, r, b = _box(region, w, h)
    if reference_box is None:
        return unknown("missing_reference_candidate")
    l, t, u, v = _box(reference_box, w, h)
    if min(u, r)-max(l, x) < 12 or min(v, b)-max(t, y) < 12:
        return unknown("candidate_outside_shelf")
    crop = reference_rgb[y:b, x:r].astype(np.int16)
    red, green, blue = crop.transpose(2, 0, 1)
    mask = (red >= 130) & (red-green >= 60) & (blue >= green-18)
    labels, _ = ndimage.label(ndimage.binary_opening(mask, iterations=2))
    parts = sorted((xs.start, ys.start, xs.stop, ys.stop, i)
                   for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1)
                   if xs.stop-xs.start >= 16 and ys.stop-ys.start >= 40)
    if len(parts) != 2:
        return unknown("missing_or_ambiguous_parts")
    left, right = parts
    top, bottom = min(left[1], right[1]), max(left[3], right[3])
    if (left[0] == 0 or right[2] == r-x or top == 0 or bottom == b-y
            or right[0] <= left[0] or left[2] >= right[2]):
        return unknown("clipped_or_overlapping_parts")

    left_pixels, right_pixels = (labels == part[-1] for part in parts)
    # The frozen detector may see only one side, but must cover a substantial
    # part of it. Its right edge cannot stand in for the right rim.
    hit = labels[max(0, t-y):min(v, b)-y, max(0, l-x):min(u, r)-x]
    counts = [int((hit == part[-1]).sum()) for part in parts]
    if (sum(counts) < .25*(u-l)*(v-t)
            or max(counts[0]/left_pixels.sum(), counts[1]/right_pixels.sum()) < .5):
        return unknown("unmatched_candidate")
    colours = [np.median(crop[m], axis=0) for m in (left_pixels, right_pixels)]
    if np.max(abs(colours[0]-colours[1])) > 40:
        return unknown("incompatible_colours")

    pad = ceil(.2*(bottom-top))
    top, bottom = max(0, top-pad), min(b-y, bottom+pad)
    strip = _post(crop, left_pixels, right_pixels, top, bottom)
    if strip is None:
        return unknown("unverified_separator")
    left_limit, right_limit = strip
    lo = max(0, min(left[0]-pad, left_limit-50))
    hi = min(r-x, max(right[2]+pad, right_limit+50))
    if left_limit-lo < 50 or hi-right_limit < 50 or bottom-top < 90:
        return unknown("insufficient_context")
    windows = [[lo, top, left_limit, bottom], [right_limit, top, hi, bottom]]
    if compare_rims(crop, crop, windows)["offset_xy_px"] is None:
        return unknown("insufficient_arc_support")
    return dict(windows_xyxy=windows, reason="selected", excluded_x=list(strip),
                components_xyxy=[list(p[:4]) for p in parts])
