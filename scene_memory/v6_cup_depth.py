"""Local co-raster depth diagnostics for archived regions. Never assign an ID.

The caller verifies original capture digests, pose convention, station and
chronology. Depth is optical-axis uint16 millimetres. Only observations
selected by the caller's retained mask can contribute. Shared pixels and
areas outside a reflected proposal are excluded from the region.
"""
from collections import Counter

import numpy as np

from .target_visibility import project
from .v6_instance_regions import _box
from .v6_perception import _require

TOLERANCES_M = (.03, .055, .1)


def region_masks(frame, region):
    """Return exclusive region and surrounding context before depth filtering."""
    w, h = frame["width"], frame["height"]
    inside = np.zeros((h, w), bool)
    outside = np.ones_like(inside)
    found = False
    for item in frame["candidates"]:
        box = _box(item["bbox_xyxy"], w, h)
        if item["label"] == "cup" and item["proposal_index"] == region["proposal_index"]:
            _require(not found and item["bbox_xyxy"] == region["bbox_xyxy"], "wrong proposal")
            found = True
            inside[box] = True
            if "reflected_box" in item:
                reflected = np.zeros_like(inside)
                reflected[_box(item["reflected_box"], w, h)] = True
                inside &= reflected
        else:
            outside[box] = False
    _require(found, "missing proposal")
    inside &= outside
    outside[_box(region["bbox_xyxy"], w, h)] = False
    return inside, outside


def _check(z, mask):
    _require(z.ndim == 2 and z.dtype == np.uint16 and mask.shape == z.shape
             and mask.dtype == bool and np.all(z[mask] > 0), "invalid depth grid or mask")


def _summary(mm):
    limits = (np.percentile(mm, [5, 50, 95])/1000).tolist() if mm.size else None
    return dict(pixels=int(mm.size), p05_median_p95_m=limits)


def describe_region(z, retained, inside, outside, region):
    """Check colour support and same-row relief against both lateral flanks.

    Differences are an exploratory contour cue. Surface slope, reflectance
    and occlusion can all change the signed gaps. No geometry is imputed.
    """
    _check(z, retained)
    _require(all(m.shape == z.shape and m.dtype == bool for m in (inside, outside))
             and not (inside & outside).any(), "invalid region masks")
    x, y, r, b = region["bbox_xyxy"]
    roi = _box(region["bbox_xyxy"], *z.shape[::-1])
    _require(inside.sum() == inside[roi].sum(), "mask outside proposal")
    support = retained & inside
    colors = {}
    for name, channel in region["colors"].items():
        mask = np.zeros_like(inside)
        for row, left, end in channel["runs"]:
            _require(y <= row < b and x <= left < end <= r, "color outside proposal")
            mask[row, left:end] = True
        _require(mask.sum() == channel["pixels"] and not (mask & ~inside).any(), "unlinked color")
        colors[name] = _summary(z[support & mask])

    pad = max(5, (r-x)//5)
    gaps = []
    for row in range(y, b):
        fg = z[row, support[row]]
        left, right = slice(max(0, x-pad), x), slice(r, r+pad)
        bg = [z[row, s][(retained[row, s] & outside[row, s])] for s in (left, right)]
        if min(len(fg), len(bg[0]), len(bg[1])) >= 5:
            gaps.append([np.median(side)-np.median(fg) for side in bg])
    delta_m = np.asarray(gaps).reshape(-1, 2)/1000
    relief = [dict(tolerance_m=t, both_farther=int(np.all(delta_m > t, axis=1).sum()),
                   either_nearer=int(np.any(delta_m < -t, axis=1).sum())) for t in TOLERANCES_M]
    status = ("no_exclusive_region" if not inside.any() else
              "no_measurement" if not support.any() else
              "insufficient_flanks" if not gaps else "sampled")
    return dict(status=status, raw_box=_summary(z[roi][retained[roi]]), exclusive=_summary(z[support]),
                colors=colors, flank_rows=len(gaps), relief=relief,
                median_left_right_gap_m=np.median(delta_m, axis=0).tolist() if gaps else None)


def _pose(pose):
    _require(pose.shape == (4, 4) and np.isfinite(pose).all()
             and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
             and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
             and np.linalg.det(pose[:3, :3]) > 0, "expected rigid c2w")


def reproject(source, target, k):
    """Project exclusive source samples to one other same-station capture.

    Arguments are (z_mm, retained, region_mask, c2w_m). Count source
    samples, not independent targets. The projected pixels may collide.
    Nearer returns suggest occlusion. Farther returns conflict with a
    static projection but cannot prove movement or empty space.
    """
    for grid, keep, mask, pose in (source, target):
        _check(grid, keep)
        _pose(pose)
        _require(mask.dtype == bool and mask.shape == grid.shape == (k["image_height"], k["image_width"]),
                 "misaligned geometry")
    z, valid, mask, pose = source
    depth, retained, region, other = target
    v, u = np.nonzero(valid & mask)
    # Use the existing projector's intrinsic checks before any division.
    project(np.empty((0, 3)), k)
    rays = np.column_stack(((u-k["cx"])/k["fx"], (v-k["cy"])/k["fy"], np.ones(len(u))))
    world = (rays * (z[v, u]/1000)[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    image = project((world-other[:3, 3]) @ other[:3, :3], k)
    cols, rows = np.rint(image.uv[image.in_frame]).astype(int).T
    hits = np.zeros_like(image.in_frame)
    hits[image.in_frame] = region[rows, cols]
    states = []
    for tolerance in TOLERANCES_M:
        observed = image.depth_states(depth/1000, ~retained, tolerance)
        states.append(dict(tolerance_m=tolerance, whole_view=dict(Counter(observed.tolist())),
                           within_region=dict(Counter(observed[hits].tolist()))))
    overlap = int((retained[rows, cols] & region[rows, cols]).sum())
    status = ("missing_source_depth" if not len(u) else
              "outside_view" if not image.in_frame.any() else
              "disjoint_projection" if not hits.any() else
              "missing_target_depth" if not overlap else "sampled")
    return dict(source_pixels=len(u), in_view=int(image.in_frame.sum()), in_region=int(hits.sum()),
                comparable=overlap, status=status, states=states, physical_identity="unknown")
