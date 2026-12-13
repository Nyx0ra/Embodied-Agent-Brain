"""Offline optical sampling and evidence overlap. No motion or identity decisions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Projection:
    uv: np.ndarray
    z: np.ndarray
    distance: np.ndarray
    in_frame: np.ndarray
    shape: tuple
    fx: float

    def sampled(self, width_m, minimum_px):
        """An unclipped horizontal segment parallel to the sensor, centred at each point."""
        if not np.isfinite([width_m, minimum_px]).all() or min(width_m, minimum_px) <= 0:
            raise ValueError("invalid sampling probe")
        pixels = self.fx * width_m / np.where(self.in_frame, self.z, np.inf)
        x = self.uv[:, 0]
        return (self.in_frame & (pixels >= minimum_px) & (x >= pixels/2)
                & (x + pixels/2 < self.shape[1]))

    def depth_states(self, depth_m, excluded, tolerance_m):
        """Test nearest pixel depth only. A missing or farther return cannot clear a ray."""
        if (depth_m.shape != self.shape or excluded.shape != self.shape or excluded.dtype != bool
                or not np.isfinite(tolerance_m) or tolerance_m <= 0):
            raise ValueError("invalid depth comparison")
        y, x = np.rint(self.uv[self.in_frame]).astype(int).T[::-1]
        z = depth_m[y, x]
        valid = np.isfinite(z) & (z > 0) & ~excluded[y, x]
        diff = z - self.z[self.in_frame]
        states = np.full(len(self.z), "outside", dtype="<U9")
        states[self.in_frame] = np.select(
            [~valid, diff < -tolerance_m, diff > tolerance_m],
            ["unknown", "nearer", "farther"], default="matched")
        return states


def project(camera_xyz, k):
    """OpenCV coordinates in metres, pixel centres 0..width-1. Preserve input order."""
    xyz = np.asarray(camera_xyz, dtype=float)
    w, h = k["image_width"], k["image_height"]
    fx, fy, cx, cy = (k[key] for key in ("fx", "fy", "cx", "cy"))
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or type(w) is not int or type(h) is not int or not np.isfinite([fx, fy, cx, cy]).all()
            or min(fx, fy) <= 0 or not (0 <= cx < w and 0 <= cy < h)):
        raise ValueError("invalid projection inputs")
    z = xyz[:, 2]
    uv = xyz[:, :2] * [fx, fy] / np.where(z > 1e-6, z, np.inf)[:, None] + [cx, cy]
    inside = (z > 1e-6) & (uv >= 0).all(axis=1) & (uv <= [w-1, h-1]).all(axis=1)
    return Projection(uv, z, np.linalg.norm(xyz, axis=1), inside, (h, w), fx)


def complement(views):
    """Within one frozen target index. None means no measurement, not an empty set."""
    seen = set()
    best = None
    steps = []
    for view in views:
        if view is None:
            steps.append(None)
            continue
        ids = set(view)
        steps.append(dict(count=len(ids), new=len(ids-seen), repeated=len(ids & seen)))
        best = max(best or 0, len(ids))
        seen.update(ids)
    return dict(steps=steps, union=len(seen) if best is not None else None, best=best,
                beyond_best=len(seen)-best if best is not None else None)


def overlap(a, b):
    """IoU on continuous box edges in the same image."""
    for box in (a, b):
        if (len(box) != 4 or not np.isfinite(box).all()
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError("invalid box")
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(hi-lo, 0)))
    area = sum((x[2]-x[0])*(x[3]-x[1]) for x in (a, b))
    return inter / (area-inter)
