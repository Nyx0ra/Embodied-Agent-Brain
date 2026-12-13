"""Within-image estimates and cross-view location review. Neither binds an instance."""
from dataclasses import dataclass

import numpy as np

from .sparse_reinspection import SparseFrame, _colour


def surface_samples(frame: SparseFrame, review, proposal):
    """Retain measured, attribute-compatible pixels of only the requested cluster."""
    if review["digest"] != frame.digest:
        raise ValueError("foreign review")
    fresh = frame.assess(frame.digest, review["box"], review["colour"], proposal)
    if fresh != review:
        raise ValueError("review mismatch")
    if fresh["state"] != "supported":
        return np.empty((0, 3), dtype=np.int64)
    s = frame.samples
    x, y, r, b = fresh["box"]
    u, v, z = s[:, :3].T
    valid = (z >= 200) & (z <= 4000) & (u >= x) & (v >= y) & (u < r) & (v < b)
    pixels, groups = np.unique(s[valid, :2], axis=0, return_inverse=True)
    # Disagreement at a pixel is not a second observation.
    groups = groups.ravel()
    low = np.full(len(pixels), 4001)
    high = np.zeros(len(pixels), dtype=int)
    np.minimum.at(low, groups, z[valid])
    np.maximum.at(high, groups, z[valid])
    accept = proposal[valid] & _colour(s[valid, 3:], fresh["colour"]) & (low == high)[groups]
    return np.unique(s[valid][accept, :3], axis=0)


def estimate(samples, pixel, *, gap_px, radius_px=20):
    """Predict one pixel using only a surrounding annulus in one surface.

    Coordinates are integer pixel centres and axial depths in mm. The hidden
    disk is removed before any neighbour statistic. No recursive filling.
    """
    if (not isinstance(samples, np.ndarray) or samples.ndim != 2 or samples.shape[1] != 3
            or samples.dtype.kind not in "iu" or (samples < 0).any()
            or len(pixel) != 2 or any(type(i) is not int or i < 0 for i in pixel)
            or type(gap_px) is not int or type(radius_px) is not int or not 0 <= gap_px < radius_px):
        raise ValueError("expected pixel coordinates and a valid annulus")
    delta = samples[:, :2].astype(float) - pixel
    distance = np.linalg.norm(delta, axis=1)
    keep = ((distance > gap_px) & (distance <= radius_px)
            & (samples[:, 2] >= 200) & (samples[:, 2] <= 4000))
    xy, z, dist = delta[keep], samples[keep, 2].astype(float), distance[keep]
    out = dict(count=len(z), nearest=None, median=None, plane=None, reason="empty")
    if not len(z):
        return out
    if len(np.unique(xy, axis=0)) != len(z):
        raise ValueError("duplicate surface pixel")
    out.update(nearest=float(z[dist.argmin()]), median=float(np.median(z)), reason="sparse")
    if len(z) < 8:
        return out
    angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) >= np.pi-1e-8:
        return dict(out, reason="open_edge")
    if np.ptp(z) > max(60., .1*out["median"]):
        return dict(out, reason="discontinuity")
    # A local plane in camera coordinates has affine inverse axial depth.
    design = np.column_stack((xy/radius_px, np.ones(len(z))))
    weight = 1/np.maximum(4., dist)
    coeff, _, rank, _ = np.linalg.lstsq(design*weight[:, None], weight/z, rcond=None)
    fitted = design @ coeff
    if rank != 3 or coeff[2] <= 0 or np.any(fitted <= 0):
        return dict(out, reason="degenerate")
    pred = float(1/coeff[2])
    if not z.min()-2 <= pred <= z.max()+2 or np.percentile(abs(1/fitted-z), 90) > 15:
        return dict(out, reason="poor_fit")
    return dict(out, plane=pred, reason="estimate_only")


@dataclass(frozen=True)
class Witness:
    """One measured frame. Point IDs use a fixed scene version and task."""
    scope: str
    frame: int
    digest: str
    centre_m: tuple
    axis: tuple
    points: frozenset
    compatible: bool

    def __post_init__(self):
        if (not self.scope or not self.digest or type(self.frame) is not int or self.frame < 0
                or type(self.compatible) is not bool or type(self.points) is not frozenset
                or any(type(i) is not int or i < 0 for i in self.points)
                or any(type(v) is not tuple or len(v) != 3 or not np.isfinite(v).all()
                       for v in (self.centre_m, self.axis))
                or not np.isclose(np.linalg.norm(self.axis), 1., atol=1e-4)):
            raise ValueError("invalid observation")

    def distinct(self, other):
        return self.digest != other.digest and (
            np.linalg.norm(np.subtract(self.centre_m, other.centre_m)) >= .05
            or np.dot(self.axis, other.axis) <= np.cos(np.deg2rad(10)))


def corroborate(seed, alternate, now):
    """Two frozen witnesses; no transitive promotion or persistent identity writes."""
    if (not seed.scope == alternate.scope == now.scope or not seed.frame < alternate.frame < now.frame
            or not seed.distinct(alternate) or not seed.compatible or not alternate.compatible
            or len(seed.points & alternate.points) < 3):
        raise ValueError("unrelated or inconsistent reference views")
    hits = [len(p.points & now.points) for p in (seed, alternate)]
    out = dict(hits=hits, first=False, dual=False, physical_identity="unknown")
    if not now.compatible:
        return dict(out, reason="unconfirmed_current")
    if not now.distinct(seed):
        return dict(out, reason="repeat")
    out["first"] = hits[0] >= 3
    if not now.distinct(alternate):
        return dict(out, reason="repeat")
    # Direct support from both references is compulsory for dual review.
    # The alternative can rescue partial visibility, never replace the seed.
    dual = min(hits) >= 2 and max(hits) >= 3 and len(seed.points & alternate.points & now.points) >= 1
    return dict(out, dual=dual,
                reason="review_only" if dual else "insufficient_overlap")
