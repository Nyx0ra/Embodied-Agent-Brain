"""Diagnostics for an offline review, never a physical identity decision."""
from dataclasses import dataclass

import numpy as np

from .observation_demand import ProjectedCoverage
from .tabletop_semantics import _iou, _MARGIN, _REVIEW, _STRONG


def framing(uv, size):
    """Pre-exposure margin and available context. No pixels or detector outputs."""
    points = np.asarray(uv, dtype=float)
    bounds = np.asarray(size, dtype=float)
    if (bounds.shape != (2,) or points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(bounds).all()
            or (points < 0).any() or (points >= bounds).any()):
        raise ValueError("invalid projected image points")
    span = np.maximum(np.ptp(points, axis=0), 1.)
    clearance = np.minimum(points.min(0), bounds-points.max(0))
    # A truncated outline may still be useful. Never reject a view on this basis.
    margin = float(np.minimum(clearance / (.25 * span), 1.).min())
    space = min(1., float(bounds.prod() / (4 * span.prod())))
    return (.25 + .75 * margin) * space


@dataclass(frozen=True)
class RegionReview:
    index: ProjectedCoverage
    frame: int
    digest: str
    kind: str
    shared: frozenset


def compare_boxes(a, b, ids_a, ids_b):
    """Split/nested outlines with independent point support and geometric checks."""
    overlap = _iou(a, b)
    if overlap < .15:
        return "separate_regions"
    if min(len(ids_a), len(ids_b)) < 3:
        return "unknown"
    common = ids_a & ids_b
    if len(common) < 3 or len(common) < .8 * len(ids_a | ids_b):
        return "unknown"
    if overlap >= .65:
        return "consistent"
    if overlap < .5:
        return "unknown"
    # A change to one boundary is compatible with extent jitter. Translation,
    # diagonal drift and partially overlapping neighbours remain unresolved.
    w = min(a[2]-a[0], b[2]-b[0])
    h = min(a[3]-a[1], b[3]-b[1])
    delta = np.abs(np.subtract(a, b)) / [w, h, w, h]
    return "extent_change" if np.count_nonzero(delta > .1) == 1 else "unknown"


def inspect_regions(reading, uv, rows, label):
    """Read both directions of the final crop, in original image coordinates.

    Map support comes only from the current exposure. Other same-class detections
    are retained for audit, including those that miss the projected task region.
    """
    vote = reading.votes[-1]
    option = reading.option
    visible = option.view.visible
    ids = np.array(sorted(option.view.index.universe))[visible]
    matched = np.array(reading.depth)[visible] == "matched"
    uv = np.asarray(uv, dtype=float)
    if (len(rows) != 2 or uv.shape != (len(ids), 2) or not len(ids)
            or not np.isfinite(uv).all()):
        raise ValueError("unbound projection")
    audit, relevant = [], []
    for direction in rows:
        scoped = []
        detections = []
        for score, category, box in direction:
            x, y, r, d = box
            if not (0 <= score <= 1 and 0 <= x < r and 0 <= y < d):
                raise ValueError("bad detection")
            if category != label or score < _REVIEW:
                continue
            mask = ((uv >= [x, y]) & (uv < [r, d])).all(1)
            rival = any(k != label and other >= score - _MARGIN and _iou(box, alt) >= .5
                        for other, k, alt in direction)
            row = dict(box=box, score=score, rival=rival, projected=int(mask.sum()),
                       ids=ids[mask & matched].tolist())
            detections.append(row)
            if 2 * mask.sum() >= len(ids):
                scoped.append(row)
        audit.append(detections)
        relevant.append(scoped)

    kind, shared = "unknown", frozenset()
    if any(len(region) > 1 for region in relevant):
        kind = "multiple_hypotheses"
    elif all(relevant):
        a, b = (region[0] for region in relevant)
        if min(a["score"], b["score"]) >= _STRONG and not (a["rival"] or b["rival"]):
            left, right = frozenset(a["ids"]), frozenset(b["ids"])
            kind = compare_boxes(a["box"], b["box"], left, right)
            shared = left & right
    return RegionReview(option.view.index, option.frame, vote["digest"], kind, shared), audit


def corroborates(before, after):
    """A shared projected location can justify review but never proves identity."""
    if (before is None or after is None or before.frame == after.frame
            or before.index != after.index or before.digest == after.digest
            or before.kind != "extent_change" or after.kind != "consistent"):
        return False
    shared = len(before.shared & after.shared)
    return shared >= 3 and 2 * shared >= min(len(before.shared), len(after.shared))
