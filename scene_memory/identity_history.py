"""Conservative, offline evidence for duplicate chair proposals on a static map."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np

from .observation_demand import ProjectedCoverage
from .tabletop_semantics import _iou


@dataclass(frozen=True)
class Proposal:
    box: tuple
    score: float
    points: frozenset
    core_m: float | None
    rival: bool = False
    anchor_m: float | None = None

    def __post_init__(self):
        x, y, r, b = self.box
        if (not np.isfinite(self.box).all() or not (0 <= x < r and 0 <= y < b)
                or not 0 <= self.score <= 1
                or any(v is not None and not (isfinite(v) and v > 0)
                       for v in (self.core_m, self.anchor_m))):
            raise ValueError("invalid detection")


@dataclass(frozen=True)
class Exposure:
    index: ProjectedCoverage
    frame: int
    digest: str
    centre_m: tuple
    axis: tuple
    matched: frozenset
    directions: tuple

    def __post_init__(self):
        if (type(self.frame) is not int or self.frame < 0 or not self.digest
                or len(self.centre_m) != 3 or not np.isfinite(self.centre_m).all()
                or len(self.axis) != 3 or not np.isclose(np.linalg.norm(self.axis), 1.)
                or len(self.directions) != 2 or not self.matched <= self.index.universe
                or any(not p.points <= self.matched for side in self.directions for p in side)):
            raise ValueError("invalid or unbound exposure")


def core_depth(depth_m, excluded, box):
    """Central 40% of both axes. Missing, masked and nonpositive depths abstain."""
    x, y, r, d = box
    if (depth_m.ndim != 2 or excluded.dtype != bool or depth_m.shape != excluded.shape
            or not (0 <= x < r <= depth_m.shape[1] and 0 <= y < d <= depth_m.shape[0])):
        raise ValueError("depth or crop mismatch")
    dx, dy = int((r-x)*.3), int((d-y)*.3)
    crop = np.s_[y+dy:d-dy, x+dx:r-dx]
    data = depth_m[crop]
    valid = data[~excluded[crop] & np.isfinite(data) & (data > 0)]
    if len(valid) < max(30, .25 * data.size):
        return None
    return float(np.median(valid))


def containment(a, b):
    x, y, r, d = a
    u, v, s, t = b
    overlap = max(0, min(r, s)-max(x, u)) * max(0, min(d, t)-max(y, v))
    return overlap / min((r-x)*(d-y), (s-u)*(t-v))


def _layer_conflict(a, b):
    return (a.core_m is not None and b.core_m is not None
            and abs(a.core_m-b.core_m) > .60)


def _mixed(p):
    return (p.core_m is not None and p.anchor_m is not None and abs(p.core_m-p.anchor_m) > .60)


def _anchor(exposure):
    """One intersection per exposure. Never vote once per crop, direction or query."""
    sides = []
    for proposals in exposure.directions:
        hits = [p for p in proposals if not p.rival and not _mixed(p) and p.score >= .60
                and len(p.points) >= max(3, .60*len(exposure.matched))]
        if not hits:
            return frozenset()
        sides.extend(hits)
    if any(_layer_conflict(a, b) or containment(a.box, b.box) < .8
           for a, b in combinations(sides, 2)):
        return frozenset()
    return frozenset.intersection(*(p.points for p in sides))


def _different_view(a, b):
    return (np.linalg.norm(np.subtract(a.centre_m, b.centre_m)) >= .05
            or np.dot(a.axis, b.axis) <= np.cos(np.deg2rad(10.)))


def history_support(prefix, shared, *, horizon=16):
    """Count distinct views of the same points, never transitive A-B-C links."""
    if not prefix or type(horizon) is not int or not 1 <= horizon <= 64:
        raise ValueError("invalid history")
    now = prefix[-1]
    if (any(item.index != now.index for item in prefix)
            or any(a.frame >= b.frame for a, b in zip(prefix, prefix[1:]))
            or not shared <= now.matched):
        raise ValueError("mixed, unordered or unsupported history")
    common = shared & _anchor(now)
    if len(common) < 3:
        return (), frozenset()
    accepted = [now]
    for old in reversed(prefix[:-1]):
        if now.frame-old.frame > horizon:
            break
        if any(old.digest == other.digest or not _different_view(old, other) for other in accepted):
            continue
        prior = _anchor(old)
        overlap = common & prior
        if len(overlap) >= max(3, .5*min(len(prior), len(shared))):
            accepted.append(old)
            common = overlap
        if len(accepted) == 3:
            break
    return tuple(item.frame for item in reversed(accepted)), common


def assess_pair(prefix, left, right, *, use_history=True):
    """No mutation, object binding, or motion. A compatible pair is for review only."""
    if not prefix or left == right or type(use_history) is not bool:
        raise ValueError("distinct proposals required")
    now = prefix[-1]

    def lookup(key):
        side, i = key
        if (type(side) is not int or side not in (0, 1)
                or type(i) is not int or not 0 <= i < len(now.directions[side])):
            raise ValueError("unknown proposal")
        return now.directions[side][i]

    a, b = lookup(left), lookup(right)
    shared = a.points & b.points
    views, common = history_support(prefix if use_history else [now], shared)
    overlap = _iou(a.box, b.box)
    nested = containment(a.box, b.box)
    report = dict(iou=overlap, containment=nested, shared=len(shared), views=views,
                  common=sorted(common), allows_3d_object_binding=False, allows_motion=False)

    def answer(kind, reason):
        return dict(report, kind=kind, reason=reason)

    if _layer_conflict(a, b):
        # A highly overlapping pair can sample different objects at its centre.
        # Conflicting depths alone do not establish two distinct instances.
        if overlap >= .5 and (_mixed(a) or _mixed(b)):
            return answer("unknown", "mixed_depth_layers")
        return answer("separate", "depth_disagreement")
    if _mixed(a) or _mixed(b):
        return answer("unknown", "off_anchor_depth")
    if overlap < .15:
        return answer("separate", "spatial_disagreement")
    if (a.rival or b.rival or min(a.score, b.score) < .45
            or len(shared) < max(3, .60*len(now.matched), .80*len(a.points | b.points))):
        return answer("unknown", "insufficient_shared_support")
    if a.core_m is None or b.core_m is None:
        return answer("unknown", "missing_core_depth")
    if not views:
        return answer("unknown", "ambiguous_anchor")
    if overlap >= .65 and min(a.score, b.score) >= .6:
        return answer("compatible", "strong_current_pair")
    if nested < .85 or overlap < .40:
        return answer("unknown", "inconsistent_outline")
    if len(views) < 2:
        return answer("unknown", "needs_another_view")
    return answer("compatible", "repeated_support")
