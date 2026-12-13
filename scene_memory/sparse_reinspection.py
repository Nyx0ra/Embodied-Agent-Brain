"""Sparse RGB-D review for recorded views only. No identity or motion authority."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math

import numpy as np
from PIL import Image


def _colour(rgb, colour):
    """Explicit task attributes, not category or instance recognition."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    if colour == "pink":
        return (r-g >= 35) & (b-g >= 18) & (r >= 90)
    if colour == "light_blue":
        return (b >= 150) & (g >= 130) & (b-r >= 60) & (g-r >= 45)
    if colour == "green":
        return (g >= 45) & (g-r >= 22) & (g-b >= 8)
    raise ValueError("unsupported task colour")


@dataclass(frozen=True)
class SparseFrame:
    """All samples belong to a single pinned RGB. Rows are u,v,z_mm,R,G,B."""
    digest: str
    png: bytes
    samples: np.ndarray

    def __post_init__(self):
        if type(self.png) is not bytes or sha256(self.png).hexdigest() != self.digest:
            raise ValueError("wrong image")
        with Image.open(BytesIO(self.png)) as image:
            if image.mode != "RGB" or image.format != "PNG":
                raise ValueError("expected RGB PNG")
            rgb = np.asarray(image)
        s = self.samples
        if (not isinstance(s, np.ndarray) or s.ndim != 2 or s.shape[1] != 6
                or s.dtype.kind not in "iu" or (s < 0).any()
                or (s[:, 0] >= rgb.shape[1]).any() or (s[:, 1] >= rgb.shape[0]).any()
                or not np.array_equal(rgb[s[:, 1], s[:, 0]], s[:, 3:])):
            raise ValueError("bad coordinates or RGB provenance")
        s = s.astype(np.int64, copy=True)
        s.setflags(write=False)
        object.__setattr__(self, "samples", s)

    def assess(self, digest, box, colour, proposal):
        """Review source membership; never borrow neighbouring object depths."""
        if digest != self.digest:
            raise ValueError("foreign proposal")
        with Image.open(BytesIO(self.png)) as image:
            rgb = np.asarray(image)
        if len(box) != 4 or not all(type(x) is int for x in box):
            raise ValueError("bad box")
        x, y, r, b = box
        if not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0]):
            raise ValueError("bad box")
        if (not isinstance(proposal, np.ndarray) or proposal.dtype.kind != "b"
                or proposal.shape != (len(self.samples),)):
            raise ValueError("unbound samples")
        visible = _colour(rgb[y:b, x:r], colour)
        u, v, z = self.samples[:, :3].T
        inside = (u >= x) & (u < r) & (v >= y) & (v < b)
        # A foreground edge may sit just outside a tight class box.
        context = (u >= x-16) & (u < r+16) & (v >= y) & (v < b)
        # Reject conflicting z at the same pixel. Repeated samples count once.
        pixels = {}
        for i in np.flatnonzero(context & (z >= 200) & (z <= 4000)):
            key = (int(u[i]), int(v[i]))
            old = pixels.get(key, i)
            if old is None or z[old] != z[i]:
                pixels[key] = None
            elif proposal[i] or key not in pixels:
                pixels[key] = i
        ids = np.asarray([i for i in pixels.values() if i is not None], dtype=int)
        adjacent = ids[~inside[ids]]
        ids = ids[inside[ids]]
        local = ids[proposal[ids]]
        good = local[visible[v[local]-y, u[local]-x]]
        other = np.concatenate((ids[~visible[v[ids]-y, u[ids]-x]],
                                adjacent[~_colour(rgb[v[adjacent], u[adjacent]], colour)]))
        cells = {(4*(u[i]-x)//(r-x), 4*(v[i]-y)//(b-y)) for i in good}
        density = len(good)/max(1, len(local))
        colour_hit = bool(visible.mean() >= .1)
        state = "unknown"
        depth = None
        if not colour_hit:
            state = "weak_rgb"
        elif len(local) < 12:
            state = "missing_depth"
        elif density < .25:
            state = "sample_conflict"
        elif len(good) >= 12 and len(cells) >= 3 and density >= .65:
            lo, hi = np.percentile(z[good], [10, 90])
            mid = float(np.median(z[good]))
            if hi-lo <= max(100., .18*mid):
                state, depth = "supported", mid
            else:
                state = "layer_ambiguity"

        # Compare nearby samples at similar image heights. A nearer surface
        # beside the target is not proof of ray occlusion or its identity.
        gaps = []
        if depth is not None:
            for i in other:
                peers = good[(abs(v[good]-v[i]) <= 6) & (abs(u[good]-u[i]) <= 48)]
                if len(peers) >= 3:
                    gaps.append(float(np.median(z[peers])-z[i]))
        nearer = [g for g in gaps if g >= max(60., .1*(depth or 0))]
        if len(nearer) >= 8:
            order = "nearer_neighbour"
        else:
            order = "unknown"
        return dict(state=state, box=tuple(box), colour=colour, colour_hit=colour_hit, rgb_fraction=float(visible.mean()),
                    proposed=len(local), compatible=len(good), occupied_cells=len(cells),
                    in_box=len(ids), depth_mm=depth, order=order, nearer_count=len(nearer),
                    nearer_gap_mm=float(np.median(nearer)) if len(nearer) >= 8 else None,
                    physical_identity="unknown", digest=digest)


@dataclass(frozen=True)
class Station:
    name: str
    digest: str
    x_m: float
    y_m: float
    yaw_deg: float
    uncertainty_deg: float

    def __post_init__(self):
        if (not self.name or not self.digest or not all(math.isfinite(v) for v in
                (self.x_m, self.y_m, self.yaw_deg, self.uncertainty_deg))
                or not 0 <= self.uncertainty_deg <= 180):
            raise ValueError("invalid station")


def next_look(stations, target_xy_m, history, *, budget, lookalike=False, half_angle=35.):
    """Advisory retrospective ranking. No pixels or target labels of future frames."""
    xy = np.asarray(target_xy_m, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("expected prior table XY in metres")
    x, y = np.median(xy, axis=0)
    pool = {s.digest: s for s in stations}
    if (len(pool) != len(stations) or len({s.name for s in stations}) != len(stations)
            or not math.isfinite(x) or not math.isfinite(y) or not 0 < half_angle < 90
            or type(budget) is not int or budget < 0 or type(lookalike) is not bool):
        raise ValueError("bad review inputs")
    seen = [h["digest"] for h in history]
    if len(set(seen)) != len(seen) or not set(seen) <= pool.keys():
        raise ValueError("inconsistent history")
    last = history[-1] if history else None
    reason = "locate"
    if lookalike:
        reason = "separate_instances"
    elif last:
        if last["state"] in ("sample_conflict", "layer_ambiguity") or last["order"] == "nearer_neighbour":
            reason = "separate_layers"
        elif last["state"] == "supported":
            reason = "visual_review"
        elif last["state"] == "missing_depth":
            reason = "sample_target_surface"
        else:
            reason = "improve_detail"
    result = dict(reason=reason, scores={}, frame=None, physical_identity="unknown")
    if reason == "visual_review" or len(history) >= budget:
        return dict(result, next="review" if reason == "visual_review" else "budget_exhausted")

    def bearing(s):
        return math.degrees(math.atan2(y-s.y_m, x-s.x_m))

    for s in stations:
        if s.digest in seen:
            continue
        delta = xy - (s.x_m, s.y_m)
        dist = np.linalg.norm(delta, axis=1)
        angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        margin = half_angle - abs((angles-s.yaw_deg+180) % 360-180) - s.uncertainty_deg
        viable = (dist >= .2) & (dist <= 2.) & (margin > 0)
        if viable.mean() < .1:
            continue
        separation = min((abs((bearing(s)-bearing(pool[h])+180) % 360-180)
                          for h in seen), default=90.)
        if reason.startswith("separate") and separation < 15:
            continue
        utility = float(np.sum(margin[viable]/half_angle / np.maximum(.5, dist[viable])) / len(xy))
        if reason.startswith("separate"):
            utility *= min(1., separation/60)
        result["scores"][s.name] = utility
    if not result["scores"]:
        return dict(result, next="need_new_evidence")
    best = max(result["scores"], key=result["scores"].get)
    return dict(result, next="review_recorded_view", frame=best)


def sample_request(frame, review, box, colour, *, side=21):
    """Request a target-interior patch for checking raw depth, never a new vote.

    No assumption that a depth map exists at this address. Stay in the original
    RGB coordinates. The caller must still check capture and registration.
    """
    if (review["digest"] != frame.digest or review["box"] != tuple(box)
            or review["colour"] != colour or type(side) is not int or side < 5
            or side % 2 != 1 or len(box) != 4 or not all(type(t) is int for t in box)):
        raise ValueError("bad patch request")
    with Image.open(BytesIO(frame.png)) as image:
        rgb = np.asarray(image)
    x, y, r, b = box
    if not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0]):
        raise ValueError("invalid crop")
    if review["state"] not in ("missing_depth", "sample_conflict", "layer_ambiguity"):
        return None
    match = _colour(rgb[y:b, x:r], colour)
    if min(match.shape) < side:
        return None

    def fractions(size):
        table = np.pad(match.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (table[size:, size:] + table[:-size, :-size]
                - table[:-size, size:] - table[size:, :-size]) / size**2

    scores = fractions(side)
    # Use wider colour context to break ties, not an individual seed pixel.
    pad = side//2
    if min(match.shape) >= side + 2*pad:
        scores[pad:-pad, pad:-pad] += .2 * fractions(side + 2*pad)
    row, col = map(int, np.unravel_index(scores.argmax(), scores.shape))
    if match[row:row+side, col:col+side].mean() < .75:
        return None
    return (x+col, y+row, x+col+side, y+row+side)
