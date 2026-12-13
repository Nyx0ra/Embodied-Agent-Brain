"""Read-only selection among short, complete archived viewpoint sequences."""
from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np

from .observation_demand import ProjectedCoverage


WIDTHS_MM = (80, 120, 160)
SATURATION_PX = 96.


@dataclass(frozen=True)
class View:
    """Rows follow sorted target voxel IDs. Pixels are sampled at 640 input width."""
    index: ProjectedCoverage
    yaw: float
    visible: np.ndarray
    pixels: np.ndarray

    def __post_init__(self):
        n = len(self.index.universe)
        if (self.index.seen or not isfinite(self.yaw) or self.visible.shape != (n,)
                or self.visible.dtype != bool or self.pixels.shape != (n, len(WIDTHS_MM))
                or not np.isfinite(self.pixels).all() or np.any(self.pixels < 0)
                or np.any(self.pixels > 640) or np.any(self.pixels[~self.visible])):
            raise ValueError("invalid or unbound projection")


@dataclass(frozen=True)
class Choice:
    route: str
    directions: tuple
    distance_m: float
    turn_deg: float
    cumulative: tuple

    @property
    def score(self):
        return self.cumulative[-1]


def progress(views, *, area=False):
    """Credit each cell and width only for the improvement over its best prior view."""
    best = None
    totals = []
    for view in views:
        if view is None or not view.index.universe:
            return None
        if best is None:
            index = view.index
            best = np.zeros_like(view.pixels, dtype=float)
        elif view.index != index:
            raise ValueError("mixed task or voxel index")
        value = view.visible[:, None] if area else np.minimum(view.pixels/SATURATION_PX, 1.)
        np.maximum(best, value, out=best)
        totals.append(float(best.sum()/len(WIDTHS_MM)))
    return tuple(totals) or None


def feasible_sequences(routes, *, shots, start_yaw, limit_m, mode="target"):
    """Enumerate only exported prefixes. Each route holds (cumulative metres, views) pairs.

    An unknown view cannot be chosen. Zero score is retained for baseline comparisons,
    never evidence of absence. Costs and tie breaks are independent of test outcomes.
    """
    if (type(shots) is not int or not 1 <= shots <= 6 or not isfinite(start_yaw)
            or not isfinite(limit_m) or limit_m < 0 or mode not in ("target", "area", "archive", "fixed", "guarded")):
        raise ValueError("invalid budget or policy")
    index = None
    for name, stations in sorted(routes.items()):
        if len(stations) < shots:
            continue
        prev = 0.
        offers = []
        for distance, pair in stations[:shots]:
            if not isfinite(distance) or distance < prev or set(pair) != {"archive", "fixed"}:
                raise ValueError("invalid route prefix")
            prev = distance
            available = []
            for key in ("archive", "fixed"):
                view = pair[key]
                if view is None or (mode in pair and mode != key):
                    continue
                if index is not None and index != view.index:
                    raise ValueError("incomparable targets")
                index = view.index
                if key == "fixed" and abs((view.yaw-start_yaw+180) % 360-180) > 1e-6:
                    raise ValueError("fixed direction changed")
                available.append((key, view))
            offers.append(available)
        if prev > limit_m + 1e-8:
            continue
        for sequence in product(*offers):
            keys, views = zip(*sequence)
            yaws = [start_yaw] + [v.yaw for v in views]
            turns = [abs((b-a+180) % 360-180) for a, b in zip(yaws, yaws[1:])]
            if max(turns) > 105+1e-8:
                continue
            yield name, keys, prev, sum(turns), views


def choose(routes, *, shots, start_yaw, limit_m, mode="target"):
    options = []
    for name, keys, distance, turn, views in feasible_sequences(
            routes, shots=shots, start_yaw=start_yaw, limit_m=limit_m, mode=mode):
        totals = progress(views, area=mode == "area")
        if totals is not None:
            options.append(Choice(name, keys, distance, turn, totals))
    if mode == "guarded":
        # Compare at the same horizon and travel cap. An area gain elsewhere cannot
        # compensate for losing a fixed-view cell or shrinking its sampled target.
        fixed = choose(routes, shots=shots, start_yaw=start_yaw, limit_m=limit_m, mode="fixed")
        if fixed is None:
            return None

        def envelope(plan):
            sequence = [routes[plan.route][i][1][key] for i, key in enumerate(plan.directions)]
            return (np.logical_or.reduce([v.visible for v in sequence]),
                    np.minimum(np.maximum.reduce([v.pixels for v in sequence]), SATURATION_PX))

        covered, widths = envelope(fixed)

        def improves(plan):
            if plan.score <= fixed.score + 1e-8:
                return False
            mask, pixels = envelope(plan)
            return np.all(mask[covered]) and np.all(pixels >= widths-1e-8)

        options = [fixed] + [plan for plan in options if improves(plan)]
    # Prefer earlier gains, then shorter travel, smaller turn and stable enumeration.
    return max(options, key=lambda c: (c.score, sum(c.cumulative), -c.distance_m, -c.turn_deg),
               default=None)
