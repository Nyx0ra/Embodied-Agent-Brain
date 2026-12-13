"""Offline reacquisition of a visual candidate. Never resolves physical identity."""
from dataclasses import dataclass
from math import isfinite

from scene_memory.tabletop_semantics import _iou


def _number(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def _points(ids):
    return type(ids) is frozenset and all(type(i) is int and i >= 0 for i in ids)


@dataclass(frozen=True)
class Reference:
    task: str
    stream: str  # one camera / scene version / coordinate system
    template: str
    unit: str
    anchors: frozenset[int] = frozenset()  # immutable seed point IDs

    def __post_init__(self):
        if (not all(isinstance(s, str) and s.strip() for s in (self.task, self.stream, self.template))
                or self.unit not in ("seconds", "frames") or not _points(self.anchors)
                or 0 < len(self.anchors) < 3):
            raise ValueError("bad reference")


@dataclass(frozen=True)
class Reading:
    reference: Reference
    stamp: float
    digest: str
    cue: str  # target-relative evidence from one exposure, after resolving alternatives
    box: tuple = ()
    points: frozenset[int] = frozenset()

    def __post_init__(self):
        if (not isinstance(self.reference, Reference) or not _number(self.stamp)
                or (self.reference.unit == "frames" and type(self.stamp) is not int)
                or not isinstance(self.digest, str) or len(self.digest) != 64
                or any(c not in "0123456789abcdef" for c in self.digest)
                or self.cue not in ("match", "missing", "ambiguous", "conflict", "lookalike")
                or type(self.box) is not tuple or not _points(self.points)):
            raise ValueError("bad reading")
        if self.cue == "match":
            if (len(self.box) != 4 or not all(_number(x) for x in self.box)
                    or self.box[0] >= self.box[2] or self.box[1] >= self.box[3]
                    or (self.points and not self.reference.anchors)):
                raise ValueError("bad candidate")
        elif self.box or self.points:
            raise ValueError("unresolved evidence cannot nominate a candidate")


class Recovery:
    """Single-stream causal reducer. Episode numbers are local to one replay.

    A fading search hint cannot vote for a new episode. With mapped evidence,
    require points common to the immutable template, episode seed, previous
    and current observation. Colour-only continuity permits visual review only.
    """

    def __init__(self, reference, half_life):
        if not isinstance(reference, Reference) or not _number(half_life) or half_life <= 0:
            raise ValueError("bad recovery config")
        self._ref = reference
        self._half = half_life
        self._time = self._last_match = None
        self._seen = set()
        self._lookalike = False
        self._serial = 0
        self._hint = 0.
        self._reset()

    def _reset(self):
        self._seed = self._previous = None
        self._support = 0.

    def _consistent(self, item):
        if self._ref.anchors:
            return len(self._ref.anchors & self._seed.points & self._previous.points & item.points) >= 3
        # Same image plane only. Do not chain A~B~C when A and C disagree.
        return min(_iou(p.box, item.box) for p in (self._seed, self._previous)) >= .3

    def step(self, item):
        if (not isinstance(item, Reading) or item.reference != self._ref
                or (self._time is not None and item.stamp <= self._time)):
            raise ValueError("foreign or nonmonotonic reading")
        elapsed = 0 if self._time is None else item.stamp - self._time
        self._time = item.stamp
        decay = 2 ** (-elapsed / self._half)
        self._hint *= decay
        self._support *= decay
        ended = None
        reason = None
        if self._last_match is not None and item.stamp - self._last_match >= 2 * self._half:
            reason = "expired"
            self._hint = 0.
            self._last_match = None

        cue = item.cue
        # A known non-unique appearance does not become distinctive when
        # time passes or a detector stops returning the other instance.
        if cue == "lookalike":
            self._lookalike = True
        if self._lookalike and not self._ref.anchors and cue == "match":
            cue = "lookalike"
        if item.digest in self._seen and cue == "match":
            cue = "duplicate"
        self._seen.add(item.digest)
        if cue == "match" and self._ref.anchors and len(item.points & self._ref.anchors) < 3:
            cue = "weak_anchor"
        if cue != "match":
            if cue in ("conflict", "ambiguous", "lookalike"):
                self._hint = 0.
                self._last_match = None
            reason = reason or cue
        elif self._previous and self._support < .5:
            reason = reason or "decayed"
        elif self._previous and not self._consistent(item):
            reason = reason or "discontinuity"
            self._hint = 0.
        if reason:
            ended = self._serial if self._previous else None
            self._reset()

        state = "unknown"
        if cue == "match":
            if self._seed is None:
                self._serial += 1
                self._seed = item
            self._last_match = item.stamp
            self._previous = item
            self._support = min(2., self._support + 1.)
            self._hint = self._support
            state = "pending"
            if self._support >= 1.5:
                state = "map_candidate" if self._ref.anchors else "visual_review"

        return dict(state=state, cue=cue, episode=self._serial if self._seed else None,
                    revoked=ended, reason=reason, support=self._support, search_hint=self._hint,
                    lookalike_seen=self._lookalike, physical_identity="unknown")
