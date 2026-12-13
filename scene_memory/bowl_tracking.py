"""Offline image tracks of a known coloured prop in one camera stream.

A track is a short-lived 2-D correspondence hypothesis. It never supplies
an object ID, an unseen box, a release event or an action/effect verdict.
"""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import hypot

import numpy as np
from scipy import ndimage

from .bowl_appearance import BowlAppearance


Box = tuple[int, int, int, int]


def prop_regions(rgb: np.ndarray, profile: BowlAppearance) -> list[Box]:
    """Find bright regions near the reference hue, tolerating shadows and a broken rim."""
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 48):
        raise ValueError("expected RGB8 frame")
    height, width = rgb.shape[:2]
    low, mid, high = sorted(range(3), key=profile.color_rgb.__getitem__)
    ref = profile.color_rgb
    span = ref[high] - ref[low]
    if span < 25:
        raise ValueError("weak reference colour")
    # Relative channel offsets remove additive grey and common gain. Keep
    # a brightness/saturation floor to avoid joining dark wood or grey shadows.
    ratio = (ref[mid] - ref[low]) / span
    peak = rgb[..., high].astype(np.int16)
    delta = peak - rgb[..., low]
    offset = rgb[..., mid].astype(np.int16) - rgb[..., low]
    mask = ((peak >= .6 * ref[high]) & (delta >= .55 * span) & (delta * 5 >= peak)
            & (offset >= max(.04, ratio - .4) * delta) & (offset <= min(.96, ratio + .4) * delta))
    pad = max(1, round(.004 * min(width, height)))
    joined = ndimage.binary_closing(np.pad(mask, pad), iterations=pad)[pad:-pad, pad:-pad]
    labels, count = ndimage.label(joined)
    boxes = []
    for key, bounds in enumerate(ndimage.find_objects(labels, count), 1):
        yy, xx = bounds
        w, h = xx.stop - xx.start, yy.stop - yy.start
        if (xx.start == 0 or yy.start == 0 or xx.stop == width or yy.stop == height
                or min(w, h) < .035 * min(width, height) or not .8 <= w/h <= 2.8):
            continue
        pixels = (labels[bounds] == key) & mask[bounds]
        area = int(pixels.sum())
        if not .001 * width * height <= area <= .2 * width * height:
            continue
        if not .36 <= area / (w*h) <= .965:
            continue
        brightness = peak[bounds][pixels]
        if np.median(brightness) < .76 * ref[high] or np.ptp(np.percentile(brightness, (5, 95))) < 14:
            continue
        boxes.append((xx.start, yy.start, xx.stop, yy.stop))
    return sorted(boxes)


def _near(old: Box, new: Box, seconds: float) -> bool:
    x, y, r, b = old
    u, v, s, t = new
    if max((r-x)/(s-u), (s-u)/(r-x), (b-y)/(t-v), (t-v)/(b-y)) > 1.6:
        return False
    shift = hypot((x+r-u-s)/2, (y+b-v-t)/2)
    return shift <= (.23 + 2.5 * min(seconds, .2)) * hypot(r-x, b-y)


@dataclass(frozen=True)
class Observation:
    state: str
    track: int | None = None
    observed_box: Box | None = None


class PropTracker:
    """One source, one visual hypothesis. Confirm three distinct adjacent images.

    A short dropout preserves the last search neighbourhood, never an observation.
    Require three fresh matches again after a dropout. Retire on competition.
    """
    def __init__(self, source: str, time_base: Fraction):
        if (not isinstance(source, str) or not source.strip()
                or not isinstance(time_base, Fraction) or time_base <= 0):
            raise ValueError("expected a camera/recording identity and positive time base")
        self.source = source
        self.time_base = time_base
        self._serial = 0
        self._last_pts = None
        self._shape = None
        self._seen = set()
        self._clear()

    def _clear(self):
        self._previous = None
        self._hits = 0
        self._track = None

    def update(self, *, source: str, pts: int, rgb: np.ndarray, boxes: list[Box]) -> Observation:
        if (source != self.source or type(pts) is not int or pts < 0
                or (self._last_pts is not None and pts <= self._last_pts)):
            raise ValueError("foreign or unordered frame")
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or min(rgb.shape) <= 0
                or (self._shape is not None and self._shape != rgb.shape)):
            raise ValueError("changed or invalid frame format")
        height, width = rgb.shape[:2]
        if not isinstance(boxes, list) or any(
                not isinstance(b, tuple) or len(b) != 4 or any(type(x) is not int for x in b)
                or not (0 < b[0] < b[2] < width and 0 < b[1] < b[3] < height) for b in boxes):
            raise ValueError("bad or clipped region")
        self._shape = rgb.shape
        if self._last_pts is not None and (pts - self._last_pts) * self.time_base > Fraction(1, 5):
            self._clear()
        self._last_pts = pts
        digest = sha256(np.ascontiguousarray(rgb)).digest()
        if digest in self._seen:
            self._clear()
            return Observation("repeat")
        self._seen.add(digest)
        if self._previous is not None:
            stamp, box = self._previous
            dt = (pts - stamp) * self.time_base
            if dt > Fraction(2, 5):
                self._clear()
            else:
                boxes = [b for b in boxes if _near(box, b, float(dt))]
        if not boxes:
            self._hits = 0
            if self._track is None:
                self._clear()
            return Observation("gap" if self._track is not None else "unknown")
        if len(boxes) != 1:
            self._clear()
            return Observation("ambiguous")
        self._previous = pts, boxes[0]
        self._hits += 1
        if self._hits < 3:
            return Observation("pending")
        resumed = self._hits == 3 and self._track is not None
        if self._track is None:
            self._serial += 1
            self._track = self._serial
        return Observation("resumed" if resumed else "observed", self._track, boxes[0])
