"""Local shelf motion in display pixels. No calibration, identity or contact inference."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from .visual_change import _box


_RADIUS = 15
_SEARCH = 36
_INLIER = 2.5  # Local reprojection limit in pixels, not a physical tolerance.


def _sums(image):
    s = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    n = _RADIUS * 2 + 1
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def _peak(a, b, x, y, *, quality=False):
    """Unique zero-mean normalized correlation peak, or no match."""
    r = _RADIUS
    patch = a[y-r:y+r+1, x-r:x+r+1].astype(float)
    if patch.std() < 8:
        return None
    patch -= patch.mean()
    d = r + _SEARCH
    left, top = max(0, x-d), max(0, y-d)
    area = b[top:y+d+1, left:x+d+1].astype(float)
    energy = _sums(area**2) - _sums(area)**2 / patch.size
    corr = fftconvolve(area, patch[::-1, ::-1], mode="valid")
    corr /= np.sqrt(np.maximum(energy, 1e-6) * np.sum(patch**2))
    v, u = np.unravel_index(corr.argmax(), corr.shape)
    best = corr[v, u]
    if (not 0 < u < corr.shape[1]-1 or not 0 < v < corr.shape[0]-1
            or best < .85 or energy[v, u] < 64 * patch.size):
        return None
    corr[max(0, v-3):v+4, max(0, u-3):u+4] = 0
    gap = best - corr.max()
    if gap < .05:
        return None
    point = int(left + r + u), int(top + r + v)
    return (point, float(gap)) if quality else point


def _overlaps(x, y, boxes):
    r = _RADIUS
    return any(x+r >= l and x-r < h and y+r >= t and y-r < b for l, t, h, b in boxes)


def _surround(points, focus):
    # No extrapolation from one edge of the rack or a collinear set.
    angles = np.sort(np.angle(points - focus))
    return np.diff(np.r_[angles, angles[0]+2*np.pi]).max() < np.pi - 1e-6


@dataclass(frozen=True)
class ShelfMotion:
    """Similarity from reference to current image. Pixel centres have integer coordinates."""
    factor: complex
    offset: complex
    inliers: tuple
    max_error: float

    def project_box(self, box):
        # Inverse map all corners of a half-open box. Keep the enclosing rectangle.
        x, y, r, b = box
        points = np.array([complex(i-.5, j-.5) for i in (x, r) for j in (y, b)])
        points = (points - self.offset) / self.factor + (.5+.5j)
        return [float(f) for f in (points.real.min(), points.imag.min(), points.real.max(), points.imag.max())]

    def sample(self, image, box):
        """Pull back only the requested patch. Never fill unseen pixels."""
        x, y, r, b = box
        v, u = np.mgrid[y:b, x:r]
        p = (u + 1j*v) * self.factor + self.offset
        h, w = image.shape[:2]
        if p.real.min() < 0 or p.imag.min() < 0 or p.real.max() > w-1 or p.imag.max() > h-1:
            return None
        return np.stack([map_coordinates(c, (p.imag, p.real), order=1, output=np.float32)
                         for c in image.transpose(2, 0, 1)], axis=2)

    def as_dict(self):
        return dict(factor=[self.factor.real, self.factor.imag], offset=[self.offset.real, self.offset.imag],
                    anchor_indices=list(self.inliers), max_error_px=self.max_error)


def register_shelf(reference, current, anchors, region, *, excluded=(), current_excluded=()):
    """Fit a small similarity from distributed rack patches, never the target or hands.

    Anchors and the projected working region are defined on the reference. No
    chaining through intermediate frames. Unknown registration returns None.
    """
    if (reference.ndim != 2 or current.shape != reference.shape
            or any(a.dtype.kind not in "uif" or not np.isfinite(a).all()
                   or a.min() < 0 or a.max() > 255 for a in (reference, current))):
        raise ValueError("expected equal finite luminance images")
    h, w = reference.shape
    x, y, r, b = _box(region, w, h)
    focus = complex((x+r-1)/2, (y+b-1)/2)
    if not isinstance(anchors, (tuple, list)) or not 4 <= len(anchors) <= 16:
        raise ValueError("need four to sixteen shelf landmarks")
    for i, pt in enumerate(anchors):
        if (not isinstance(pt, (tuple, list)) or len(pt) != 2
                or any(type(z) is not int or not _RADIUS < z < size-1-_RADIUS
                       for z, size in zip(pt, (w, h)))
                or _overlaps(*pt, [region])
                or any(max(abs(pt[0]-a), abs(pt[1]-c)) <= 2*_RADIUS for a, c in anchors[:i])):
            raise ValueError("invalid, overlapping or in-region shelf landmark")
    before, after = ([_box(box, w, h) for box in boxes] for boxes in (excluded, current_excluded))
    ids, src, dst = [], [], []
    for i, (u, v) in enumerate(anchors):
        if _overlaps(u, v, before):
            continue
        hit = _peak(reference, current, u, v)
        if hit is None or _overlaps(*hit, after):
            continue
        back = _peak(current, reference, *hit)
        if back is None or max(abs(u-back[0]), abs(v-back[1])) > 1:
            continue
        ids.append(i)
        src.append(complex(u, v))
        dst.append(complex(*hit))

    required = max(4, (2*len(anchors)+2)//3)
    if len(src) < required:
        return None
    src, dst = np.array(src), np.array(dst)
    # Deterministic two-point hypotheses. Refit on the consensus only.
    best = None
    for i, j in combinations(range(len(src)), 2):
        a = (dst[j]-dst[i]) / (src[j]-src[i])
        errors = abs(a*(src-src[i]) + dst[i] - dst)
        keep = errors <= _INLIER
        if keep.sum() < required or not _surround(src[keep], focus):
            continue
        p, q = src[keep], dst[keep]
        a = np.vdot(p-p.mean(), q-q.mean()) / np.vdot(p-p.mean(), p-p.mean())
        t = q.mean() - a*p.mean()
        error = float(abs(a*p + t - q).max())
        if abs(abs(a)-1) > .04 or abs(np.angle(a)) > np.deg2rad(4) or error > _INLIER:
            continue
        indices = tuple(ids[k] for k in np.flatnonzero(keep))
        if best is None or (len(indices), -error) > (len(best.inliers), -best.max_error):
            best = ShelfMotion(complex(a), complex(t), indices, error)
    return best


def compare_candidate(motion, reference_rgb, current_rgb, reference_box, current_box, region):
    """Position and appearance of a visible subset. No implication of a full object."""
    result = dict(registration=None, raw_xyxy=current_box, relative_xyxy=None,
                  projection="unknown", changed_fraction=None, max_tile_change=None)
    if motion is None:
        return result
    result["registration"] = motion.as_dict()
    size = reference_rgb.shape[1], reference_rgb.shape[0]
    if current_box is None or reference_box is None:
        return result
    raw = _box(current_box, *size)
    ref = _box(reference_box, *size)
    if any(a == 0 or b == 0 or c == size[0] or d == size[1] or min(c-a, d-b) < 12
           for a, b, c, d in (raw, ref)):
        return result
    if (current_rgb.shape != reference_rgb.shape or current_rgb.ndim != 3 or current_rgb.shape[2] != 3
            or any(a.dtype.kind not in "ui" or a.min() < 0 or a.max() > 255 for a in (reference_rgb, current_rgb))):
        raise ValueError("expected equal RGB images with integer values in 0..255")
    aligned = motion.sample(current_rgb, ref)
    if aligned is None:
        return result
    x, y, r, b = ref
    changed = (np.abs(aligned - reference_rgb[y:b, x:r]) > 24).any(axis=2)
    result["changed_fraction"] = float(changed.mean())
    result["max_tile_change"] = max(float(tile.mean()) for row in np.array_split(changed, 3)
                                    for tile in np.array_split(row, 3, axis=1))
    box = motion.project_box(raw)
    result["relative_xyxy"] = box
    x, y, r, b = _box(region, *size)
    l, t, u, v = box
    if l >= x+3 and t >= y+3 and u <= r-3 and v <= b-3:
        result["projection"] = "inside"
    elif u <= x-3 or v <= y-3 or l >= r+3 or t >= b+3:
        result["projection"] = "outside"
    return result


def motion_summary(rows, times_ns):
    """Compare the *same* complete window. A gap is never filled or skipped."""
    out = dict(samples=len(rows), registered=sum(r["registration"] is not None for r in rows),
               motion_2d="unknown")
    if (len(times_ns) != len(rows) or any(type(t) is not int or t < 0 for t in times_ns)
            or any(a >= b for a, b in zip(times_ns, times_ns[1:]))):
        raise ValueError("invalid window timestamps")
    if (len(rows) < 3 or out["registered"] != len(rows)
            or any(r["relative_xyxy"] is None or r["max_tile_change"] is None or r["changed_fraction"] is None for r in rows)):
        return out
    for name, key in (("raw", "raw_xyxy"), ("relative", "relative_xyxy")):
        boxes = np.asarray([r[key] for r in rows], dtype=float)
        centres = (boxes[:, :2]+boxes[:, 2:])/2
        out[name] = dict(centre_span_xy_px=np.ptp(centres, axis=0).tolist(),
                         max_edge_span_px=float(np.ptp(boxes, axis=0).max()))
    if times_ns[-1]-times_ns[0] < 1_000_000_000 or max(b-a for a, b in zip(times_ns, times_ns[1:])) > 750_000_000:
        return out
    if out["relative"]["max_edge_span_px"] <= 2 and all(
            r["changed_fraction"] < .1 and r["max_tile_change"] < .4 for r in rows):
        out["motion_2d"] = "consistent_visible_patch"
    else:
        out["motion_2d"] = "change_or_jitter"
    return out
