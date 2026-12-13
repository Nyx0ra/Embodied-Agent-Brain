"""Local displacement of two visible arcs of a known pink prop, in shelf pixels.

The caller supplies registered RGB crops, two disjoint reference windows and
the existing candidate/visibility gate. No fill behind the post, no identity,
depth, contact or physical placement decision.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from .visual_change import _box


def _arc(image, box, inward, *, soft_edges=False, limit_gradient=False, smooth=False):
    """Oriented chromatic edges. Ignore an achromatic shelf or a lone straight post."""
    x, y, r, b = box
    patch = image[y:b, x:r].astype(float)
    red = gaussian_filter(patch[:, :, 0] - patch[:, :, 1], 1.6)
    gy, gx = np.gradient(red)
    horizontal = np.maximum(inward * gx - 1.5, 0)
    horizontal[:, :3] = horizontal[:, -3:] = 0
    peak = horizontal.argmax(axis=1)
    rows = np.arange(b-y)
    inside = np.clip(peak + 4*inward, 0, r-x-1)
    supported = rows[(horizontal[rows, peak] > 1.5) & (red[rows, inside] >= 55)]
    n = len(supported)
    if n < 40:
        return None
    # Require both ends of the arc. A vertical edge cannot constrain vertical motion.
    slope = gy[supported, peak[supported]]
    if (slope[:n//3] > 1).sum() < 8 or (slope[-(n//3):] < -1).sum() < 8:
        return None
    if soft_edges:
        # Keep the same arc eligibility test. In the correlation only, taper
        # both components together so weak oblique edges retain their direction.
        if smooth:
            # Keep eligibility at the original scale. Only the score uses
            # a wider filter to reduce sensitivity to edge sharpness.
            gy, gx = np.gradient(gaussian_filter(patch[:, :, 0] - patch[:, :, 1], 2.4))
        strength = np.maximum(inward * gx, 0)
        strength[:, :3] = strength[:, -3:] = 0
        weight = np.minimum(strength/2, 1)
        if limit_gradient:
            # Horizontal cuts from a cover or bright spot can dominate gy
            # despite weak inward support. Attenuate the entire vector, never
            # rotate it, and apply the same rule to both images before scoring.
            weight *= np.minimum(1, 3*strength / np.maximum(abs(gy), 1e-10))
        return (strength + 1j * gy) * weight
    # Real and imaginary channels keep the two gradient directions separate.
    return horizontal + 1j * gy * np.minimum(horizontal/2, 1)


def _match(reference, aligned, box, inward, *, soft_edges=False, limit_gradient=False):
    a, b = (_arc(image, box, inward, soft_edges=soft_edges, limit_gradient=limit_gradient)
            for image in (reference, aligned))
    return _correlate(a, b)


def _correlate(a, b):
    if a is None or b is None:
        return dict(offset_xy_px=None, reason="insufficient_arc")
    # Both energies use the full window. A tiny overlapping fragment cannot
    # win by normalizing only the few pixels still visible after a large shift.
    norm = np.sqrt((abs(a)**2).sum() * (abs(b)**2).sum())
    h, w = a.shape
    d = 13
    score = fftconvolve(b, a[::-1, ::-1].conj(), mode="full").real
    score = score[h-d-1:h+d, w-d-1:w+d] / norm
    y, x = np.unravel_index(score.argmax(), score.shape)
    best = float(score[y, x])
    if best < .85 or min(x, y) == 0 or max(x, y) == 2*d:
        return dict(offset_xy_px=None, reason="weak_or_clipped_peak", score=best)

    def subpixel(lo, hi):
        return .5 * (hi-lo) / max(1e-9, 2*best-lo-hi)

    dx = x-d + subpixel(score[y, x-1], score[y, x+1])
    dy = y-d + subpixel(score[y-1, x], score[y+1, x])
    score[max(0, y-4):y+5, max(0, x-4):x+5] = 0
    gap = best - float(score.max())
    if gap < .05:
        return dict(offset_xy_px=None, reason="ambiguous_peak", score=best, gap=gap)
    return dict(offset_xy_px=[float(dx), float(dy)], reason="matched", score=best, gap=gap)


def compare_rims(reference, aligned, windows, *, soft_edges=False, limit_gradient=False):
    """Compare directly to one reference, never to the previous detection."""
    if type(limit_gradient) is not bool or (limit_gradient and soft_edges is not True):
        raise ValueError("gradient limiting requires soft edges")
    if (reference.shape != aligned.shape or reference.ndim != 3 or reference.shape[2] != 3
            or not reference.size or any(a.dtype.kind not in "uif" or not np.isfinite(a).all()
                                         or a.min() < 0 or a.max() > 255 for a in (reference, aligned))):
        raise ValueError("expected equal finite RGB crops in 0..255")
    if not isinstance(windows, (tuple, list)) or len(windows) != 2:
        raise ValueError("expected two independent arc windows")
    h, w = reference.shape[:2]
    left, right = [_box(box, w, h) for box in windows]
    if (left[2] >= right[0] or left[1::2] != right[1::2]
            or any(r-x < 50 or b-y < 90 for x, y, r, b in (left, right))):
        raise ValueError("need disjoint left/right windows with a post gap and shared height")
    sides = [_match(reference, aligned, box, sign, soft_edges=soft_edges, limit_gradient=limit_gradient)
             for box, sign in ((left, 1), (right, -1))]
    out = dict(left=sides[0], right=sides[1], offset_xy_px=None, reason="missing_side")
    if all(s["offset_xy_px"] is not None for s in sides):
        pair = np.array([s["offset_xy_px"] for s in sides])
        out["disagreement_px"] = float(np.ptp(pair, axis=0).max())
        if out["disagreement_px"] > 2:
            out["reason"] = "sides_disagree"
        else:
            out.update(reason="paired", offset_xy_px=pair.mean(axis=0).tolist())
    return out


def registered_rims(reference_rgb, current_rgb, region, fit, windows, reference_box, candidate_box,
                    *, reference_hands=(), current_hands=()):
    """Compare in region-local pixels. A matching shelf alone is insufficient."""
    if fit is None:
        return dict(offset_xy_px=None, reason="unregistered")
    if reference_box is None or candidate_box is None:
        return dict(offset_xy_px=None, reason="missing_candidate")
    x, y, r, b = _box(region, reference_rgb.shape[1], reference_rgb.shape[0])
    aligned = fit.sample(current_rgb, region)
    if aligned is None:
        return dict(offset_xy_px=None, reason="cropped")
    # Require a current candidate in the monitored area. Its partial bounding
    # box is never used to locate the far edge or to align either arc.
    if not isinstance(windows, (list, tuple)) or len(windows) != 2:
        raise ValueError("expected two arc windows")
    hands = list(reference_hands) + [fit.project_box(h) for h in current_hands]
    shared = False
    for window in windows:
        l, t, u, v = _box(window, r-x, b-y)
        if any(min(x+u, c) > max(x+l, a) and min(y+v, d) > max(y+t, e)
               for a, e, c, d in hands):
            return dict(offset_xy_px=None, reason="hand_in_window")
        if all(min(x+u, c)-max(x+l, a) >= 12 and min(y+v, d)-max(y+t, e) >= 12
               for a, e, c, d in (reference_box, candidate_box)):
            shared = True
    if not shared:
        return dict(offset_xy_px=None, reason="outside_window")
    return compare_rims(reference_rgb[y:b, x:r], aligned, windows)


def soft_rim_comparison(primary, reference, current, region, fit, windows, *, limit_gradient=False):
    """Shadow measurement only after both primary arcs passed visibility gates.

    The primary must come from registered_rims on exactly these images and fit.
    Do not recover missing, occluded or ambiguous observations with a new score.
    """
    if primary["reason"] not in ("paired", "sides_disagree"):
        return dict(reason="primary_unavailable", primary_reason=primary["reason"], offset_xy_px=None)
    x, y, r, b = region
    aligned = fit.sample(current, region)
    if aligned is None:
        return dict(reason="cropped", offset_xy_px=None)
    return compare_rims(reference[y:b, x:r], aligned, windows, soft_edges=True, limit_gradient=limit_gradient)


def summarize_rims(rows, times_ns):
    """A complete, adequately sampled window is required even for a 2-D conclusion."""
    if (len(rows) != len(times_ns) or any(type(t) is not int or t < 0 for t in times_ns)
            or any(a >= b for a, b in zip(times_ns, times_ns[1:]))):
        raise ValueError("invalid rim timestamps")
    paired = [r for r in rows if r["offset_xy_px"] is not None]
    # Report the worst conflict even when that frame has no combined offset.
    disagreements = [r["disagreement_px"] for r in rows if "disagreement_px" in r]
    out = dict(samples=len(rows), paired=len(paired), status="unknown",
               max_disagreement_px=max(disagreements, default=None))
    if not paired:
        return out
    sides = np.array([[r[k]["offset_xy_px"] for k in ("left", "right")] for r in paired])
    if sides.shape != (len(paired), 2, 2) or not np.isfinite(sides).all():
        raise ValueError("invalid side offsets")
    spread = np.ptp(sides, axis=0)
    disagreement = float(np.ptp(sides, axis=1).max())
    out.update(paired_span_xy_px=np.ptp(sides.mean(axis=1), axis=0).tolist(),
               side_spans_xy_px=spread.tolist(), paired_max_disagreement_px=disagreement)
    if (len(rows) < 3 or len(paired) != len(rows) or disagreement > 2
            or times_ns[-1]-times_ns[0] < 1_000_000_000
            or any(b-a > 750_000_000 for a, b in zip(times_ns, times_ns[1:]))):
        return out
    if spread.max() <= 2:
        out["status"] = "consistent_2d"
    else:
        # Same direction, same axis and same pair of times on both sides.
        common = sides.min(axis=1).max(axis=0) - sides.max(axis=1).min(axis=0)
        if common.max() >= 4:
            out["status"] = "motion_2d"
    return out
