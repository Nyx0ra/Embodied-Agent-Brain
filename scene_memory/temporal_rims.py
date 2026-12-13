"""Retrospective, shelf-relative evidence. Never interpolate a missing position."""
import numpy as np
from scipy.signal import fftconvolve

from .split_rim import _arc, _correlate, summarize_rims


def _ends(a, b, *, companion=None):
    """Locate the two ends of a reference arc together in an adjacent image.

    Fix the outer energy bands on the anchor before matching. Slide their mask
    with the template, not with a predicted position from the opposite side.
    """
    if a is None or b is None:
        return None
    power = abs(a)**2
    energy = power.sum()
    cumulative = power.sum(axis=1).cumsum()/energy
    # For lower occlusion test two disjoint bands of the upper arc. The
    # second band must independently agree at the same 2-D peak.
    upper = companion is not None
    top = cumulative <= .25
    bottom = ((cumulative > .25) & (cumulative <= .50)) if upper else cumulative >= .75
    if min(power[top].sum(), power[bottom].sum()) < .20*energy:
        return None
    mask = top | bottom
    template = a*mask[:, None]
    h, w = a.shape
    d = 13
    local = np.s_[h-1-d:h+d, w-1-d:w+d]
    dot = fftconvolve(b, template[::-1, ::-1].conj(), mode="full").real[local]
    # Count all candidate energy in each selected row. Horizontal clipping
    # therefore cannot increase the score by hiding an unmatched fragment.
    b_power = (abs(b)**2).sum(axis=1)
    selected = np.correlate(b_power, mask.astype(float), mode="full")[h-1-d:h+d]
    score = dot / np.sqrt(np.maximum(selected[:, None]*power[mask].sum(), 1e-10))
    # A high-contrast occluder can dominate total energy in b. Require
    # support relative to the clean template, independently of that edge.
    score[selected < .35*energy] = 0
    if upper:
        # The short upper contour can slide along its tangent. Fit one
        # translation to both windows, checking support in each separately.
        c, e = companion
        if c is None or e is None:
            return None
        ch, cw = c.shape
        full = fftconvolve(e, c[::-1, ::-1].conj(), mode="full").real
        full = full[ch-1-d:ch+d, cw-1-d:cw+d] / (np.linalg.norm(c)*np.linalg.norm(e))
        partial = score
        score = (partial+full)/2
    y, x = np.unravel_index(score.argmax(), score.shape)
    if upper and (min(partial[y, x], full[y, x]) < .85 or
                  max(partial.max()-partial[y, x], full.max()-full[y, x]) > .04):
        return None
    best = float(score[y, x])
    if best < .85 or min(x, y) == 0 or max(x, y) == 2*d:
        return None
    dx, dy = int(x-d), int(y-d)
    # Check each end individually at that same shift, without any wraparound.
    shifted = np.roll(b, (-dy, -dx), axis=(0, 1))
    if dx:
        shifted[:, slice(-dx, None) if dx > 0 else slice(None, -dx)] = 0
    if dy:
        shifted[slice(-dy, None) if dy > 0 else slice(None, -dy)] = 0
    ends = []
    for band in (top, bottom):
        candidate = shifted[band]
        target = a[band]
        norm = np.sqrt((abs(candidate)**2).sum() * power[band].sum())
        if norm < 1e-9 or (abs(candidate)**2).sum() < .10*energy:
            return None
        ends.append(float((candidate*target.conj()).real.sum()/norm))
    if min(ends) < .85:
        return None

    def delta(lo, hi):
        return .5*(hi-lo)/max(2*best-lo-hi, 1e-9)

    offset = [dx+delta(score[y, x-1], score[y, x+1]), dy+delta(score[y-1, x], score[y+1, x])]
    score[max(0, y-4):y+5, max(0, x-4):x+5] = 0
    gap = best-float(score.max())
    if gap < .05:
        return None
    result = dict(relative_xy_px=list(map(float, offset)), score=best, end_scores=ends, gap=gap)
    if upper:
        result.update(upper_score=float(partial[y, x]), companion_score=float(full[y, x]))
    return result


def _weak_side(row):
    if row["reason"] != "missing_side":
        return None
    for weak, good in (("left", "right"), ("right", "left")):
        if (row[weak]["reason"] == "weak_or_clipped_peak" and row[good]["reason"] == "matched"
                and row[weak]["score"] < .85):
            return weak
    return None


def _recover(rows, crops, windows, i, weak, *, anchors=None, upper=False, smooth_reference=None):
    good = "right" if weak == "left" else "left"
    box, sign = (windows[0], 1) if weak == "left" else (windows[1], -1)
    other_box = windows[1] if sign == 1 else windows[0]
    direct = rows[i][good]["offset_xy_px"]
    other = direct
    smooth = smooth_reference is not None

    def arc(im, visible=False):
        return _arc(im, other_box if visible else box, -sign if visible else sign,
                    soft_edges=True, limit_gradient=True, smooth=smooth)

    current = arc(crops[i])
    visible = arc(crops[i], True) if upper else None
    if smooth:
        # Check the complete side against the same original reference as
        # the primary reading, not against an interpolated anchor.
        check = _correlate(arc(smooth_reference, True), visible)
        other = check["offset_xy_px"]
        if other is None or np.max(abs(np.subtract(other, direct))) > 1:
            return dict(reason="visible_side_conflict", check=check)
    estimates, matches = [], []
    for j in anchors or (i-1, i+1):
        anchor = arc(crops[j])
        companion = (arc(crops[j], True), visible) if upper else None
        match = _ends(anchor, current, companion=companion)
        if match is None:
            return dict(reason="weak_ends", anchor=j)
        origin = rows[j] if upper else rows[j][weak]
        pos = np.add(origin["offset_xy_px"], match["relative_xy_px"])
        estimates.append(pos)
        matches.append(dict(anchor=j, absolute_xy_px=pos.tolist(), **match))
    if (np.max(abs(estimates[0]-estimates[1])) > 1
            or np.max(abs(np.subtract(estimates, other))) > (1 if upper else 2)):
        return dict(reason="inconsistent_ends", matches=matches)
    position = np.mean(estimates, axis=0)
    return dict(reason="recovered", matches=matches, weak_side=weak,
                offset_xy_px=((position+other)/2).tolist(),
                disagreement_px=float(np.max(abs(position-other))),
                **{weak: dict(offset_xy_px=position.tolist()), good: dict(offset_xy_px=other)})


def _bracket(rows, times, crops, i, limit):
    """Skip only consecutive weak peaks. Every member needs two original anchors."""
    left, right = i-1, i+1
    while left >= 0 and i-left <= limit and _weak_side(rows[left]):
        left -= 1
    while right < len(rows) and right-i <= limit and _weak_side(rows[right]):
        right += 1
    if (left < 0 or right >= len(rows) or right-left-1 > limit
            or any(rows[j]["reason"] != "paired" for j in (left, right))
            or any(crops[j] is None for j in range(left, right+1))
            or max(times[right-1]-times[left], times[right]-times[left+1]) > 750_000_000):
        return None
    return left, right


def _neighbors(rows, times, crops, i, anchors, limit):
    """Only contiguous, originally paired observations on each bank of the gap."""
    banks = []
    for start, step in zip(anchors, (-1, 1)):
        bank = []
        for n in range(limit):
            j = start + n*step
            if (not 0 <= j < len(rows) or crops[j] is None or rows[j]["reason"] != "paired"
                    or abs(times[j]-times[i]) > 750_000_000):
                break
            bank.append(j)
        banks.append(bank)
    return banks


def _adaptive(rows, crops, windows, i, weak, banks, reference):
    """Choose by local agreement only, before any trajectory is summarized."""
    good = "right" if weak == "left" else "left"
    sign = 1 if weak == "left" else -1
    direct = np.asarray(rows[i][good]["offset_xy_px"])
    options = []
    evidence = []
    for smooth in (False, True):
        def arc(im, side):
            return _arc(im, windows[0 if side == 1 else 1], side, soft_edges=True,
                        limit_gradient=True, smooth=smooth)

        current, visible = arc(crops[i], sign), arc(crops[i], -sign)
        reading = dict(smooth=smooth, matches=[])
        evidence.append(reading)
        if smooth:
            check = _correlate(arc(reference, -sign), visible)["offset_xy_px"]
            reading["visible_check_xy_px"] = check
            if check is None or np.max(abs(check-direct)) > 1:
                continue
        valid = []
        for bank in banks:
            found = []
            for j in bank:
                match = _ends(arc(crops[j], sign), current, companion=(arc(crops[j], -sign), visible))
                if match is None:
                    continue
                pos = np.add(rows[j]["offset_xy_px"], match["relative_xy_px"])
                error = float(np.max(abs(pos-direct)))
                item = dict(anchor=j, absolute_xy_px=pos.tolist(), error_px=error, **match)
                reading["matches"].append(item)
                if error <= 1:
                    found.append((pos, item))
            valid.append(found)
        for left, a in valid[0]:
            for right, b in valid[1]:
                spread = float(np.max(abs(left-right)))
                if spread > 1:
                    continue
                support = min(min(*m["end_scores"], m["companion_score"], m["upper_score"])
                              for m in (a, b))
                # A distant observation can agree precisely with a biased visible
                # side. Keep a supported local pair at the original scale first.
                rank = (b["anchor"]-a["anchor"], smooth,
                        max(spread, a["error_px"], b["error_px"]), -support)
                options.append((rank, (left+right)/2, [a, b]))
    audit = dict(method="adaptive_upper", banks=banks, evidence=evidence, pairs=len(options))
    if not options:
        return dict(reason="no_supported_pair", **audit)
    if np.max(np.ptp([o[1] for o in options], axis=0)) > 1:
        return dict(reason="conflicting_pairs", **audit)
    rank, position, matches = min(options, key=lambda o: o[0])
    # Keep the primary measurement of the complete side at its original scale.
    return dict(reason="recovered", matches=matches, weak_side=weak, smooth=rank[1],
                offset_xy_px=((position+direct)/2).tolist(),
                disagreement_px=float(np.max(abs(position-direct))),
                **{weak: dict(offset_xy_px=position.tolist()), good: dict(offset_xy_px=direct.tolist())},
                **audit)


def temporal_rims(rows, times_ns, crops, windows, *, partial_runs=False, smooth_reference=None,
                  anchor_limit=0):
    """One task, same registered shelf and reference. No chaining across gaps."""
    if smooth_reference is not None and not partial_runs:
        raise ValueError("smoothed comparison requires partial runs")
    if type(partial_runs) is not bool:
        raise ValueError("partial_runs must be boolean")
    if (type(anchor_limit) is not int or anchor_limit not in (0, 1, 2)
            or (anchor_limit and smooth_reference is None)):
        raise ValueError("anchor limit must be 0 or 1/2 with a smoothing reference")
    original = summarize_rims(rows, times_ns)
    if len(crops) != len(rows):
        raise ValueError("need one crop slot per observation")
    fused = list(rows)
    attempts = []
    for i, row in enumerate(rows):
        weak = _weak_side(row)
        if weak is None:
            continue
        anchors = _bracket(rows, times_ns, crops, i, 3 if partial_runs else 1)
        if anchors is None or windows is None:
            result = dict(reason="not_bracketed")
        else:
            result = _recover(rows, crops, windows, i, weak, anchors=anchors)
            if partial_runs:
                # Never search for a more favorable result after a conflict.
                if result["reason"] == "weak_ends" and anchor_limit:
                    banks = _neighbors(rows, times_ns, crops, i, anchors, anchor_limit)
                    result = _adaptive(rows, crops, windows, i, weak, banks, smooth_reference)
                elif result["reason"] == "weak_ends":
                    result = _recover(rows, crops, windows, i, weak, anchors=anchors, upper=True,
                                      smooth_reference=smooth_reference)
                    result["method"] = "upper" if smooth_reference is None else "smooth_upper"
                else:
                    result["method"] = "ends"
            if result["reason"] == "recovered":
                fused[i] = result
        attempts.append(dict(index=i, **result))

    summary = summarize_rims(fused, times_ns)
    recovered = summary["paired"]-original["paired"]
    # Evidence of a slide can survive an occlusion. A recovered or absent
    # sample never establishes that the object stayed still throughout it.
    status = summary["status"]
    reason = "direct" if not recovered else "measured_with_neighbors"
    if summary["paired"] != len(rows):
        reason = "unresolved_samples"
    elif status == "consistent_2d":
        # A shared drift can be smaller than the two-pixel side tolerance.
        # Use a conservative veto even for a coherent fraction of a pixel.
        # It withholds consistency without asserting measurable motion.
        sides = np.array([[r[k]["offset_xy_px"] for k in ("left", "right")] for r in fused])
        common = sides.min(axis=1).max(axis=0) - sides.max(axis=1).min(axis=0)
        if recovered or max(summary["paired_span_xy_px"]) >= 1 or common.max() >= .25:
            status = "unknown"
            reason = "partial_visibility" if recovered else "small_displacement"
        elif smooth_reference is not None and np.max(summary["side_spans_xy_px"]) >= 1:
            # Opposing errors can cancel in the mean and conceal a small slide.
            # Apply the same span bound to each arc in the shadow review only.
            status, reason = "unknown", "individual_arc_drift"
    return dict(status=status, reason=reason, direct=original["paired"], recovered=recovered,
                unresolved=len(rows)-summary["paired"], attempts=attempts,
                direct_status=original["status"])
