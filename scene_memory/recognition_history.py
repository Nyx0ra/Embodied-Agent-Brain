"""Read-only diagnostics for fixed-class re-observation. No identity or motion inference."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log

import numpy as np

from .adaptive_observation import recognition_need
from .tabletop_semantics import LABELS, MODEL_SHA, _MARGIN, _PROPOSAL, _decode, _iou, _select


@dataclass(frozen=True)
class Peak:
    score: float
    second: float  # strongest spatially separate query for the same class
    rival: float  # strongest other class on this region
    rival_id: int
    box: tuple


def _peak(logits, boxes, label, reflected):
    scores = 1 / (1 + np.exp(-np.clip(logits[0], -60., 60.)))
    cx, cy, w, h = boxes[0].astype(float).T
    if reflected:
        cx = 1 - cx
    regions = np.clip(np.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], axis=1), 0, 1)
    valid = (regions[:, 2:] > regions[:, :2]).all(axis=1)
    if not valid.any():
        raise ValueError("empty detector geometry")
    q = int(np.argmax(np.where(valid, scores[:, label], -1)))
    best = tuple(map(float, regions[q]))
    same = np.array([_iou(best, region) >= .5 for region in regions])
    second = scores[valid & ~same, label].max(initial=0)
    others = scores[same].max(axis=0)
    others[label] = 0
    return Peak(float(scores[q, label]), float(second), float(others.max()), int(others.argmax()), best)


@dataclass(frozen=True)
class Reading:
    stream: str
    index: int
    image: str
    target: str
    size: tuple
    status: str
    reason: str
    need: str
    peaks: tuple


def reading(stream, index, result, tensors):
    """Bind both raw outputs to the recorded decision before using sub-threshold scores."""
    target = result["target_label"]
    size = (result["width"], result["height"])
    if (not isinstance(stream, str) or not stream.strip() or type(index) is not int or index < 0
            or target not in LABELS or result["model_sha256"] != MODEL_SHA
            or any(type(n) is not int or n <= 0 for n in size)
            or len(tensors) != 2 or len(result["output_sha256"]) != 2):
        raise ValueError("invalid reading")
    rows, peaks = [], []
    for i, (logits, boxes) in enumerate(tensors):
        if sha256(logits.tobytes()+boxes.tobytes()).hexdigest() != result["output_sha256"][i]:
            raise ValueError("detector output mismatch")
        rows.append(_decode(logits, boxes, size, bool(i)))
        peaks.append(_peak(logits, boxes, LABELS[target], bool(i)))
    selected = _select(rows, target, size)
    if any(result[k] != selected[k] for k in ("status", "reason")):
        raise ValueError("decoder disagreement")
    need = recognition_need(dict(scope="semantic_2d_only", **selected))
    return Reading(stream, index, result["image_sha256"], target, size,
                   selected["status"], selected["reason"], need, tuple(peaks))


def _shape(frame):
    a, b = frame.peaks
    x, y, r, d = [(u+v)/2 for u, v in zip(a.box, b.box)]
    return r-x, d-y


def _aligned(previous, current, zoom):
    # Synthetic centre zoom only. Unknown camera motion gets no scale credit.
    def transform(box):
        return tuple(.5 + (v-.5)*zoom for v in box)
    return min(_iou(transform(p.box), q.box) for p, q in zip(previous.peaks, current.peaks))


def _competition(frame):
    # Threshold and margin must be met in the same orientation.
    return any(p.rival >= _PROPOSAL and p.score-p.rival < _MARGIN for p in frame.peaks)


def _stats(frame):
    a, b = frame.peaks
    return dict(floor=min(a.score, b.score), spread=abs(a.score-b.score),
                gap=min(p.score-p.second for p in (a, b)),
                margin=min(p.score-p.rival for p in (a, b)), mirror_iou=_iou(a.box, b.box))


def diagnose(history, zooms=None, *, omit=None):
    """Use only the observed prefix. Zoom ratios are known input transforms, not box labels.

    A testable hypothesis and a one-shot preference are separate. Neither can
    resolve a review, confirm the class or authorize a camera/robot action.
    """
    if not history or omit not in (None, "shape", "competition", "distribution", "memory"):
        raise ValueError("bad diagnostic request")
    if zooms is None:
        zooms = [None]*(len(history)-1)
    if len(zooms) != len(history)-1 or any(
            z is not None and (type(z) not in (int, float) or not isfinite(z) or not 1 <= z <= 16)
            for z in zooms):
        raise ValueError("invalid scale history")
    last = history[-1]
    if (len({f.image for f in history}) != len(history)
            or any((f.stream, f.target, f.size) != (last.stream, last.target, last.size)
                   for f in history)
            or any(a.index >= b.index for a, b in zip(history, history[1:]))):
        raise ValueError("unrelated, repeated or unordered frames")
    stats = _stats(last)
    advice = dict(hypothesis="unknown", preference=None, original_need=last.need,
                  evidence=stats, matched_steps=0, allows_motion=False)
    if last.need not in ("detail", "alternate_view", "coverage"):
        return advice
    # Equal-budget experimental fallback. A miss alone cannot identify an occluder.
    advice.update(preference="enlarge")
    if (last.status == "not_detected" or stats["mirror_iou"] < .5
            or omit == "memory"):
        return advice

    chain = [last]
    for i in reversed(range(max(0, len(history)-4), len(history)-1)):
        old = history[i]
        if (old.need not in ("detail", "alternate_view", "coverage")
                or max(p.score for p in old.peaks) < _PROPOSAL
                or _stats(old)["mirror_iou"] < .5
                or _aligned(old, chain[-1], zooms[i] or 1.) < .5):
            break
        chain.append(old)
    steps = len(chain)-1
    advice["matched_steps"] = steps
    if not steps:
        return advice

    prev = _stats(chain[1])
    w, h = _shape(last)
    u, v = _shape(chain[1])
    growth = zooms[-1] is not None and zooms[-1] > 1 and w*h > u*v
    deformation = abs(log(w/h)-log(u/v))
    change = stats["floor"]-prev["floor"]
    competing = omit != "competition" and _competition(last)
    distorted = omit != "shape" and deformation > log(1.25)
    unstable = change < 0 or (omit != "distribution" and (
        stats["spread"] > _MARGIN or stats["gap"] < _MARGIN))
    stats.update(aspect_log_delta=deformation, area_ratio=w*h/(u*v), floor_delta=change,
                 growth=growth, competing=competing, distorted=distorted, unstable=unstable)
    # One growth with a better score can still be resolution-limited. Require
    # corroboration for a switch, especially with uncalibrated camera motion.
    repeated = (steps >= 2 and growth and (zooms[-2] or 1) > 1
                and max(_stats(f)["floor"] for f in chain[1:]) >= _PROPOSAL)
    stalled = change <= 0 or (repeated and change < _MARGIN)
    if (distorted and unstable and change < 0) or (
            growth and stalled and (competing or distorted or (repeated and unstable))):
        advice.update(hypothesis="visibility_sensitive", preference="change_side")
    elif growth and change > 0 and not (distorted or competing or unstable):
        advice.update(hypothesis="detail_sensitive")
    return advice


def degradation(anchor, current):
    """Diagnostic only: two readings of a fixed view, one previously unique.

    A prior successful image is allowed only in this separate loss-of-signal
    check. It cannot give the search policy another visit or an object ID.
    """
    result = diagnose([anchor, current])
    stats = result["evidence"].copy()
    out = dict(hypothesis="unknown", conservative="unknown", evidence=stats)
    if (anchor.status != "unique" or current.need not in ("detail", "alternate_view", "coverage")
            or stats["mirror_iou"] < .5 or _stats(anchor)["mirror_iou"] < .5):
        return out
    iou = _aligned(anchor, current, 1)
    if iou < .5:
        return out
    w, h = _shape(current)
    u, v = _shape(anchor)
    shape = abs(log(w/h)-log(u/v))
    drop = _stats(anchor)["floor"]-stats["floor"]
    competition = _competition(current)
    symmetric = stats["spread"] < _MARGIN and stats["gap"] >= _MARGIN
    stats.update(anchor_iou=iou, aspect_log_delta=shape, drop=drop,
                 competing=competition, symmetric=symmetric)
    if drop > 0 and shape > log(1.25) and (competition or not symmetric or drop > _MARGIN):
        out["hypothesis"] = "visibility_sensitive"
    elif drop > _MARGIN and iou >= .8 and symmetric and not competition:
        out["hypothesis"] = "detail_sensitive"
    out["conservative"] = out["hypothesis"]
    # Exploratory: the region persists even when the class signal collapses.
    # This is a fixed-view hypothesis only, never a recovered detection.
    collapsed = max(p.score for p in current.peaks) < _PROPOSAL or stats["margin"] < -_MARGIN
    if drop > _MARGIN and iou >= .8 and shape <= log(1.25) and collapsed:
        out["hypothesis"] = "detail_sensitive"
    return out
