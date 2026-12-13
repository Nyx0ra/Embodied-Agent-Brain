"""One read-only recheck of the current RGB. A crop cannot establish identity or support."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite

import numpy as np
from PIL import Image
from scipy import ndimage

from .bowl_appearance import BowlAppearance, _box, _chroma, _rgb
from .tabletop_semantics import MODEL_SHA, _iou


@dataclass(frozen=True)
class Target:
    task: str
    stream: str
    reference: BowlAppearance | None = None

    def __post_init__(self):
        if not all(isinstance(k, str) and k.strip() for k in (self.task, self.stream)):
            raise ValueError("unbound recheck")


@dataclass(frozen=True)
class Trace:
    target: Target
    seconds: float
    digest: str
    size: tuple
    region: tuple | None


def _finite_time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _union(boxes):
    return tuple(fn(coords) for fn, coords in zip((min, min, max, max), zip(*boxes)))


def _area(box):
    x, y, r, d = box
    return (r-x)*(d-y)


def _compatible(a, b):
    return _iou(a, b) >= .15 and max(_area(a), _area(b)) <= 4*min(_area(a), _area(b))


def _tints(rgb, profile):
    # Run at half resolution on large frames. Regions are proposals only.
    step = 2 if min(rgb.shape[:2]) >= 480 else 1
    pixels = rgb[::step, ::step].astype(np.float32)
    hue, strength = _chroma(pixels)
    ref, _ = _chroma(np.asarray(profile.color_rgb, dtype=np.float32))
    mask = ((hue @ ref > .87) & (strength >= 30) & (pixels.max(-1) > 110))
    labels, _ = ndimage.label(ndimage.binary_closing(mask, iterations=2))
    regions = []
    for count, (yy, xx) in zip(np.bincount(labels.ravel())[1:], ndimage.find_objects(labels)):
        w, h = xx.stop-xx.start, yy.stop-yy.start
        if (count >= max(16, mask.size*.001) and .42 <= w/h <= 3
                and count >= .35*w*h and min(w, h) >= 5):
            regions.append((int(count), (xx.start*step, yy.start*step, xx.stop*step, yy.stop*step)))
    return sorted(regions, reverse=True)


def _select(rgb, visual, target):
    boxes = [tuple(c["bbox_xyxy"]) for c in visual["candidates"]+visual["weak_proposals"]]
    if target.reference is None:
        if visual["status"] == "ambiguous" or len(boxes) != 1:
            return None, "no_single_region"
        return boxes[0], "semantic"
    regions = _tints(rgb, target.reference)
    if not regions:
        return None, "missing_appearance"
    area, box = regions[0]
    # Keep comparable disjoint matches ambiguous even if one was previously seen.
    if len(regions) > 1 and regions[1][0] >= .65*area:
        return None, "similar_appearances"
    nearby = [b for b in boxes if _compatible(b, box)]
    if nearby:
        return _union([box, max(nearby, key=lambda b: _iou(b, box))]), "corroborated"
    return box, "appearance"


def window(size, region, *, fixed=False, partial=False):
    """Preserve camera aspect. Reserve more context for a partial colour patch."""
    width, height = size
    if not _box(region, width, height):
        raise ValueError("bad proposal")
    x, y, r, d = region
    fraction = max((r-x)/width, (d-y)/height)
    span = .5 if fixed else min(1., max(.25, fraction*(3.5 if partial else 2.5)))
    w, h = round(span*width), round(span*height)
    left = min(width-w, max(0, round((x+r-w)/2)))
    top = min(height-h, max(0, round((y+d-h)/2)))
    return left, top, left+w, top+h


def prepare(target, seconds, data, visual, history=(), *, fixed=False):
    """The caller binds the stream to one task, camera and viewpoint epoch."""
    rgb = _rgb(data)
    digest = sha256(data).hexdigest()
    size = rgb.shape[1], rgb.shape[0]
    if (not _finite_time(seconds) or visual["image_sha256"] != digest
            or visual["model_sha256"] != MODEL_SHA or visual["target_label"] != "bowl"
            or size != (visual["width"], visual["height"])
            or visual["scope"] != "semantic_2d_only"
            or (target.reference and target.reference.reference_sha256 == digest)):
        raise ValueError("mismatched recheck evidence")
    boundary = seconds
    for old in reversed(history):
        if (old.target != target or old.size != size or not _finite_time(old.seconds)
                or old.seconds >= boundary or (old.region is not None and not _box(old.region, *size))):
            raise ValueError("invalid frame history")
        boundary = old.seconds
    if len({digest, *(v.digest for v in history)}) != len(history)+1:
        raise ValueError("duplicate frame")
    region, source = _select(rgb, visual, target)
    trace = Trace(target, seconds, digest, size, region)
    recent = [f.region for f in history[-2:] if seconds-f.seconds <= .75 and f.region]
    if region is None:
        return trace, None, source
    context = region
    if recent:
        if not _compatible(recent[-1], region):
            # Do not follow a sudden jump with an old crop. A subsequent
            # observation must establish the new location independently.
            return trace, None, "location_break"
        if source == "appearance":
            context = _union([region]+[b for b in recent if _compatible(region, b)])
    rect = window(size, context, fixed=fixed, partial=source == "appearance")
    # Keep a stable framing for nearly stationary proposals, but never reuse
    # the old pixels. Recompute the window when context, scale or location shifts.
    if not fixed and recent and source == "corroborated" and _iou(region, recent[-1]) >= .8:
        old_rect = window(size, recent[-1])
        x, y, r, d = old_rect
        if (region[0] > x and region[1] > y and region[2] < r and region[3] < d
                and old_rect != (0, 0, *size)):
            rect = old_rect
            source = "stable_window"
    if rect == (0, 0, *size):
        return trace, None, "already_large"
    return trace, rect, source


def tile(data, rect):
    with Image.open(BytesIO(data)) as image:
        if not _box(rect, *image.size):
            raise ValueError("invalid crop")
        buffer = BytesIO()
        image.crop(rect).save(buffer, format="PNG")
        return buffer.getvalue()


def mapped(visual, rect):
    """Keep both boxes. Even a unique semantic candidate can be the wrong bowl."""
    if visual["status"] != "unique":
        return []
    x, y, r, d = rect
    if (visual["width"], visual["height"]) != (r-x, d-y):
        raise ValueError("wrong crop shape")
    candidate, = visual["candidates"]
    out = []
    for key in ("bbox_xyxy", "reflected_box"):
        box = candidate[key]
        if not _box(box, r-x, d-y):
            raise ValueError("bad detection")
        out.append(tuple(a+b for a, b in zip(box, (x, y, x, y))))
    return out


def review(target, seconds, data, visual, inspect, history=(), *, fixed=False, consensus=False,
           proposal_only=False):
    """One crop by default. Optional corroboration never replaces the original report."""
    if (type(consensus) is not bool or type(proposal_only) is not bool or (consensus and proposal_only)):
        raise ValueError("choose at most one window policy")
    trace, rect, reason = prepare(target, seconds, data, visual, history, fixed=fixed)
    result = dict(image_sha256=trace.digest, rect=rect, reason=reason, status="unknown",
                  scope="local_2d_only", allows_motion=False, allows_3d_object_binding=False)
    if (trace.region and reason != "location_break" and visual["status"] == "unique"
            and all(_compatible(b, trace.region) for b in mapped(visual, (0, 0, *trace.size)))):
        result.update(status="candidate", reason="retain_full", rect=None,
                      boxes=mapped(visual, (0, 0, *trace.size)))
        return trace, result
    if rect is None:
        return trace, result
    if consensus or proposal_only:
        from .window_consensus import review_windows

        detail = review_windows(trace, data, rect, inspect, profile=visual["profile_id"],
                                proposal_only=proposal_only)
        return trace, dict(detail, rect=rect, selection=reason)
    cropped = tile(data, rect)
    detail = inspect(cropped)
    if (detail["image_sha256"] != sha256(cropped).hexdigest()
            or detail["model_sha256"] != MODEL_SHA or detail["target_label"] != "bowl"
            or detail["profile_id"] != visual["profile_id"] or detail["scope"] != "semantic_2d_only"):
        raise ValueError("foreign crop inference")
    boxes = mapped(detail, rect)
    result.update(crop_image_sha256=detail["image_sha256"], outputs=detail["output_sha256"],
                  crop_status=detail["status"], boxes=boxes)
    if boxes and all(_compatible(b, trace.region) for b in boxes):
        result["status"] = "candidate"
    elif boxes:
        result["reason"] = "local_mismatch"
    return trace, result


def review_latest(search, session, target, inspect, *, consensus=False, proposal_only=False):
    """Read one verified task resource, never joining separate navigation visits as a video."""
    from .brain_skills import _task_journal
    from .table_search import SOURCE

    if session.task_id != target.task or search.agent.sessions.get(session.id) is not session:
        raise ValueError("unrelated task")
    # Avoid initializing a new search journal for a read.
    if not any(r.source == SOURCE and r.event_type == "table_review"
               for r in _task_journal(search.memory, session.id, session.task_id)):
        return None
    binding, visits, results = search._history(session)
    if (not results or len(visits) != len(results) or search._invalidated(visits[-1])
            or visits[-1].payload["camera_session"] != target.stream):
        return None
    record = results[-1]
    report = record.payload["report"]
    visual = report.get("visual")
    if (report["verdict"] != "uncertain" or report["target_label"] != "bowl"
            or not report["checks"]["freshness_verified_post_settled"] or not visual
            or visual.get("scope") != "semantic_2d_only"):
        return None
    resource = report["evidence_refs"]["resource_id"]
    if (len(record.resource_refs) != 2 or record.resource_refs[1].id != resource
            or record.payload["frame"]["image_sha256"] != visual["image_sha256"]):
        raise ValueError("wrong task resource")
    data = search.memory.read_resource(resource)
    _, result = review(target, 0., data, visual, inspect, consensus=consensus, proposal_only=proposal_only)
    # Revalidate after CPU work. A new visit or control handover supersedes the result.
    _, now, latest = search._history(session)
    if (now[-1].id != visits[-1].id or latest[-1].id != record.id or search._invalidated(now[-1])):
        return None
    return dict(result, binding_id=binding.id, resource_id=resource, review_id=record.id,
                task_id=session.task_id, reference=target.reference.profile_id if target.reference else None)
