"""Conservative corroboration on one existing image. No new exposure or authorization."""
from hashlib import sha256
from io import BytesIO
from itertools import combinations

from PIL import Image

from .bowl_appearance import _box
from .local_recheck import _compatible, mapped, tile
from .tabletop_semantics import MODEL_SHA, _iou, _STRONG


def shifted(rect, size, dx=0, dy=0, scale=1.):
    """Clamp by translation, keeping the requested crop extent wherever possible."""
    if (not _box(rect, *size) or type(dx) is not int or type(dy) is not int
            or type(scale) not in (float, int) or not .5 <= scale <= 2):
        raise ValueError("invalid window")
    x, y, r, d = rect
    w = min(size[0], r-x+2*round((r-x)*(scale-1)/2))
    h = min(size[1], d-y+2*round((d-y)*(scale-1)/2))
    if min(w, h) <= 0:
        raise ValueError("empty crop")
    u = min(max(0, (x+r-w)//2+dx), size[0]-w)
    v = min(max(0, (y+d-h)//2+dy), size[1]-h)
    return u, v, u+w, v+h


def _agree(boxes, minimum=.65):
    return all(_iou(a, b) >= minimum for a, b in combinations(boxes, 2))


def observation(rect, visual, region):
    """Reduce a verified observation. Duplicate regions can support but never initiate."""
    x, y, r, d = rect
    if (visual["width"], visual["height"]) != (r-x, d-y):
        raise ValueError("wrong detector canvas")
    boxes = mapped(visual, rect)
    kind = "unique" if boxes else "inconclusive"
    candidates = visual["candidates"]
    if visual["status"] == "ambiguous":
        pool = [[], []]
        for c in candidates:
            for i, score in enumerate(c["scores"]):
                if score is not None:
                    key = "reflected_box" if i and c["scores"][0] is not None else "bbox_xyxy"
                    box = c[key]
                    if not _box(box, r-x, d-y):
                        raise ValueError("invalid candidate extent")
                    pool[i].append((score, tuple(a+b for a, b in zip(box, (x, y, x, y)))))
        if len(candidates) != visual["candidate_count"] or not _agree([b for v in pool for _, b in v]):
            kind = "competing_regions"
        elif (all(v and max(v)[0] >= _STRONG for v in pool)
              and all(not (c["competing_ids"] or c["clipped"] or c["needs_context"]) for c in candidates)):
            boxes = [max(v)[1] for v in pool]
            kind = "overlap_only"
    if boxes and region is not None and not all(_compatible(b, region) for b in boxes):
        kind = "outside_target"
    if visual["status"] == "not_detected":
        kind = "no_signal"
    return dict(rect=tuple(rect), digest=visual["image_sha256"], kind=kind, boxes=boxes,
                reason=visual["reason"], status=visual["status"])


def decide(votes, *, budget=3, strict=False, stop_empty=True, proposal_only=False):
    """One prefix only. A repeated crop or reflection cannot corroborate itself."""
    if (type(budget) is not int or not 1 <= len(votes) <= budget <= 5
            or len({v["rect"] for v in votes}) != len(votes)
            or len({v["digest"] for v in votes}) != len(votes)):
        raise ValueError("bad budget or duplicate evidence")
    out = dict(status="unknown", boxes=[], calls=len(votes), scope="same_image_only",
               allows_motion=False, allows_3d_object_binding=False)
    if any(v["kind"] in ("outside_target", "competing_regions") for v in votes):
        return dict(out, next="clarify_target", reason="region_conflict")
    strong = [v for v in votes if v["kind"] == "unique"]
    supporters = [v for v in votes if v["kind"] == "overlap_only"]
    if not _agree([box for v in strong+supporters for box in v["boxes"]]):
        return dict(out, next="clarify_target", reason="inconsistent_location")
    if proposal_only and strong:
        # One class match is a lead for review, never a corroborated outcome.
        return dict(out, status="proposal", next="verify_identity", boxes=strong[0]["boxes"],
                    reason="single_window_only")
    if strong and (len(strong) >= 2 or (not strict and supporters)):
        return dict(out, status="candidate", next="verify_identity", boxes=strong[0]["boxes"],
                    reason="two_unique" if len(strong) >= 2 else "unique_with_support")
    if stop_empty and len(votes) >= 2 and all(v["kind"] == "no_signal" for v in votes):
        return dict(out, next="request_new_view", reason="repeated_no_signal")
    if len(votes) < budget:
        return dict(out, next="inspect_same_image", reason="needs_corroboration")
    return dict(out, next="request_new_view", reason="unconfirmed" if strong else "insufficient_signal")


def review_windows(trace, data, rect, inspect, *, budget=3, profile=None, proposal_only=False):
    """Opt-in bounded probe of an existing task-selected region. No history mutations."""
    if (type(proposal_only) is not bool or type(budget) is not int or not 1 <= budget <= 3
            or sha256(data).hexdigest() != trace.digest or not _box(rect, *trace.size)
            or not _box(trace.region, *trace.size)):
        raise ValueError("unbound local review")
    with Image.open(BytesIO(data)) as image:
        if image.size != trace.size:
            raise ValueError("mismatched source size")
    votes = []
    for scale in (1., 1.1, .9):
        box = shifted(rect, trace.size, scale=scale)
        patch = tile(data, box)
        digest = sha256(patch).hexdigest()
        if any(v["digest"] == digest or v["rect"] == box for v in votes):
            continue
        visual = inspect(patch)
        if (visual["image_sha256"] != digest or visual["target_label"] != "bowl"
                or visual["scope"] != "semantic_2d_only" or visual["model_sha256"] != MODEL_SHA
                or (profile is not None and visual["profile_id"] != profile)):
            raise ValueError("mismatched crop output")
        profile = visual["profile_id"]
        votes.append(observation(box, visual, trace.region))
        result = decide(votes, budget=budget, proposal_only=proposal_only)
        if result["next"] != "inspect_same_image":
            break
    else:
        result = decide(votes, budget=len(votes), proposal_only=proposal_only)
    return dict(result, votes=votes, image_sha256=trace.digest, task=trace.target.task,
                stream=trace.target.stream)
