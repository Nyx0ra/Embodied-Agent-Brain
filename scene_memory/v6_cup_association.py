"""Review two candidate silhouettes in a single image and compare two such views.

Exploratory, unitless thresholds describe upright side-by-side objects. They
are neither learned nor calibrated. A colour run is an appearance cue, not an
instance segmentation. Links are never transitive and never certify identity.
"""
from io import BytesIO
from math import hypot

import numpy as np
from PIL import Image

from .action_evidence import _id
from .v6_instance_regions import _box
from .v6_perception import _require, _sha


_SCOPE = "cup_pair_proposal_v1"


def _silhouette(bounds, pixels):
    """Independently test coherent side walls even if the surface is shaded.

    Fit the middle half away from the possible rim and base. Test each
    side against a line through the medians of its two halves. A crowded
    interior can have many strong edges but is weak evidence of a cup.
    """
    x, y, end, bottom = bounds
    w, h = end-x, bottom-y
    if min(w, h) < 12:
        return 0., 0.
    slab = pixels[y+h//4:bottom-h//4]
    contrast = np.max(np.abs(slab[:, 4:] - slab[:, :-4]), axis=2)
    l, r = max(0, x-4), min(contrast.shape[1], end+2)
    interior = contrast[:, x+w//3-2:end-w//3-2]
    fraction = float(np.mean(interior >= 32))
    valid = np.ones(len(slab), dtype=bool)
    rows = np.arange(len(slab))
    half = len(slab)//2
    for edges in (contrast[:, l:x+w//3-2], contrast[:, end-w//3-2:r]):
        peak = edges.argmax(axis=1)
        delta = np.median(peak[half:]) - np.median(peak[:half])
        expected = np.median(peak[:half]) + delta*(rows-(half-1)/2)/(len(slab)/2)
        valid &= (edges.max(axis=1) >= 32) & (np.abs(peak-expected) <= max(2., .05*w))
    return float(valid.mean()), fraction


def _advisory(data, scope):
    _require(data["scope"] == scope and data["execution_authorized"] is False
             and data["physical_result_verified"] is False and data["facts"] == {}
             and _id(data["frame_id"]), "expected advisory frame")


def _profile(channel, bounds, pixels):
    """Measure the longest uninterrupted colour run per scan line of this proposal."""
    left, top, right, bottom = bounds
    w, h = right-left, bottom-top
    lengths = np.zeros(h, dtype=int)
    centers = np.zeros(h)
    sides = np.zeros(h, dtype=int)
    count = 0
    last_y, last_end = -1, 0
    for y, x, end in channel["runs"]:
        _require(all(type(n) is int for n in (y, x, end)) and top <= y < bottom and left <= x < end <= right
                 and (y > last_y or (y == last_y and x >= last_end)), "invalid colour run")
        last_y, last_end = y, end
        count += end-x
        row = y-top
        if end-x <= lengths[row]:
            continue
        lengths[row] = end-x
        centers[row] = ((end+x)*.5-left) / w
        # Check for an actual image boundary across each side of the run.
        sides[row] = 0
        for edge in (x, end):
            if 2 <= edge <= pixels.shape[1]-2:
                sides[row] += np.max(np.abs(pixels[y, edge-2] - pixels[y, edge+1])) >= 12
    _require(count == channel["pixels"] and count > 0, "unlinked colour support")
    broad = lengths >= .35*w
    both = broad & (sides == 2)
    return dict(fill=count/(w*h), broad_rows=float(broad.mean()), bilateral_edges=float(both.mean()),
                centered_rows=float((broad & (abs(centers-.5) <= .25)).mean()),
                aspect=w/h, width_profile=[float(v.mean()/w) if len(v) else 0.
                                          for v in np.array_split(lengths, 4)])


def _candidate(region, pixels):
    h, w = pixels.shape[:2]
    box, hint = region["bbox_xyxy"], region["color_hint"]
    _box(box, w, h)
    left, top, right, bottom = box
    reasons = []
    profile = None
    if hint in ("unknown", "ambiguous"):
        status = "unknown"
        reasons.append("no_distinct_patch")
    else:
        _require(hint in ("blue", "white", "cyan"), "unknown colour vocabulary")
        profile = _profile(region["colors"][hint], box, pixels)
        sides, texture = _silhouette(box, pixels)
        profile.update(side_wall_support=sides, interior_edge_fraction=texture)
        # Require visible sides in several rows, not just a narrow rim or highlight.
        if not .4 <= profile["aspect"] <= 1.4:
            reasons.append("atypical_aspect")
        if profile["fill"] < .20 or profile["centered_rows"] < .35:
            reasons.append("fragmented_body")
        if profile["bilateral_edges"] < .15:
            reasons.append("weak_side_contours")
        profile["patch_only_reasons"] = reasons.copy()
        if sides >= 2/3 and texture <= .15:
            reasons = [reason for reason in reasons if reason == "atypical_aspect"]
        elif texture > .15:
            reasons.append("interior_clutter")
        status = "suspect" if reasons else "candidate"
        if (region["status"] == "poor_quality" or min(right-left, bottom-top) < 12
                or region["eligible_px"] < .5*(right-left)*(bottom-top)
                or min(left, top, w-right, h-bottom) == 0):
            reasons.append("insufficient_visibility")
            status = "unknown"
    return dict(proposal_index=region["proposal_index"], color_hint=hint, status=status,
                bbox_xyxy=list(box), reasons=reasons, profile=profile,
                detector_status=region["status"], detector_reason=region["reason"])


def _pair(white, other):
    x, y, r, b = white["bbox_xyxy"]
    u, v, s, t = other["bbox_xyxy"]
    scale = .5 * ((b-y)+(t-v))
    dx, dy = .5*(u+s-x-r)/scale, .5*(v+t-y-b)/scale
    # Image-plane compatibility only. Neither table membership nor metric
    # distance follows from aligned apparent centres.
    if (max(x, u) < min(r, s) or abs(dy) > .5 or abs(dx) > 4
            or min(b-y, t-v) < .6*max(b-y, t-v)):
        return None
    return dict(white_index=white["proposal_index"], other_index=other["proposal_index"],
                other_hint=other["color_hint"], dx_heights=dx, dy_heights=dy)


def propose_pair(frame_review, rgb: bytes):
    """Return all compatible hypotheses, retaining failed and ambiguous regions."""
    _advisory(frame_review, "archived_cup_pixel_review_v1")
    _require(type(rgb) is bytes and _sha(rgb) == frame_review["image_sha256"], "wrong image digest")
    with Image.open(BytesIO(rgb)) as image:
        _require(image.mode == "RGB" and getattr(image, "n_frames", 1) == 1, "unexpected image")
        pixels = np.asarray(image, dtype=np.int16)
    candidates = [_candidate(region, pixels) for region in frame_review["regions"]]
    indices = [item["proposal_index"] for item in candidates]
    _require(all(type(i) is int and i >= 0 for i in indices) and len(set(indices)) == len(indices),
             "invalid proposal indices")
    eligible = [c for c in candidates if c["status"] == "candidate"]
    pairs = [pair for a in eligible if a["color_hint"] == "white"
             for b in eligible if b["color_hint"] in ("blue", "cyan") and (pair := _pair(a, b))]
    if not pairs:
        status, reason = "unknown", "no_compatible_pair"
    elif len(candidates) != 2:
        status, reason = "ambiguous", "additional_candidates"
    else:
        status, reason = "proposed", "two_compatible_regions"
    return dict(scope=_SCOPE, frame_id=frame_review["frame_id"], image_sha256=frame_review["image_sha256"],
                status=status, reason=reason, candidates=candidates, pairs=pairs,
                physical_identity="unknown", facts={}, execution_authorized=False, physical_result_verified=False)


def compare_pairs(first, second):
    """Compare proposals only within a caller-selected comparable acquisition.

    Relative offsets are measured in apparent mean cup heights. A camera
    change, actual movement or a replacement may be indistinguishable.
    """
    def report(reason, links=None):
        return dict(status="hypothesis" if links else "unknown", reason=reason, links=links or [],
                    frame_ids=[first["frame_id"], second["frame_id"]], physical_identity="unknown",
                    facts={}, execution_authorized=False, physical_result_verified=False)

    for frame in (first, second):
        _advisory(frame, _SCOPE)
    if first["frame_id"] == second["frame_id"] or first["image_sha256"] == second["image_sha256"]:
        return report("repeated_view")
    if any(f["status"] != "proposed" or len(f["pairs"]) != 1 for f in (first, second)):
        return report("unresolved_pair")
    a, b = first["pairs"][0], second["pairs"][0]
    if a["other_hint"] != b["other_hint"]:
        return report("incompatible_hues")
    if (a["dx_heights"]*b["dx_heights"] <= 0
            or hypot(a["dx_heights"]-b["dx_heights"], a["dy_heights"]-b["dy_heights"]) > .5):
        return report("relative_position_change")
    links = []
    for key in ("white_index", "other_index"):
        old, new = [next(c for c in f["candidates"] if c["proposal_index"] == p[key])
                    for f, p in ((first, a), (second, b))]
        left, right = old["profile"], new["profile"]
        delta = float(np.mean(np.abs(np.subtract(left["width_profile"], right["width_profile"]))))
        if not (delta <= .25 and abs(left["aspect"]-right["aspect"]) <= .25):
            return report("incompatible_profiles")
        links.append(dict(first_index=a[key], second_index=b[key],
                          color_hint=old["color_hint"], mean_width_difference=delta))
    return report("appearance_and_layout_consistent", links)


def compare_patches(first, second, rgb_first, rgb_second):
    """Separate diagnostic for a pair whose second silhouette may be weak.

    Compare each interior with BOTH alternatives in both directions. Even
    a unique match is only a review hint. Retain all eight tile errors so
    a local change cannot be hidden in a whole-patch mean.
    """
    def patches(frame, raw):
        _advisory(frame, _SCOPE)
        _require(_sha(raw) == frame["image_sha256"], "wrong image digest")
        with Image.open(BytesIO(raw)) as image:
            result = []
            for c in frame["candidates"]:
                box = c["bbox_xyxy"]
                _box(box, *image.size)
                pixels = np.asarray(image.crop(box).resize((40, 56)), dtype=np.int16)
                result.append(pixels[:, 4:-4].reshape(4, 14, 2, 16, 3))
            return result

    a, b = patches(first, rgb_first), patches(second, rgb_second)
    if (first["status"] != "proposed" or first["frame_id"] == second["frame_id"]
            or first["image_sha256"] == second["image_sha256"] or len(a) != 2 or len(b) != 2
            or any(c["status"] == "unknown" for c in second["candidates"])):
        return []
    errors = np.array([[np.abs(x-y).mean(axis=(1, 3, 4)) for y in b] for x in a])
    scores = errors.mean(axis=(2, 3))
    rows = []
    for i, source in enumerate(first["candidates"]):
        j = int(scores[i].argmin())
        target = second["candidates"][j]
        if (scores[i, j] >= min(scores[1-i, j], scores[i, 1-j])
                or source["color_hint"] != target["color_hint"]):
            continue
        rows.append(dict(first_index=source["proposal_index"], second_index=target["proposal_index"],
                         hint=source["color_hint"], tile_mae=errors[i, j].tolist(),
                         changed_tiles=np.argwhere(errors[i, j] >= 32).tolist()))
    return rows
