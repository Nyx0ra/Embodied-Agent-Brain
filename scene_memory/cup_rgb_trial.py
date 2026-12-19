"""Offline RGB observations for the fixed phone/table layout of the 04 trial.

One pink landmark between two clear wood slots. This is a restricted view
reader, never a cup registry, an emptiness check inside a cup, or a skill.
"""
from io import BytesIO

import numpy as np
from PIL import Image

from .cup_memory_trial import FULL, SINGLE, UNKNOWN
from .tabletop_semantics import LABELS, _STRONG, _iou
from .v6_cup_association import propose_pair
from .v6_instance_regions import review_regions


def _stable(item):
    return (not item["clipped"] and not item["needs_context"]
            and "reflected_box" in item and len(item["scores"]) == 2
            and all(s is not None and s >= _STRONG for s in item["scores"]))


def _exposed_wood(pixels):
    # Glare can reverse G/B on warm wood. Require red dominance over both
    # channels and low within-slot contrast, not a particular G/B ordering.
    red, green, blue = pixels.astype(np.int16).transpose(2, 0, 1)
    warm = (red > np.maximum(green, blue)+8) & (red > 60)
    low, high = np.percentile(pixels, [2, 98], axis=(0, 1))
    return bool(np.max(high-low) < 65 and all(
        cell.mean() >= .90 for row in np.array_split(warm, 3)
        for cell in np.array_split(row, 3, axis=1)))


def _slots(rgb, detections, profiles):
    """Read both sides independently. A missing detection cannot certify vacancy."""
    h, w = rgb.shape[:2]
    cup, bowl = detections["cup"], detections["bowl"]
    if (bowl["candidate_count"] != 1 or detections["bottle"]["candidate_count"]
            or cup["candidate_count"] not in (1, 2)):
        return UNKNOWN, "unexpected_inventory"
    anchor = bowl["candidates"][0]
    x, y, r, b = anchor["bbox_xyxy"]
    # A landmark, not a semantic bowl confirmation. Preserve competing labels
    # in the raw review. No bowl contents or pour readiness are inferred.
    if (not _stable(anchor) or not .35*w < (x+r)/2 < .65*w
            or not .25*h < (y+b)/2 < .75*h or not .2*h <= b-y <= .6*h):
        return UNKNOWN, "missing_landmark"
    red, green, blue = rgb[y:b, x:r].astype(np.int16).transpose(2, 0, 1)
    if np.mean((red > 150) & (red-green > 25) & (blue-green > 10)) < .35:
        return UNKNOWN, "not_pink"
    if any(_iou(c["bbox_xyxy"], anchor["bbox_xyxy"]) < .8 for c in cup["weak_proposals"]):
        return UNKNOWN, "unresolved_extra_cup"
    # Two lateral fields of the fixed shot. Both must be present in the image.
    bounds = [(round(.02*w), x), (r, round(.85*w))]
    if any(hi-lo < .8*(b-y) for lo, hi in bounds):
        return UNKNOWN, "cropped_slot"
    result = [None, None]
    for det, region in zip(cup["candidates"], profiles, strict=True):
        if (not _stable(det) or det["competing_ids"] or region["status"] != "candidate"
                or region["color_hint"] not in ("white", "blue")):
            return UNKNOWN, "uncertain_cup"
        left, top, right, bottom = det["bbox_xyxy"]
        side = 0 if right < x else 1
        lo, hi = bounds[side]
        if not (lo <= left < right <= hi and y <= (top+bottom)/2 <= b
                and .35 <= (bottom-top)/(b-y) <= 1.1) or result[side]:
            return UNKNOWN, "invalid_slot"
        result[side] = {"blue": "B", "white": "W"}[region["color_hint"]]
    for side, (lo, hi) in enumerate(bounds):
        if result[side]:
            continue
        # Check for exposed brown tabletop in every third of the vacant
        # region. An obscured or off-colour slot must stay unknown.
        if not _exposed_wood(rgb[y:b, lo:hi]):
            return UNKNOWN, "vacancy_unconfirmed"
        result[side] = "0"
    view = "".join(result)
    return (view, "slot_observation") if view in SINGLE + FULL else (UNKNOWN, "repeated_colour")


def observe(detector, rgb, *, raw_dir=None):
    detections = detector.inspect(rgb, raw_dir=raw_dir)
    frame = {k: detections["cup"][k] for k in ("image_sha256", "width", "height")}
    frame.update(frame_id=frame["image_sha256"], candidates=[
        dict(item, label=label, gaps=[], proposal_index=i, status=detections[label]["status"],
             reason=detections[label]["reason"]) for label in LABELS
        for i, item in enumerate(detections[label]["candidates"])])
    regions = review_regions(frame, rgb)
    pair = propose_pair(regions, rgb)
    with Image.open(BytesIO(rgb)) as image:
        view, reason = _slots(np.asarray(image), detections, pair["candidates"])
    return dict(view=view, reason=reason, detections=detections, pair=pair)


def consensus(samples, thumbnails):
    """Five distinct timestamps in a fixed two-second window, no tie breaking."""
    if len(samples) != 5 or len(thumbnails) != 5 or len({s["index"] for s in samples}) != 5:
        raise ValueError("expected five distinct frames")
    # Avoid treating an ongoing hand movement as an observed departure.
    if np.mean(np.max(np.ptp(np.stack(thumbnails).astype(np.int16), axis=0), axis=2) > 40) > .01:
        return UNKNOWN
    votes = [s["view"] for s in samples if s["view"] != UNKNOWN]
    if len(votes) < 3 or len(set(votes)) != 1 or votes[0] not in SINGLE + FULL:
        return UNKNOWN
    return votes[0]
