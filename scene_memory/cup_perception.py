"""No-send proposals for the fixed 619 B desk and its light cyan demo cup.

The hand and grasp family are a scoped policy for this upright cup profile.
Colour alone neither identifies an instance nor establishes empty contents,
reachability, a stable grasp or permission to act.
"""
from hashlib import sha256

import numpy as np
from PIL import Image
from scipy import ndimage

from .field_camera import validate_dexhand_metadata
from .g1config_dexhand import _CLOSED
from .single_cup_vision import _INVALID, _arrays, _checked_time, _grasp, _pause, _valid
from .v6_log import _require


def _check_pair(view, now_s):
    cap, jpeg = view["capture"], view["jpeg"]
    validate_dexhand_metadata(cap)
    info = cap["dexhand"]
    receipt = info["stamp"] + cap["producer_age_s"]
    _require(type(jpeg) is bytes and len(jpeg) == info["jpg"] and jpeg.endswith(b"\xff\xd9")
             and sha256(jpeg).hexdigest() == cap["sha256"], "invalid_paired_rgb")
    clock = receipt if now_s is None else now_s
    start = clock() if callable(clock) else clock
    _checked_time(cap, start, start)
    return start, clock


def _silhouette(rgb):
    # Independent of Z so a hole does not erase a competing cup. Only inspect
    # the fixed tabletop workspace, excluding the room above the rear edge.
    r, g, b = rgb[195:].transpose(2, 0, 1)
    cyan = (np.minimum(g, b) - r > 30) & (abs(b - g) < 35) & (g > 106) & (r < 158)
    labels, _ = ndimage.label(cyan, np.ones((3, 3)))
    candidates = []
    for label, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        x, y = cols.start, rows.start + 195
        w, h = cols.stop - x, rows.stop - rows.start
        if w < 22 or h < 32 or y + h < 255:
            continue
        mask = labels[rows, cols] == label
        if mask.sum() >= 650 and mask.mean() >= .30:
            candidates.append(([x, y, x + w, y + h], mask))
    _require(candidates, "no_cyan_cup")
    _require(len(candidates) == 1, "competing_cyan_surfaces")
    return candidates[0]


def _check_desk(z, box, held):
    # Reject another raised object regardless of colour. Inverse depth is
    # affine on the desk. Fit on a sparse grid, trim foreground and holes.
    rows, cols = np.mgrid[210:480:5, 12:629:5]
    d = z[rows, cols]
    left, top, right, bottom = box
    inside = ((cols >= left - 5) & (cols <= right + (85 if held else 5))
              & (rows >= top - 5) & (rows <= bottom + 5))
    valid = _valid(d)
    fit = valid & ~inside
    basis = np.stack((cols, rows, np.ones_like(d)), axis=-1)
    for _ in range(3):
        _require(fit.mean() > .65, "insufficient_visible_desk")
        beta = np.linalg.lstsq(basis[fit], 1 / d[fit], rcond=None)[0]
        inverse = basis @ beta
        _require(inverse.min() > 0, "invalid_desk_plane")
        desk = 1 / inverse
        fit = valid & ~inside & (abs(d - desk) <= .025)
    # A close held cup creates a narrow missing-depth shadow on its left.
    # Ignore holes there only. A measured second foreground still conflicts.
    shadow = held & (cols >= left - 45) & (cols < left) & (rows >= top - 5)
    obstacles = (valid & (desk - d > .04)) | (~valid & ~shadow)
    labels, _ = ndimage.label(~inside & obstacles, np.ones((3, 3)))
    _require(np.bincount(labels.ravel())[1:].max(initial=0) < 45, "desk_conflict_or_missing_depth")
    return beta


def _profile(rgb, z, box, mask, held, fx):
    left, top, right, bottom = box
    h, w = mask.shape
    _require(left >= 10 and right <= 630 and top > 195, "clipped_cup")
    _require(.65 < h / w < 1.8, "different_cup_aspect")
    r, g, b = rgb[top:bottom, left:right].transpose(2, 0, 1)
    rim = (r > 140) & (g > 220) & (b > 220)
    # Across the middle of the opening expect two bright arcs separated
    # by a darker interior. A solid bright cyan block is not a rim.
    mid = rim[:, int(.34 * w):int(.67 * w)]
    _require(rim[:int(.8 * w)].any(axis=0).mean() > .72
             and mid[:int(.18 * w)].any(axis=0).mean() > .5
             and mid[int(.2 * w):int(.37 * w)].mean() < .10
             and mid[int(.4 * w):int(.8 * w)].any(axis=0).mean() > .65, "missing_visible_rim")
    if held:
        # A visible open rim and nearby bright finger housing at comparable
        # depth are contextual evidence only. The base can be out of frame.
        _require(bottom == 480 and h / w < 1.5 and mask.mean() >= .50,
                 "different_held_profile")
        area = np.s_[top:bottom, right - w // 3:right + 85]
        finger = (rgb[area].min(axis=2) > 195) & (z[area] > .25) & (z[area] < .48)
        _require(finger.sum() > 300, "no_adjacent_hand_evidence")
    else:
        _require(bottom <= 470 and h / w > 1.15 and mask.mean() >= .67
                 and mask[h // 5:4 * h // 5].mean(axis=1).min() >= .58, "incomplete_cup_body")
    surface = z[top:bottom, left:right][mask]
    valid = _valid(surface)
    _require(valid.mean() >= (.80 if held else .90), "insufficient_cup_depth")
    depth = float(np.median(surface[valid]))
    _require((.30 < depth < .48 if held else .48 <= depth <= .67)
             and .058 < w * depth / fx < .096, "cup_outside_profile")
    plane = _check_desk(z, box, held)
    x, y = _grasp(rgb, z, box, mask)
    if not held:
        _require(.44 <= (y - top) / h < .83 and .22 < (x - left) / w < .78,
                 "missing_side_grasp_surface")
    _require(.05 < 1 / (plane @ [x, y, 1]) - z[y, x] < (.40 if held else .19),
             "surface_not_above_table")
    return x, y


def locate_cup(view, *, held=False, now_s=None):
    """Propose a visible cup surface. held=True never proposes a new grasp.

    With no clock this is replay at recorded receipt only. Pass a workstation
    monotonic callback for age checks before and after the proposal.
    """
    try:
        _require(type(held) is bool, "invalid_held_mode")
        start, clock = _check_pair(view, now_s)
        cap = view["capture"]
        rgb, z = _arrays(view)
        box, mask = _silhouette(rgb)
        fx = cap["dexhand"]["meta"]["intrinsics"]["fx"]
        x, y = _profile(rgb, z, box, mask, held, fx)
        current = _checked_time(cap, start, clock)
        return dict(_CLOSED, decision="candidate", held=held, stable_verified=False,
                    reason="held_surface_only" if held else "upright_cyan_cup",
                    bbox_xyxy=box, x=x, y=y, depth_m=float(z[y, x]), method="side",
                    hand="right", image_sha256=cap["sha256"], depth_sha256=cap["depth_sha256"],
                    frame=current["web_frame_id"], producer_age_s=current["producer_age_s"],
                    recorded_time_only=now_s is None, fully_visible=not held)
    except _INVALID + (SyntaxError, Image.DecompressionBombError) as exc:
        return _pause(exc)
