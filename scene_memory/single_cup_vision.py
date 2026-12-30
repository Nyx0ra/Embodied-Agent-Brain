"""Local pixel proposals for a bound single cup or reviewed destination.

Inputs are a prepared 619 view and a trusted, frame-specific region. Optional
segmentation is a boolean [480, 640] mask in that view. No identity inference,
operator annotation, hardware I/O, motion authorization or depth interpolation.
"""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage

from .action_evidence import _id, review_fault
from .dexhand_camera import CameraError, dexhand_pair_advanced, parse_dexhand_info
from .fixed_pixel import _depth, _interior
from .g1config_dexhand import _CLOSED, _observation
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


def _region(view, action, region, now, *, candidate=False):
    capture, obs = view["capture"], view["observation"]
    _require(action in ("grasp", "place"), "unsupported_pixel_action")
    scope = dict(run_id=capture["run_id"], task_id=capture["task_id"],
                 observation_id=obs["observation_id"], scene_version=obs["scene_version"],
                 call_id="pixel-proposal")
    data, objects = _observation(scope, obs, capture, view["jpeg"], now)
    noun = "cup" if action == "grasp" else "table"
    _require(_external(region) and _matches(
        region, noun=noun, bound=not candidate, fully_visible=True, conflicts=[],
        image_sha256=capture["sha256"], depth_sha256=capture["depth_sha256"],
        web_frame_id=capture["web_frame_id"])
        and _id(region["instance_id"]) and _id(region["slot_id"])
        and all(k not in region or _matches(region, **{k: data[k]}) for k in (
            "camera_session", "source_id", "frame_id", "observation_call_id", "scene_version", "run_id", "task_id")),
        "different_or_unbound_region")
    if "associated_from" in region and not candidate:
        _require(_matches(region, identity_verified=True) and _id(region.get("identity_review_ref")),
                 "independent_same_cup_review_required")
    _require(not data.get("screen_conflicts")
             and not any(region.get(k) for k in ("clipped", "occluded", "competing_ids", "in_use",
                                                  "estimated_depth", "estimated_object", "occupied"))
             and (candidate or region.get("identity_verified", True) is True)
             and region.get("source_kind") not in ("manual_reference", "model_observation")
             and region.get("visible", True) is True, "conflicting_region")
    box = region["bbox_xyxy"]
    _require(isinstance(box, list) and len(box) == 4 and all(type(i) is int for i in box)
             and _interior(box) and min(box[2]-box[0], box[3]-box[1]) >= 12, "invalid_pixel_region")
    for oid, obj in objects.items():
        if obj["noun"] == "table":
            continue
        if action == "grasp" and obj["noun"] in ("cup", "bowl"):
            _require(obj["noun"] == "cup" and oid == region.get("object_id")
                     and obj.get("bbox_xyxy") == box and obj.get("visible", True) is True
                     and not any(obj.get(k) for k in ("clipped", "occluded", "competing_ids", "in_use"))
                     and obj.get("instance_id", region["instance_id"]) == region["instance_id"],
                     "conflicting_container")
            continue
        left, top, right, bottom = obj["bbox_xyxy"]
        _require(right <= box[0] or left >= box[2] or bottom <= box[1] or top >= box[3],
                 "occupied_pixel_region")
    return box


def _arrays(view):
    capture, raw = view["capture"], view["depth"]
    header = capture["dexhand"]
    _require(type(raw) is bytes and len(raw) == header["png"] and raw[24:26] == b"\x10\x00"
             and sha256(raw).hexdigest() == capture["depth_sha256"], "invalid_paired_depth")
    with Image.open(BytesIO(raw), formats=["PNG"]) as depth:
        _require(depth.size == (640, 480) and depth.n_frames == 1, "invalid_paired_depth")
        z = np.asarray(depth, dtype=float) * header["meta"]["depth_units_m_per_count"]
    with Image.open(BytesIO(view["jpeg"]), formats=["JPEG"]) as image:
        _require(image.size == (640, 480) and image.mode == "RGB", "invalid_rgb_image")
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    return rgb, z


def _valid(z):
    # Match the native camera's float32 cutoffs as well as direct metric Z.
    return (z > .18) & (z < 1.1) & (z.astype(np.float32) > .18) & (z.astype(np.float32) < 1.1)


def _surface(rgb, z, box, mask):
    left, top, right, bottom = box
    depth, colors = z[top:bottom, left:right], rgb[top:bottom, left:right]
    good = _valid(depth)
    if mask is None:
        # An ROI alone must have one foreground separated from the nearby
        # background in colour and measured depth. Compare on the same row.
        _require(8 <= left and right <= 632, "insufficient_background")
        sides = np.r_[left-8:left, right:right+8]
        flank = z[top:bottom, sides]
        _require(_valid(flank).mean() >= .8, "insufficient_background")
        contrast = abs(colors - np.median(rgb[top:bottom, sides], axis=1, keepdims=True)).max(axis=2)
        mask = ((contrast >= 24) & (depth < np.median(flank, axis=1, keepdims=True) - .02)
                & (_valid(flank).sum(1, keepdims=True) >= 12) & good)
    else:
        _require((mask & good).sum() >= .6 * mask.sum(), "insufficient_target_depth")
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    _require(len(sizes) and sizes.max() >= max(49, .08 * mask.size)
             and np.count_nonzero(sizes >= max(12, .05 * sizes.max())) == 1, "ambiguous_target_surface")
    return labels == 1 + sizes.argmax()


def _grasp(rgb, z, box, mask):
    left, top, right, bottom = box
    depth, colors = z[top:bottom, left:right], rgb[top:bottom, left:right]
    target = _surface(rgb, z, box, mask)
    # Prefer measured interior pixels, avoiding the rim, holes and depth jumps.
    stable = target & _valid(depth) & ((ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)) < .015)
    span = ndimage.distance_transform_cdt(np.pad(stable, 1), metric="chessboard")[1:-1, 1:-1]
    _require(span.max() >= 4, "unstable_target_depth")
    ys, xs = np.nonzero(span == span.max())
    i = np.argmin((2*ys - len(depth))**2 + (2*xs - depth.shape[1])**2)
    x, y = int(xs[i]), int(ys[i])
    _require(np.ptp(colors[y-3:y+4, x-3:x+4], axis=(0, 1)).max() <= 60, "unstable_target_surface")
    return x + left, y + top


def _place(rgb, z, box, mask, region):
    size = region.get("footprint_px")
    _require(region.get("clear_support") is True and type(size) is int and size > 0,
             "reviewed_empty_footprint_required")
    # Never shift a slot to escape an obstacle. Check the entire projected
    # footprint plus a small border and at least the 29x29 native support patch.
    left, top, right, bottom = box
    x, y = (left+right)//2, (top+bottom)//2
    r = max(14, (size+1)//2 + 3)
    _require(2*r+1 <= min(right-left, bottom-top), "insufficient_slot_clearance")
    if mask is not None:
        _require(mask[y-top-r:y-top+r+1, x-left-r:x-left+r+1].all(), "occupied_support")
    crop = np.s_[y-r:y+r+1, x-r:x+r+1]
    patch = z[crop]
    valid = _valid(patch)
    _require(valid.mean() >= .97 and valid[r-2:r+3, r-2:r+3].all()
             and not ndimage.minimum_filter((~valid).astype(np.uint8), 3).any(),
             "insufficient_measured_support")
    # Inverse Z is affine on a projected plane. Use it as a veto, never
    # as a substitute for missing depth or as a world-level horizon check.
    v, u = np.nonzero(valid)
    a = np.column_stack((u-r, v-r, np.ones_like(u)))
    measured = patch[valid]
    fit = np.linalg.lstsq(a, 1. / measured, rcond=None)[0]
    inverse = a @ fit
    _require(np.all(inverse > 0) and np.max(np.abs(1./inverse - measured)) <= .008,
             "uneven_or_occupied_support")
    # A container's interior may also appear locally flat. Check continuity
    # with a broad strip of directly measured desktop on *each* side.
    for sign in (-1, 1):
        offsets = np.arange(r + 8, max(80, 2*r + 8))
        cols = x + sign * offsets
        inside = (cols >= 0) & (cols < z.shape[1])
        _require(inside.sum() >= 24, "insufficient_support_flanks")
        rows = np.arange(-12, 13)[:, None]
        flank = z[y + rows, cols[inside]]
        expected = fit[0] * sign * offsets[inside] + fit[1] * rows + fit[2]
        same = _valid(flank) & (abs(1. - flank * expected) <= .012 * expected)
        _require(same.mean() >= .80, "disconnected_table_support")
    colors = rgb[crop]
    _require(np.max(abs(colors - np.median(colors, axis=(0, 1)))) <= 55, "support_color_conflict")
    return x, y


def _local_mask(mask, box):
    if mask is None:
        return None
    left, top, right, bottom = box
    _require(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (480, 640),
             "invalid_registered_mask")
    local = mask[top:bottom, left:right]
    _require(local.sum() == mask.sum(), "mask_outside_region")
    return local


def _checked_time(capture, start, now_s):
    end = now_s() if callable(now_s) else now_s
    _require(end >= start >= capture["dexhand"]["stamp"] + capture["producer_age_s"] - 1e-8,
             "regressed_review_clock")
    return parse_dexhand_info(capture["dexhand"], now=end)


def _pause(exc):
    if isinstance(exc, CameraError):
        return dict(_CLOSED, decision="pause", reason=exc.code)
    if type(exc) is ValueError and str(exc).isascii() and str(exc).isidentifier() and len(str(exc)) <= 80:
        return dict(_CLOSED, decision="pause", reason=str(exc))
    return dict(_CLOSED, decision="pause", reason="invalid_pixel_inputs", **review_fault(exc))


_INVALID = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError, np.linalg.LinAlgError)


def compare_recorded_click(view, event):
    """Same-box geometry diagnostic after cutoff. No object, identity or actuator inference."""
    from .fixed_pixel import _check_mark
    from .fixed_trial import _check_live_click

    try:
        mark = event["selection"]
        _require(_matches(mark, noun="cup", action="grasp", source="operator_visual_review"),
                 "recorded_cup_grasp_required")
        _check_live_click(view, event)
        _check_mark(view, event["request"], event["operator"], mark)
        # Reconstruct only the input at the human click. No new freshness claim.
        capture, obs = view["capture"], view["observation"]
        _observation(dict(mark, call_id="pixel-comparison"), obs, capture, view["jpeg"],
                     event["live_click"]["clicked_s"])
        x, y = _grasp(*_arrays(view), mark["bbox_xyxy"], None)
        return dict(_CLOSED, decision="comparison_only", image_sha256=mark["image_sha256"],
                    depth_sha256=mark["depth_sha256"], review_ref=mark["review_ref"],
                    delta_xy_px=[x - mark["x"], y - mark["y"]], depth_m=_depth(view, x, y))
    except _INVALID as exc:
        return _pause(exc)


def propose_pixel(view, *, action, region, now_s, mask=None):
    """Return a no-send proposal or pause. now_s is the producer clock or a replay instant.

    The region is bound to the current pair, not a box from an earlier scene.
    footprint_px is the measured projected maximum diameter at the destination.
    A fresh frame at proposal time never establishes freshness at dispatch.
    """
    try:
        start = now_s() if callable(now_s) else now_s
        box = _region(view, action, region, start)
        mask = _local_mask(mask, box)
        rgb, z = _arrays(view)
        if action == "grasp":
            x, y = _grasp(rgb, z, box, mask)
        else:
            x, y = _place(rgb, z, box, mask, region)
            _depth(view, x, y, support=True)
        depth = _depth(view, x, y)
        current = _checked_time(view["capture"], start, now_s)
        return dict(_CLOSED, decision="proposal", reason="local_pixel_review_only", action=action,
                    noun=region["noun"], x=x, y=y, bbox_xyxy=list(box), frame=current["web_frame_id"],
                    depth_m=depth, producer_age_s=current["producer_age_s"],
                    observation_id=view["observation"]["observation_id"],
                    **{k: region[k] for k in ("instance_id", "slot_id", "image_sha256", "depth_sha256")})
    except _INVALID as exc:
        return _pause(exc)


def _shift(before, latest, box, mask):
    """Local translation only. Veto a second similar component or changed silhouette."""
    rgb, z = before
    new_rgb, new_z = latest
    left, top, right, bottom = box
    pad = min(24, (right-left)//3, (bottom-top)//3)
    _require(min(left, top, 640-right, 480-bottom) > pad, "clipped_search_window")
    target = _surface(rgb, z, box, _local_mask(mask, box))
    y, x = np.nonzero(target)
    y, x = y+top, x+left
    color = np.median(rgb[y, x], axis=0)
    depth = np.median(z[y, x])
    area = np.s_[top-pad:bottom+pad, left-pad:right+pad]
    similar = (abs(new_rgb[area] - color).max(axis=2) <= 35) & (abs(new_z[area] - depth) <= .045)
    labels, _ = ndimage.label(similar & _valid(new_z[area]), structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    _require(len(sizes) and .8*len(x) <= sizes.max() <= 1.2*len(x)
             and np.count_nonzero(sizes >= max(12, .05*len(x))) == 1, "local_match_not_unique")
    v, u = np.nonzero(labels == 1 + sizes.argmax())
    _require(min(v.min(), u.min(), labels.shape[0]-1-v.max(), labels.shape[1]-1-u.max()) > 0,
             "clipped_local_match")
    dx = round(float(left-pad + u.mean() - x.mean()))
    dy = round(float(top-pad + v.mean() - y.mean()))
    _require(max(abs(dx), abs(dy)) <= pad and np.ptp(u) <= right-left and np.ptp(v) <= bottom-top,
             "local_match_outside_window")
    _require(u.min() >= pad + dx and u.max() < pad + dx + right-left
             and v.min() >= pad + dy and v.max() < pad + dy + bottom-top, "clipped_local_match")
    moved = new_z[y+dy, x+dx]
    consistent = (_valid(moved) & (abs(moved - z[y, x]) <= .015)
                  & (abs(new_rgb[y+dy, x+dx] - rgb[y, x]).max(axis=1) <= 35))
    _require(consistent.mean() >= .90, "local_appearance_or_depth_changed")
    return [left+dx, top+dy, right+dx, bottom+dy]


def associate_cup(previous, view, *, region, now_s, mask=None):
    """Propose one current ROI from a previously bound cup, never its physical identity."""
    try:
        start = now_s() if callable(now_s) else now_s
        old, current = previous["capture"], view["capture"]
        first, last = old["dexhand"], current["dexhand"]
        box = _region(previous, "grasp", region, first["stamp"] + old["producer_age_s"])
        parse_dexhand_info(last, now=start)
        _require(dexhand_pair_advanced(first, last) and last["stamp"] - first["stamp"] <= .5
                 and all(first["meta"].get(k) == last["meta"].get(k)
                         for k in ("depth_units_m_per_count", "intrinsics"))
                 and all(first["meta"]["depth"][k] < last["meta"]["depth"][k]
                         for k in ("frame_number", "timestamp_ms"))
                 and all(old.get(k) == current.get(k) for k in ("run_id", "task_id", "after_call_id", "map_version"))
                 and old["sha256"] != current["sha256"], "unlinked_adjacent_frames")
        latest = _arrays(view)
        shifted = _shift(_arrays(previous), latest, box, mask)
        candidate = dict(instance_id=region["instance_id"], slot_id=region["slot_id"], noun="cup",
                         bound=False, identity_verified=False, bbox_xyxy=shifted, fully_visible=True,
                         conflicts=[], image_sha256=current["sha256"], depth_sha256=current["depth_sha256"],
                         web_frame_id=current["web_frame_id"], associated_from=digest(region),
                         camera_session=current["session"], frame_id=current["frame_id"],
                         observation_call_id=current["observation_call_id"],
                         **{k: region[k] for k in ("table_ref", "observation_sha256") if k in region})
        _region(view, "grasp", candidate, start, candidate=True)
        _grasp(*latest, shifted, None)
        _checked_time(current, start, now_s)
        return dict(_CLOSED, decision="candidate", reason="independent_same_cup_review_required",
                    identity_verified=False, region=candidate, association_sha256=digest(candidate))
    except _INVALID as exc:
        return _pause(exc)


def confirm_cup(candidate, review):
    """Return a region only after independent same-object review. Recheck freshness at use."""
    _require(_matches(candidate, decision="candidate", identity_verified=False, **_CLOSED),
             "missing_local_candidate")
    region = candidate.get("region")
    _require(_matches(region, bound=False, identity_verified=False, noun="cup")
             and candidate.get("association_sha256") == digest(region)
             and _external(review) and _matches(review, instance_id=region["instance_id"],
                     association_sha256=digest(region), independent_of_executor=True, same_instance=True)
             and review.get("source_kind") not in ("executor", "model_observation")
             and all(k not in review or review[k] == region.get(k) for k in ("table_ref", "observation_sha256"))
             and _id(review.get("review_ref")), "independent_same_cup_review_required")
    return dict(region, bound=True, identity_verified=True, identity_review_ref=review["review_ref"],
                direction_verified=review.get("direction_verified") is True)
