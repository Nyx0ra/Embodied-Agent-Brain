"""No-send support search for a fixed 619 view, facing the guest.

The host supplies a registered near-side zone, a conservative upper bound
on projected cup diameter and the post-grasp frame. It must separately bind
the grasp, hand, clock, and fresh pair. Camera coordinates alone do not
certify horizontal support in torso coordinates, reach or collision freedom.
"""
import numpy as np
from PIL import Image

from .action_evidence import _id
from .cup_perception import _check_pair
from .fixed_pixel import _depth, _interior
from .g1config_dexhand import _CLOSED
from .single_cup_vision import _INVALID, _arrays, _checked_time, _pause, _place, _valid
from .v6_log import _require


def _centers(zone, r, rgb, z):
    """Rank by proximity to zone centre, preferring the nearer row on ties.

    Screen many centres together. Samples can veto but never establish a
    clear footprint. The full-resolution checks below remain mandatory.
    """
    left, top, right, bottom = zone
    cx, cy = (left + right) // 2, (top + bottom) // 2
    step = max(6, r // 6)
    xs = np.arange(cx - (cx - left) // step * step, right, step)
    ys = np.arange(cy - (cy - top) // step * step, bottom, step)
    xs = xs[(xs - r >= 2) & (xs + r < 638)]
    ys = ys[(ys - r >= 8) & (ys + r < 472)]
    x, y = np.meshgrid(xs, ys)
    x, y = x.ravel(), y.ravel()
    # The fixed camera looks down across the desk. A frontoparallel wall,
    # reversed gradient or strong sideways slant is not a candidate.
    offsets = np.linspace(-r, r, 7).round().astype(int)
    rows = y[:, None, None] + offsets[:, None]
    cols = x[:, None, None] + offsets
    samples = z[rows, cols]
    down = samples[:, 0, 3] - samples[:, -1, 3]
    across = samples[:, 3, 0] - samples[:, 3, -1]
    ok = (_valid(samples).all(axis=(1, 2)) & (down > .02) & (abs(across) < .5 * down)
          & (np.ptp(rgb[rows, cols], axis=(1, 2)).max(axis=1) <= 110))
    x, y, samples = x[ok], y[ok], samples[ok]
    # Same inverse-depth plane model as _place. Reject obvious steps cheaply.
    u, v = np.meshgrid(offsets, offsets)
    basis = np.stack((u.ravel(), v.ravel(), np.ones(u.size)), axis=1)
    measured = samples.reshape(len(x), u.size)
    fit = (1. / measured) @ np.linalg.pinv(basis).T
    predicted = fit @ basis.T
    ok = (abs(1. - measured * predicted) <= .012 * predicted).all(axis=1)
    # _place checks both horizontal flanks. Also veto an edge immediately
    # above/below the footprint, e.g. a nearby drop beyond the front rim.
    for sign in (-1, 1):
        flank = z[y[:, None] + sign * (r + 8), x[:, None] + offsets]
        inverse = fit[:, :1] * offsets + fit[:, 1:2] * sign * (r + 8) + fit[:, 2:]
        ok &= (_valid(flank) & (abs(1. - inverse * flank) <= .012 * inverse)).all(axis=1)
    x, y = x[ok], y[ok]
    order = np.lexsort((x, -y, (x-cx)**2 + (y-cy)**2))
    # Bound full-patch work even on an unusable view. Exhaustion means pause.
    return [(int(x[i]), int(y[i])) for i in order[:32]]


def propose_landing(view, *, zone, footprint_px, hand="right", side="left", now_s=None):
    """Return a measured candidate or pause. zone constrains centres, not boxes.

    Both rectangles use half-open image coordinates. Guest left corresponds
    to camera right only for this facing arrangement. No manual pixel, request,
    plan or receipt participates in the search. Omit now_s for replay only.
    """
    try:
        _require(hand == "right" and side == "left", "unsupported_landing_direction")
        _require(isinstance(zone, (tuple, list)) and len(zone) == 4
                 and all(type(i) is int for i in zone)
                 and 320 <= zone[0] < zone[2] <= 640 and 0 <= zone[1] < zone[3] <= 480,
                 "invalid_landing_zone")
        _require(type(footprint_px) is int and 0 < footprint_px <= 470, "invalid_cup_footprint")
        capture = view["capture"]
        start, clock = _check_pair(view, now_s)
        obs = view.get("observation", {}).get("data", {})
        _require(_id(capture.get("after_call_id")) and not any(
            data.get(k) for data in (view, capture, capture["dexhand"]["meta"], obs)
            for k in ("estimated_depth", "estimated_object", "occluded", "occupied", "screen_conflicts")
        ), "post_grasp_direct_view_required")
        obstacles = [o["bbox_xyxy"] for o in obs.get("objects", {}).values() if o["noun"] != "table"]
        _require(all(len(b) == 4 and all(type(i) is int for i in b)
                     and 0 <= b[0] < b[2] <= 640 and 0 <= b[1] < b[3] <= 480 for b in obstacles),
                 "invalid_obstacle")
        rgb, z = _arrays(view)
        r = max(14, (footprint_px + 1) // 2 + 3)
        for x, y in _centers(zone, r, rgb, z):
            box = [x-r, y-r, x+r+1, y+r+1]
            _require(_interior(box), "clipped_landing_region")
            if any(left < box[2] and top < box[3] and right > box[0] and bottom > box[1]
                   for left, top, right, bottom in obstacles):
                continue
            try:
                # The prefilter only nominates an empty region for full
                # inspection. No operator assertion or binding is emitted.
                _place(rgb, z, box, None, dict(footprint_px=footprint_px, clear_support=True))
            except ValueError:
                continue
            support = _depth(view, x, y, support=True)
            depth = _depth(view, x, y)
            current = _checked_time(capture, start, clock)
            return dict(_CLOSED, decision="candidate", reason="measured_support_candidate",
                        x=x, y=y, bbox_xyxy=box, footprint_px=footprint_px,
                        depth_m=depth, measured_pixels=support["measured_pixels"],
                        image_sha256=capture["sha256"], depth_sha256=capture["depth_sha256"],
                        frame=current["web_frame_id"], web_frame_id=current["web_frame_id"],
                        hand=hand, side=side,
                        producer_age_s=current["producer_age_s"], recorded_time_only=now_s is None,
                        reach_verified=False, collision_free_verified=False)
        raise ValueError("no_clear_measured_landing")
    except _INVALID + (SyntaxError, Image.DecompressionBombError) as exc:
        return _pause(exc)
