"""02-A sample photo. One pale desk, one white cup with a round blue badge.

The four corners and participant edge are a view calibration. They contain
neither a cup location nor a target label. Only the cup's contact with the
table is projected, never the logo or the rim.
"""
from hashlib import sha256
from io import BytesIO
from math import isfinite

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .single_cup import CLOSED
from .station_frame import validate_rgb_image
from .v6_log import _require, digest


def sample_layout() -> dict:
    """619 reference camera. Clockwise from the far left desk corner."""
    return dict(image_size=[1280, 1707], participant_edge="right",
                corners_xy=[[284, 460], [593, 463], [891, 933], [354, 977]])


def _calibration(layout, size):
    bad = "sample_layout_invalid"
    _require(type(layout) is dict and set(layout) == set(sample_layout())
             and layout["image_size"] == list(size)
             and all(type(v) is int for v in layout["image_size"])
             and layout["participant_edge"] in ("left", "right"), bad)
    points = layout["corners_xy"]
    _require(type(points) is list and len(points) == 4 and all(
        type(p) is list and len(p) == 2 and all(
            type(v) in (float, int) and isfinite(v) and 0 <= v < n
            for v, n in zip(p, size)) for p in points), bad)
    q = np.array(points, float)
    edges = np.roll(q, -1, axis=0) - q
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    _require(np.all(cross > .025 * size[0] * size[1])
             and max(q[:2, 1]) < min(q[2:, 1])
             and q[0, 0] < q[1, 0] and q[3, 0] < q[2, 0], bad)
    # Pixel -> unit tabletop. u across its short edge, v far to near.
    rows = []
    for (x, y), (u, v) in zip(q, ((0, 0), (1, 0), (1, 1), (0, 1))):
        rows.extend(([x, y, 1, 0, 0, 0, -u*x, -u*y],
                     [0, 0, 0, x, y, 1, -v*x, -v*y]))
    h = np.linalg.solve(rows, [0, 0, 1, 0, 1, 1, 0, 1])
    return q, np.append(h, 1).reshape(3, 3)


def _desk_mask(image, q):
    """Reject displaced calibration, poor contrast and substantial clutter."""
    height, width = image.shape[:2]
    span = np.ptp(q[:, 1])
    visible = 0
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        line = a + np.linspace(.08, .92, 40)[:, None] * edge
        x, y = np.rint([line + s * .03 * span * normal for s in (1, -1)]).astype(int).T
        _require(x.min() >= 0 and y.min() >= 0 and x.max() < width and y.max() < height,
                 "sample_edges_clipped")
        inside, outside = image[y, x, 0].T
        visible += np.mean((inside > 185) & (inside - outside > 14)) > .65
    _require(visible >= 3, "sample_edges_mismatch")
    mask = Image.new("1", (width, height))
    inner = q + .07 * (q.mean(axis=0) - q)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in inner], fill=1)
    return np.asarray(mask)


def _cup(image, mask, scale):
    # Require exactly one prominent blue mark. A mark alone is insufficient:
    # also localize the white rim, pale body and dark lower contact arc.
    r, g, b = image.transpose(2, 0, 1)
    blue = mask & (b-r > 34) & (b-g > 12) & (r < 150)
    labels, _ = ndimage.label(blue)
    marks = []
    for k, region in enumerate(ndimage.find_objects(labels), 1):
        area = np.count_nonzero(labels[region] == k)
        if area >= (.018 * scale)**2:
            marks.append((*region, area))
    _require(len(marks) == 1, "sample_mark_ambiguous" if marks else "sample_mark_missing")
    rows, cols, area = marks[0]
    w, h = cols.stop - cols.start, rows.stop - rows.start
    d = (w+h) / 2
    _require(.025 * scale <= d <= .082 * scale and .65 < w/h < 1.55
             and .4 < area/(w*h) < .94, "sample_badge_invalid")
    x, y = cols.start + w/2, rows.start + h/2

    def arc(low, high, upper):
        x0, x1 = round(x-2.2*d), round(x+2.2*d)
        y0, y1 = round(y+low*d), round(y+high*d)
        _require(0 <= x0 < x1 <= r.shape[1] and 0 <= y0 < y1 <= r.shape[0],
                 "sample_cup_clipped")
        patch = image[y0:y1, x0:x1]
        selected = ((patch[..., 0] > 245) & (patch[..., 1] > 240)
                    if upper else patch[..., 0] < 194)
        yy, xx = np.nonzero(selected)
        _require(d*2 < len(xx) < d*d, "sample_cup_arc_missing")
        l, t, right, bottom = xx.min()+x0, yy.min()+y0, xx.max()+x0, yy.max()+y0
        _require(1.6*d < right-l < 3.65*d and abs((l+right)/2-x) < d
                 and (.65 if upper else .15)*d < bottom-t < (2 if upper else 1.35)*d,
                 "sample_cup_arc_invalid")
        return int(l), int(t), int(right), int(bottom)

    rim = arc(-3.2, -.69, True)
    base = arc(.8, 2.65, False)
    body = image[rim[3]:base[1], max(rim[0], base[0]):min(rim[2], base[2])]
    _require(body.size and np.mean(body.min(axis=2) > 176) > .6, "sample_body_unconfirmed")
    box = [min(rim[0], base[0]), rim[1], max(rim[2], base[2])+1, base[3]+1]
    outside = mask.copy()
    outside[box[1]:box[3], box[0]:box[2]] = False
    foreign = outside & ((r < 188) | (b < 147) | (g > 244))
    _require(np.count_nonzero(foreign) < .3*d*d, "sample_table_clutter")
    return box, [(base[0]+base[2])/2, base[3]]


def read_sample(jpeg: bytes, *, layout: dict) -> dict:
    """Classify a sample for review only. Never infer an action permission."""
    result = dict(CLOSED, source="calibrated_sample", table="A", noun="cup", decision="pause")
    try:
        size = validate_rgb_image(jpeg, "image/jpeg")
        result["image_sha256"] = sha256(jpeg).hexdigest()
        q, project = _calibration(layout, size)
        result["layout_sha256"] = digest(layout)
        with Image.open(BytesIO(jpeg)) as frame:
            _require(frame.getexif().get(274, 1) == 1, "sample_orientation_mismatch")
            image = np.asarray(frame, dtype=np.int16)
        box, foot = _cup(image, _desk_mask(image, q), np.ptp(q[:, 1]))
        point = project @ [*foot, 1]
        _require(abs(point[2]) > 1e-8, "sample_projection_invalid")
        u, v = (point[:2]/point[2]).tolist()
        _require(.13 < u < .87 and .06 < v < .94, "sample_cup_near_edge")
        result.update(bbox_xyxy=box, contact_xy=foot, table_uv=[u, v])
        _require(v < .35 or v > .65, "sample_center_or_uncertain")
        left = (v > .65) == (layout["participant_edge"] == "right")
        result.update(decision="candidate", reason="sample_cup_located", side="left" if left else "right")
    except (TypeError, OverflowError, np.linalg.LinAlgError):
        result["reason"] = "sample_layout_invalid"
    except ValueError as exc:
        result["reason"] = str(exc)
    return result
