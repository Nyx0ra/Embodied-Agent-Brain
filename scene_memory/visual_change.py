"""Bounded visual change evidence for an already selected attempt pair.

All thresholds here are engineering heuristics for comparable, fixed views.
Two RGB frames do not establish physical identity, lift, release or task success.
"""
from hashlib import sha256
from io import BytesIO
from math import hypot, isfinite

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .attempt_images import AttemptPair, _camera
from .station_frame import validate_rgb_image


def _named(value):
    return type(value) is str and bool(value.strip())


def _box(value, width, height):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(x) is not int for x in value)
            or not 0 <= value[0] < value[2] <= width or not 0 <= value[1] < value[3] <= height):
        raise ValueError("invalid half-open pixel box")
    return list(value)


def _pair_scope(pair):
    if not isinstance(pair, AttemptPair):
        raise ValueError("no approved attempt pair")
    a, b = pair.before, pair.terminal
    for frame in (a, b):
        if (not all(map(_named, (frame.session_id, frame.task_id, frame.record_id, frame.call_id,
                                 frame.source, frame.alias, frame.resource.id)))
                or type(frame.recorded_at) not in (int, float) or not isfinite(frame.recorded_at)):
            raise ValueError("invalid journal identity or time")
    same_execution = a.call_id == b.call_id
    if ((a.session_id, a.task_id) != (b.session_id, b.task_id)
            or a.alias == b.alias or a.resource.id == b.resource.id or a.resource.uri == b.resource.uri
            or (same_execution and (a.record_id, a.source, a.recorded_at) != (b.record_id, b.source, b.recorded_at))
            or (not same_execution and (a.record_id == b.record_id or a.recorded_at >= b.recorded_at))):
        raise ValueError("inconsistent attempt or repeated frame")
    camera = _camera(a.resource)
    terminal_role = "after" if same_execution else "post_attempt_observe"
    if (camera is None or camera != _camera(b.resource)
            or a.resource.metadata.get("role", "before") != "before"
            or b.resource.metadata.get("role", terminal_role) != terminal_role):
        raise ValueError("camera, dimensions or image roles differ")
    meta = camera[0]
    return dict(session_id=a.session_id, task_id=a.task_id, execution_call_id=a.call_id,
                camera=meta["camera"], width=meta["width"], height=meta["height"])


def _read(frame, read_resource, size):
    ref = frame.resource
    data = read_resource(ref.id)
    if type(data) is not bytes or ref.uri != "blob:" + sha256(data).hexdigest():
        raise ValueError("original image digest mismatch")
    if validate_rgb_image(data, ref.media_type) != size:
        raise ValueError("original image dimensions differ")
    return data


def _candidate(frame, data, detect, width, height):
    result = detect(data)
    digest = frame.resource.uri[5:]
    if (not isinstance(result, dict) or result.get("image_sha256") != digest
            or type(result.get("width")) is not int or type(result.get("height")) is not int
            or (result["width"], result["height"]) != (width, height) or not _named(result.get("profile_id"))):
        raise ValueError("detector result does not identify this image")
    candidates = result.get("candidates")
    if result.get("status") in ("poor_quality", "not_detected", "ambiguous"):
        raise ValueError("candidate " + result["status"])
    count = result.get("candidate_count", 1)
    if (result.get("status") != "unique" or type(count) is not int or count != 1
            or not isinstance(candidates, list) or len(candidates) != 1):
        raise ValueError("unique candidate unavailable")
    if candidates[0].get("clipped", False) is not False:
        raise ValueError("candidate is clipped")
    box = _box(candidates[0]["bbox_xyxy"], width, height)
    evidence = dict(record_id=frame.record_id, call_id=frame.call_id, resource_id=frame.resource.id,
                    image_sha256=digest, profile_id=result["profile_id"], bbox_xyxy=box)
    if "target_label" in result:
        if not _named(result["target_label"]):
            raise ValueError("invalid semantic label")
        evidence["target_label"] = result["target_label"]
    return evidence


def _luma(data):
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def _background(first, last, boxes):
    """Require distributed matching edges outside both padded candidate boxes.

    Individual tiles may change substantially due to moving arms. Uniform
    tabletop pixels cannot by themselves certify a stationary background.
    """
    height, width = first.shape
    valid = np.ones_like(first, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        margin = max(4, max(x1 - x0, y1 - y0) // 10)
        valid[max(0, y0-margin):y1+margin, max(0, x0-margin):x1+margin] = False
    gradients = [np.stack(np.gradient(gaussian_filter(img, 0.9)), axis=-1) for img in (first, last)]
    textured, stable = 0, []
    for row in range(6):
        for col in range(8):
            area = np.s_[row*height//6:(row+1)*height//6, col*width//8:(col+1)*width//8]
            mask = valid[area]
            if mask.mean() < .70:
                continue
            a, b = (g[area][mask] for g in gradients)
            a -= a.mean(axis=0)
            b -= b.mean(axis=0)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if max(na, nb) < 2 * a.size**.5:
                continue
            textured += 1
            if (min(na, nb) > 0 and (a*b).sum() >= .80 * na * nb
                    and np.abs(first[area][mask] - last[area][mask]).mean() <= 16):
                stable.append((row, col))
    distributed = False
    if len(stable) >= max(6, textured / 4):
        rows, cols = zip(*stable)
        distributed = max(rows) - min(rows) >= 2 and max(cols) - min(cols) >= 3
    return dict(textured_tiles=textured, stable_tiles=len(stable), consistent=distributed)


def _in_region(region, scope, box):
    """Only full containment or complete separation decides the pixel check."""
    if (not isinstance(region, dict) or not _named(region.get("source_ref"))
            or any(type(region.get(k)) is not type(v) or region[k] != v for k, v in scope.items())):
        return None
    try:
        x, y, right, bottom = _box(region.get("bbox_xyxy"), scope["width"], scope["height"])
    except ValueError:
        return None
    x0, y0, x1, y1 = box
    if x <= x0 and y <= y0 and x1 <= right and y1 <= bottom:
        return True
    if x1 <= x or right <= x0 or y1 <= y or bottom <= y0:
        return False
    return None


def review_visual_change(pair, read_resource, detect, *, target_region=None):
    """Review only the 2D displacement of unique same-profile candidates.

    The caller selects the complete journal prefix via select_attempt_pair.
    If supplied, the host's predeclared target_region must bind session_id,
    task_id, execution_call_id, camera, width, height, source_ref and a
    half-open bbox_xyxy. No default region is inferred from the instruction.
    """
    evidence = {}
    result = dict(scope="image_plane_only", status="uncertain", inside_region=None, evidence=evidence)
    try:
        scope = _pair_scope(pair)
        evidence.update(scope)
        size = scope["width"], scope["height"]
        if min(size) < 48:
            raise ValueError("insufficient resolution for background comparison")
        frames = (pair.before, pair.terminal)
        raw = [_read(frame, read_resource, size) for frame in frames]
        for role, frame, data in zip(("before", "terminal"), frames, raw):
            try:
                evidence[role] = _candidate(frame, data, detect, *size)
            except ValueError as error:
                raise ValueError(f"{role} {error}") from error
        if evidence["before"]["profile_id"] != evidence["terminal"]["profile_id"]:
            raise ValueError("detector profiles differ")
        label = evidence["before"].get("target_label")
        if label != evidence["terminal"].get("target_label") or (
                pair.before.source == "execution.unitree.pick_bowl" and label not in (None, "bowl")):
            raise ValueError("semantic target differs from the image pair or skill")
        boxes = [evidence[role]["bbox_xyxy"] for role in ("before", "terminal")]
        first, last = map(_luma, raw)
        background = evidence["background"] = _background(first, last, boxes)
        if not background["consistent"]:
            raise ValueError("background lacks distributed stationary texture")
        (x0, y0, x1, y1), (u0, v0, u1, v1) = boxes
        widths, heights = (x1-x0, u1-u0), (y1-y0, v1-v0)
        if any(min(dims) < 6 or max(dims) > 1.5 * min(dims) for dims in (widths, heights)):
            raise ValueError("candidate sizes are not comparable")
        delta = [(u0+u1-x0-x1)/2, (v0+v1-y0-y1)/2]
        evidence["delta_xy_px"] = delta
        distance, scale = hypot(*delta), max(*widths, *heights)
        if distance >= max(6, .2 * scale):
            diff = np.abs(first - last)
            if any((diff[t:b, l:r] > 24).mean() < .10 for l, t, r, b in boxes):
                raise ValueError("centroid shift lacks local pixel change")
            result.update(status="changed", reason="candidate position changed in the image")
        elif distance <= max(2, .025 * scale):
            result.update(status="unchanged", reason="candidate centers agree within pixel tolerance")
        else:
            raise ValueError("displacement falls between motion and jitter thresholds")
        result["inside_region"] = _in_region(target_region, scope, boxes[1])
        if result["inside_region"] is not None:
            evidence["region_source_ref"] = target_region["source_ref"]
            evidence["region_xyxy"] = list(target_region["bbox_xyxy"])
        return result
    except (ValueError, KeyError, OSError, TypeError, OverflowError, AttributeError) as error:
        return dict(result, status="uncertain", reason=str(error) or "invalid visual evidence", inside_region=None)
