"""Independent fixed-view placement review and opt-in moving-view diagnostics.

The host pre-registers the shelf view. A reviewer supplies the same-call grip,
visible support layer, target identity and hand boxes, never the three verdicts.
The detector receives image bytes alone. No inference of depth from a rectangle.
"""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
from primitive_vla.contracts import Domain
from primitive_vla.tools.contracts import ToolResult

from core.structured_output import strict_json
from .brain_skills import _task_journal
from .household_first_chain import _lifecycle, _payload, _text
from .nav_handoff_adapter import verified_blob
from .station_frame import SHELF_MAX_GAP_NS as _MAX_GAP_NS, validate_rgb_image
from .visual_change import _background, _box, _in_region


def _check(valid, reason):
    if not valid:
        raise ValueError(reason)


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def _separate(a, b, margin=0):
    x, y, r, t = a
    u, v, s, w = b
    return r + margin <= u or s + margin <= x or t + margin <= v or w + margin <= y


def _detect(result, digest, width, height):
    _check(result["image_sha256"] == digest and result["target_label"] == "bowl"
           and _text(result["profile_id"]) and result["scope"] == "semantic_2d_only"
           and (result["width"], result["height"]) == (width, height), "foreign bowl detection")
    if result["status"] != "unique":
        return None
    candidate, = result["candidates"]
    _check(type(result["candidate_count"]) is int and result["candidate_count"] == 1
           and candidate.get("clipped") is False and candidate.get("needs_context") is False
           and candidate.get("competing_ids") == [], "unsafe bowl candidate")
    x, y, r, t = _box(candidate["bbox_xyxy"], width, height)
    _check(0 < x < r < width and 0 < y < t < height and min(r-x, t-y) >= 12, "small or cropped bowl")
    return [x, y, r, t]


def _moving_view(view):
    return "moving_shelf_anchors_xy" in view or view.get("auto_shelf_anchors") is True


def _frame_checks(row, detected, view, size):
    """Return grip and shelf evidence separately. Occlusion is not a negative label."""
    if detected is None or row.get("visible") is not True or row.get("identity_verified") is not True:
        return None, None
    box = _box(row["target_xyxy"], *size)
    _check(max(abs(i-j) for i, j in zip(box, detected)) <= 3, "wrong instance or unmatched annotation")
    hands = row.get("hands", {})
    grip = None
    if isinstance(hands, dict) and set(hands) == {"left", "right"} and all(h is not None for h in hands.values()):
        try:
            regions = [_box(h, *size) for h in hands.values()]
        except ValueError:
            regions = []
        complete = len(regions) == 2 and all(
            0 < a < c < size[0] and 0 < b < d < size[1] and min(c-a, d-b) >= 3 for a, b, c, d in regions)
        if (complete and row.get("grasp") == "held"
                and any(not _separate(h, detected) and not _separate(h, box) for h in regions)):
            grip = "held"
        if (complete and row.get("grasp") == "clear" and _separate(*regions)
                and all(_separate(h, b, margin=3) for h in regions for b in (detected, box))):
            grip = "clear"
    if _moving_view(view):
        return grip, None  # The region is defined in the first terminal view only.
    level = row.get("supported_on_level")
    zone = None
    if type(level) is int and level > 0 and row.get("support_visible") is True:
        # Keep the same 3 px uncertainty band as the annotation match.
        inside = [_in_region(view, dict(width=size[0], height=size[1]), [x-3, y-3, r+3, t+3])
                  for x, y, r, t in (detected, box)]
        # A shelf rectangle alone is not evidence of physical support. Require
        # agreement with the independent visible support annotation in each image.
        if all(part == (level == 2) for part in inside):
            zone = level == 2
    return grip, zone


def _evidence(memory, resource, view, scope, control, detect):
    review = memory.get_resource(resource)
    _check(verified_blob(memory, review) and review.media_type == "application/json", "missing review source")
    packet = strict_json(memory.read_resource(review.id))
    _check(packet["scope"] == scope and packet["independent_of_executor"] is True
           and _text(packet["reviewer"]) and _text(packet["source_ref"])
           and packet["source_ref"] != control["source_ref"]
           and packet["view_sha256"] == sha256(_json(view)).hexdigest(), "unbound shelf review")
    start, release, still = (control[k] for k in ("operation_start_ns", "control_release_ns", "standstill_ns"))
    _check(all(type(n) is int for n in (start, release, still))
           and 0 <= start < min(release, still), "invalid operation interval")
    frames = packet["frames"]
    _check(isinstance(frames, list) and len(frames) >= 4, "need held and three terminal observations")
    refs, results, times, boxes, images, seen = [review], [], [], [], [], set()
    size = (view["width"], view["height"])
    for i, row in enumerate(frames):
        ns = row["exposure_ns"]
        _check(row["scope"] == scope and row["timestamp_source"] == "exposure"
               and row["clock_id"] == control["clock_id"] and row["camera_session"] == view["camera_session"]
               and type(ns) is int and (start <= ns < min(still, release) if i == 0
                                        else max(still, release, times[-1]) < ns)
               and row["role"] == ("grasp" if i == 0 else "terminal"), "unmatched exposure or phase")
        ref = memory.get_resource(row["resource_id"])
        _check(verified_blob(memory, ref) and ref.uri == "blob:" + row["image_sha256"], "image digest mismatch")
        data = memory.read_resource(ref.id)
        _check(validate_rgb_image(data, ref.media_type) == size, "wrong image size")
        with Image.open(BytesIO(data)) as im:
            pixels = sha256(im.tobytes()).hexdigest()
            images.append((np.asarray(im.convert("L"), dtype=np.float32), np.asarray(im, dtype=np.int16)))
        _check(pixels not in seen, "repeated RGB frame")
        seen.add(pixels)
        # Include a content-only resource for the journal's cross-call reuse check.
        refs.extend((ref, memory.put_resource(_json(dict(rgb_sha256=pixels, size=size)), "application/json")))
        result = detect(data)
        box = _detect(result, row["image_sha256"], *size)
        grip, zone = _frame_checks(row, box, view, size)
        times.append(ns)
        boxes.append(box)
        results.append(dict(grip=grip, zone=zone, detection=result, rgb_sha256=pixels,
                            annotated=row.get("target_xyxy"), exposure_ns=ns))
    _check(type(packet["reviewed_ns"]) is int and packet["reviewed_ns"] >= times[-1]
           and packet["clock_id"] == control["clock_id"], "invalid review clock or order")
    _check(len({r["detection"]["profile_id"] for r in results}) == 1, "detector profile changed")
    return results, times, boxes, images, refs, frames


def _comparable(a, b, boxes, shelf):
    # The room can stay fixed even if the shelf alone is displaced.
    x, y, r, t = shelf
    local = [[max(0, l-x), max(0, u-y), min(r, h)-x, min(t, v)-y]
             for l, u, h, v in boxes if not _separate((l, u, h, v), shelf)]
    return (min(r-x, t-y) >= 12 and _background(a, b, boxes)["consistent"]
            and _background(a[y:t, x:r], b[y:t, x:r], local)["consistent"])


def _appearance(rgb, box):
    x, y, r, t = box
    dx, dy = (r-x)//4, (t-y)//4
    return np.median(rgb[y+dy:t-dy, x+dx:r-dx], axis=(0, 1))


def _still(a, b, box):
    x, y, r, t = box
    changed = (abs(a[y:t, x:r] - b[y:t, x:r]) > 24).any(axis=2)
    # A concentrated change can be small relative to the whole detection.
    return changed.mean() < .10 and all(tile.mean() < .40 for row in np.array_split(changed, 3)
                                        for tile in np.array_split(row, 3, axis=1))


def _crossed(hands, box):
    # Opposite sides in consecutive samples do not prove a clear path between them.
    for left, right in zip(hands, hands[1:]):
        for side in ("left", "right"):
            a, b = left[side], right[side]
            if any(a[i+2] <= box[i] and b[i] >= box[i+2] or b[i+2] <= box[i] and a[i] >= box[i+2]
                   for i in (0, 1)):
                return True
    return False


def _decide(results, times, boxes, images, frames, view):
    checks = dict(released=None, stable=None, in_goal_zone=None)
    if results[0]["grip"] != "held" or any(b is None for b in boxes):
        return checks, "missing held reference or unique visible bowl"
    # Compare every later background to the first terminal view, not the
    # approach view. No registration between moving head-camera perspectives.
    luma, rgb = zip(*images)
    if any(not _comparable(luma[1], image, [boxes[1], box], view["bbox_xyxy"])
           for image, box in zip(luma[2:], boxes[2:])):
        return checks, "terminal views not comparable"
    # Appearance is negative evidence only. Matching colours cannot establish identity.
    if (abs(_appearance(rgb[0], boxes[0]) - _appearance(rgb[1], boxes[1])) > 24).any():
        return checks, "held and terminal appearances disagree"
    grips = {r["grip"] for r in results[1:]}
    zones = {r["zone"] for r in results[1:]}
    if grips == {"held"}:
        checks.update(released=False)
        return checks, "target still grasped"
    if grips == {"clear"} and not _crossed([f["hands"] for f in frames[1:]], boxes[1]):
        checks.update(released=True)
    if len(zones) == 1:
        checks["in_goal_zone"] = next(iter(zones))
    if checks["released"] is not True or checks["in_goal_zone"] is None:
        return checks, "hand clearance or visible support unresolved"
    # These are deliberately conservative sampling limits, not field calibration.
    if times[-1] - times[1] < 1_000_000_000 or any(
            b-a > _MAX_GAP_NS for a, b in zip(times[1:], times[2:])):
        return checks, "short or sparse terminal sequence"
    annotated = [r["annotated"] for r in results[1:]]
    spread = max(max(edge)-min(edge) for seq in (boxes[1:], annotated) for edge in zip(*seq))
    if spread <= 2 and all(_still(rgb[1], im, boxes[1]) for im in rgb[2:]):
        checks["stable"] = True
        return checks, "consistent terminal observations"
    for box, mark, image in zip(boxes[2:], annotated[1:], luma[2:]):
        if _separate(boxes[1], box, margin=3) and _separate(annotated[0], mark, margin=3):
            delta = abs(image - luma[1])
            if all((delta[b:d, a:c] > 24).mean() >= .25 for a, b, c, d in (boxes[1], box)):
                checks["stable"] = False
                return checks, "disjoint supported positions with visible changes"
    return checks, "box motion or detection jitter"


def _moving_diagnostics(results, times, boxes, images, frames, view):
    # This path is opt-in and cannot set any of the three placement predicates.
    from .shelf_motion import compare_candidate, motion_summary, register_shelf
    from .split_rim import registered_rims, summarize_rims

    region = view["bbox_xyxy"]
    ref, rgb = images[1]
    rows, hands, levels = [], [], []
    crops = []
    grasp = results[0]["grip"] == "held"
    usable = [box if row.get("visible") is True and row.get("identity_verified") is True else None
              for row, box in zip(frames, boxes)]

    selection = None
    windows = view.get("rim_windows_xyxy")
    if view.get("auto_rim_windows"):
        from .rim_windows import select_rim_windows
        # Never move the reference to a later, clearer or more convenient frame.
        if results[1]["grip"] == "clear":
            selection = select_rim_windows(rgb, region, usable[1])
        else:
            selection = dict(windows_xyxy=None, reason="unclear_reference")
        windows = selection["windows_xyxy"]

    def exclude(i):
        masks = [boxes[i]] if boxes[i] else []
        if results[i]["grip"] in ("held", "clear"):
            masks.extend(frames[i]["hands"].values())
        return masks

    anchor_selection = None
    anchors = view.get("moving_shelf_anchors_xy")
    if view.get("auto_shelf_anchors"):
        from .shelf_anchors import select_shelf_anchors
        if results[1]["grip"] != "clear":
            anchor_selection = dict(anchors_xy=None, reason="unclear_reference")
        else:
            anchor_selection = select_shelf_anchors(rgb, ref, region, excluded=exclude(1))
        anchors = anchor_selection["anchors_xy"]

    controls = None
    if view.get("audit_rim_registration"):
        from .rim_registration import audit_registration, control_anchors
        controls = control_anchors(rgb, ref, region, anchors, exclude(1))

    for i in range(1, len(frames)):
        frame = frames[i]
        current, color = images[i]
        fit = None
        if anchor_selection is None or (anchors and results[i]["grip"] == "clear"):
            fit = register_shelf(ref, current, anchors, region,
                                 excluded=exclude(1), current_excluded=exclude(i))
        row = compare_candidate(fit, rgb, color, usable[1], usable[i], region)
        if selection is not None and windows is None:
            row["rim"] = dict(offset_xy_px=None, reason="no_reference_windows")
        elif "rim_windows_xyxy" in view or selection is not None:
            if results[1]["grip"] != "clear" or results[i]["grip"] != "clear":
                row["rim"] = dict(offset_xy_px=None, reason="hand_not_cleared")
            else:
                row["rim"] = registered_rims(rgb, color, region, fit, windows,
                                             usable[1], row["relative_xyxy"],
                                             reference_hands=frames[1]["hands"].values(),
                                             current_hands=frame["hands"].values())
        if view.get("temporal_rims"):
            # Only consider registered, visible arcs that passed the hand checks.
            crops.append(fit.sample(color, region) if row["rim"]["reason"] in
                         ("paired", "missing_side") else None)
        if view.get("compare_soft_rims"):
            from .split_rim import soft_rim_comparison
            row["soft_rim"] = soft_rim_comparison(
                row["rim"], rgb, color, region, fit, windows,
                limit_gradient=view.get("limit_rim_gradient", False))
        if controls is not None:
            row["rim_registration"] = audit_registration(
                row["rim"], fit, controls, region, windows, (rgb, ref), (color, current),
                usable[1], usable[i], reference_hands=frames[1]["hands"].values()
                if results[1]["grip"] == "clear" else (),
                current_hands=frame["hands"].values() if results[i]["grip"] == "clear" else ())
        rows.append(row)
        if row["relative_xyxy"] is None:
            continue
        if results[i]["grip"] == "clear":
            hands.append({side: fit.project_box(box) for side, box in frame["hands"].items()})
        # Both the annotated and detected boxes must agree with the separately
        # reviewed visible level. Do not use a projection to infer support.
        level = frame.get("supported_on_level")
        if frame.get("support_visible") is True and type(level) is int and level > 0:
            x, y, r, b = fit.project_box(frame["target_xyxy"])
            inside = _in_region(view, dict(width=view["width"], height=view["height"]),
                                [x-3, y-3, r+3, b+3])
            if inside is not None and inside == (level == 2) and row["projection"] == (
                    "inside" if inside else "outside"):
                levels.append(level)

    summary = motion_summary(rows, times[1:])
    if controls is not None:
        summary["control_anchor_selection"] = controls
    if anchor_selection is not None:
        summary["anchor_selection"] = anchor_selection
    if selection is not None:
        summary["rim_selection"] = selection
    if view.get("temporal_rims"):
        from .temporal_rims import temporal_rims
        summary["temporal_rims"] = temporal_rims(
            [r["rim"] for r in rows], times[1:], crops, windows,
            partial_runs=view.get("recover_rim_runs", False))
        if view.get("compare_smooth_runs"):
            x, y, right, bottom = region
            summary["smooth_rim_runs"] = temporal_rims(
                [r["rim"] for r in rows], times[1:], crops, windows, partial_runs=True,
                smooth_reference=rgb[y:bottom, x:right])
            if view.get("adaptive_rim_anchors"):
                summary["adaptive_rim_runs"] = temporal_rims(
                    [r["rim"] for r in rows], times[1:], crops, windows, partial_runs=True,
                    smooth_reference=rgb[y:bottom, x:right], anchor_limit=2)
    if "soft_rim" in rows[0]:
        summary["soft_rim_motion"] = summarize_rims([r["soft_rim"] for r in rows], times[1:])
    if "rim" in rows[0]:
        summary["rim_motion"] = summarize_rims([r["rim"] for r in rows], times[1:])
    # Negative evidence only. Equal colour cannot verify identity.
    compatible = grasp and all(box is not None for box in usable) and all(
        (abs(_appearance(images[0][1], usable[0]) - _appearance(im[1], box)) <= 24).all()
        for im, box in zip(images[1:], usable[1:]))
    hand = "unknown"
    if compatible and len(hands) == len(rows) and not _crossed(hands, usable[1]):
        hand = "held_then_clear_samples"
    elif compatible and all(r["grip"] == "held" for r in results[1:]):
        hand = "held_samples"
    support = "unknown"
    if len(levels) == len(rows) and len(set(levels)) == 1:
        support = "matches_second_level" if levels[0] == 2 else "outside_second_level"
    return dict(reference_rgb_sha256=results[1]["rgb_sha256"], terminal_frames=rows, **summary,
                hand_trace=hand, support_trace=support)


class ShelfBowlEffect:
    """Read-only HouseholdChain effect provider. No camera, planner or motion calls.

    read_review(scope) returns an existing JSON resource ID, including the
    independent annotations bound to the actual images. Only use with a trusted
    same-clock source of exposure and control times. Setting auto_shelf_anchors or moving_shelf_anchors_xy
    on the first terminal image selects diagnostic-only review. Its placement
    predicates stay unknown even when a window happens to look stationary.
    """

    def __init__(self, chain, memory, *, view, detect, read_review):
        self.chain, self.memory, self.detect, self.read_review = chain, memory, detect, read_review
        self._view = _json(view)
        _check(view["zone_id"] == chain.zone_id and view["scene_version"] == chain.scene_version
               and type(view["level"]) is int and view["level"] == 2
               and all(_text(view[k]) for k in ("source_ref", "camera_session", "level_basis"))
               and all(type(view[k]) is int and view[k] >= 64 for k in ("width", "height")),
               "missing fixed second-shelf reference")
        _box(view["bbox_xyxy"], view["width"], view["height"])
        auto = view.get("auto_rim_windows", False)
        _check(type(auto) is bool and not (auto and "rim_windows_xyxy" in view),
               "choose automatic or manual rim windows")
        auto_anchors = view.get("auto_shelf_anchors", False)
        _check(type(auto_anchors) is bool and not (auto_anchors and "moving_shelf_anchors_xy" in view),
               "choose automatic or manual shelf anchors")
        temporal = view.get("temporal_rims", False)
        _check(type(temporal) is bool and (not temporal or auto or "rim_windows_xyxy" in view),
               "temporal comparison requires rim windows")
        runs = view.get("recover_rim_runs", False)
        _check(type(runs) is bool and (not runs or temporal), "rim runs require temporal comparison")
        smooth = view.get("compare_smooth_runs", False)
        _check(type(smooth) is bool and (not smooth or runs), "smoothed comparison requires rim runs")
        adaptive = view.get("adaptive_rim_anchors", False)
        _check(type(adaptive) is bool and (not adaptive or smooth),
               "adaptive anchors require smoothed comparison")
        soft = view.get("compare_soft_rims", False)
        _check(type(soft) is bool and (not soft or auto or "rim_windows_xyxy" in view),
               "soft rim comparison requires rim windows")
        limit = view.get("limit_rim_gradient", False)
        _check(type(limit) is bool and (not limit or soft), "gradient limiting requires soft rim comparison")
        audit = view.get("audit_rim_registration", False)
        _check(type(audit) is bool and (not audit or (auto and auto_anchors)),
               "rim registration audit requires automatic anchors and windows")
        _check(_moving_view(view) or (not auto and "rim_windows_xyxy" not in view),
               "split rims require a moving shelf reference")

    @property
    def view_sha256(self):
        return sha256(self._view).hexdigest()

    def _continuous(self, scope, stamp, settled, first, shelf):
        """Keep the original grasp and every break in the same execution's history."""
        rows = _task_journal(self.memory, scope["session_id"], scope["task_id"])
        last, latest = settled, None
        intact = True
        for row in rows:
            if (row.domain != Domain.STATE or row.event_type != "observation"
                    or row.source != self.chain.verifier_tool
                    or row.payload.get("related_call_id") != scope["execution_call_id"]):
                continue
            previous = row.payload.get("shelf_window")
            _check(isinstance(previous, dict) and previous["view"] == stamp["view"]
                   and previous["clock"] == stamp["clock"]
                   and previous["last_ns"] <= stamp["last_ns"],
                   "stale or conflicting placement review")
            if previous["packet"] == stamp["packet"] and previous.get("detections") == stamp["detections"]:
                continue
            # Re-encoding, re-timing or re-annotating an exposure cannot create
            # a new window. Publish a same-call unknown to revoke prior success.
            if (previous["last_ns"] >= stamp["first_ns"] or previous.get("interrupted", True)
                    or previous.get("grasp") != stamp["grasp"] or previous.get("profile") != stamp["profile"]
                    or not set(previous["pixels"]).isdisjoint(stamp["pixels"])):
                intact = False
            if previous["last_ns"] > last:
                last, latest = previous["last_ns"], row
        if not intact or stamp["first_ns"] - last > _MAX_GAP_NS:
            return False
        if latest is None:
            return True
        # Two individually stationary windows can disagree at their join.
        previous = latest.payload["shelf_window"]
        box, hands, (luma, rgb) = first
        old = previous["last_box"]
        if (not box or max(abs(i-j) for i, j in zip(box, old)) > 2
                or (hands and _crossed([previous["hands"], hands], box))):
            return False
        ref = next((r for r in latest.resource_refs if r.id == previous["last_image_id"]), None)
        if ref is None or not verified_blob(self.memory, ref):
            return False
        with Image.open(BytesIO(self.memory.read_resource(ref.id))) as im:
            return (_comparable(np.asarray(im.convert("L"), dtype=np.float32), luma, [old, box], shelf)
                    and _still(np.asarray(im, dtype=np.int16), rgb, old))

    async def execute(self, identity, context):
        rows = _task_journal(self.memory, context.session_id, context.task_id)
        start, end = _lifecycle(rows, Domain.EXECUTION, self.chain.operation_tool, identity["execution_call_id"])
        control = _payload(end)
        view = strict_json(self._view)
        _check(identity == dict(execution_call_id=start.call_id, robot_id=context.robot_id,
                                scene_version=self.chain.scene_version, skill_version=self.chain.skill_version,
                                item_id=self.chain.item_id, zone_id=self.chain.zone_id),
               "wrong execution or binding")
        _check(end.status == "completed" and control.get("status") == "completed"
               and start.payload["task_execution"]["household"] == self.chain.configuration_id
               and all(control.get(k) is True for k in ("provider_dispatched", "control_ended",
                                                       "stop_confirmed", "control_released"))
               and all(_text(control.get(k)) for k in ("source_ref", "clock_id", "stop_record_id"))
               and control.get("camera_session") == view["camera_session"], "missing explicit stop or control release")
        scope = dict(identity, session_id=context.session_id, task_id=context.task_id,
                     end_record_id=end.id, stop_record_id=control["stop_record_id"])
        resource = self.read_review(dict(scope))
        results, times, boxes, images, refs, frames = _evidence(
            self.memory, resource, view, scope, control, self.detect)
        stamp = dict(first_ns=times[1], last_ns=times[-1], view=self.view_sha256,
                     clock=control["clock_id"], packet=refs[0].uri,
                     grasp=sha256(_json(frames[0])).hexdigest(), profile=results[0]["detection"]["profile_id"],
                     detections=sha256(_json(results)).hexdigest(), pixels=[r["rgb_sha256"] for r in results[1:]],
                     last_image_id=frames[-1]["resource_id"], last_box=boxes[-1],
                     hands=frames[-1]["hands"] if results[-1]["grip"] == "clear" else None)
        first = (boxes[1], frames[1]["hands"] if results[1]["grip"] == "clear" else None, images[1])
        settled = max(control["control_release_ns"], control["standstill_ns"])
        continuous = self._continuous(scope, stamp, settled, first, view["bbox_xyxy"])
        moving = _moving_view(view)
        if moving:
            checks = dict(released=None, stable=None, in_goal_zone=None)
            reason = "moving shelf review provides image measurements only"
        else:
            checks, reason = _decide(results, times, boxes, images, frames, view)
        stamp["interrupted"] = not continuous or any(v is not True for v in checks.values())
        if not continuous:
            checks = dict(released=None, stable=None, in_goal_zone=None)
            reason = "discontinuous or conflicting placement evidence"
        # Preserve the original detection hash used to join existing review windows.
        observations = [dict(row, visible=frame.get("visible"), identity_verified=frame.get("identity_verified"))
                        for row, frame in zip(results, frames)]
        evidence = dict(scope=scope, view=view, observations=observations, checks=checks, reason=reason)
        if moving and continuous:
            evidence["moving_view"] = _moving_diagnostics(results, times, boxes, images, frames, view)
        raw = _json(evidence)
        stamp["review_sha256"] = sha256(raw).hexdigest()
        refs.append(self.memory.put_resource(raw, "application/json"))
        return ToolResult(dict(identity, **checks, post_execution_verified=True, reason=reason,
                               shelf_window=stamp,
                               evidence_mode="moving_shelf_2d" if moving else "independently_annotated_fixed_view",
                               review_resource_id=refs[-1].id),
                          resource_refs=tuple(refs))

    async def cancel(self, context):
        return True
