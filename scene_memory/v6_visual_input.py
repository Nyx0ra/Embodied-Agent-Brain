"""Link detector proposals to independently identified, current RGB-D instances."""
from hashlib import sha256

import numpy as np

from .action_evidence import _id
from .v6_cup_depth import describe_region, region_masks
from .v6_instance_regions import _box, _depth, review_regions
from .v6_log import _require, digest
from .v6_perception import _plane
from .v6_sensor_input import _grid, desk_obstruction, prepare_sensor_view


def proposal_ref(row):
    """Bind a confirmation to the original and reflected geometry, not just the index."""
    return "sha256:" + digest({k: row.get(k) for k in ("label", "proposal_index", "bbox_xyxy", "reflected_box")})


def inspect_visual_frame(frame, rgb, *, planes=None, historical_depth=None):
    """Review original-frame detector candidates without asserting instance identity."""
    _require(isinstance(frame, dict) and type(rgb) is bytes and _id(frame.get("frame_id"))
             and frame.get("image_sha256") == sha256(rgb).hexdigest()
             and all(type(frame.get(k)) is int and frame[k] > 0 for k in ("width", "height"))
             and isinstance(frame.get("candidates"), list), "invalid or foreign detector RGB frame")
    _require(not (planes is not None and historical_depth is not None), "ambiguous diagnostic depth provenance")
    for row in frame["candidates"]:
        _require(isinstance(row, dict) and all(k in row for k in ("label", "proposal_index", "bbox_xyxy")),
                 "incomplete detector proposal")
        if row["label"] == "cup":
            _require(_id(row.get("status")) and _id(row.get("reason")) and isinstance(row.get("gaps"), list),
                     "incomplete cup proposal")
    reviewed = review_regions(frame, rgb, planes=planes)
    if planes is not None:
        z, retained, _ = _depth(frame, planes)
        source = "retained_tof"
    elif historical_depth is not None:
        z = _plane(historical_depth, frame, np.uint16)
        retained, source = z != 0, "historical_nonzero_coraster_depth"
    else:
        z, retained, source = None, None, None
    rows = []
    candidates = {r["proposal_index"]: r for r in frame["candidates"] if r["label"] == "cup"}
    for region in reviewed["regions"]:
        stats = None
        if z is not None:
            inside, outside = region_masks(frame, region)
            stats = describe_region(z, retained, inside, outside, region)
        row = {k: region[k] for k in ("proposal_index", "bbox_xyxy", "status", "overlap_px", "eligible_px", "color_hint")}
        row["reflected_box"] = candidates[row["proposal_index"]].get("reflected_box")
        row.update(retained_px=stats["exclusive"]["pixels"] if stats else None, depth=stats)
        rows.append(row)
    return dict(frame_ref="sha256:" + frame["image_sha256"], cup_proposals=len(rows), regions=rows,
                depth_source=source, facts={}, physical_identity="unknown")


def _confirmations(packet, confirmations, proposals, summary):
    _require(isinstance(confirmations, list), "expected a list of independent proposal confirmations")
    linked, ids, refs = {}, set(), set()
    unresolved = set()
    scope = dict(run_id=packet["run_id"], task_id=packet["request"]["task_id"], call_id=packet["request"]["call_id"])
    for row in confirmations:
        _require(isinstance(row, dict) and type(row.get("proposal_index")) is int, "invalid proposal confirmation")
        index, item, ref = row["proposal_index"], row.get("item_id"), row.get("source_ref")
        _require(index in proposals and index not in linked and index not in unresolved and _id(item) and _id(ref)
                 and item not in ids and ref not in refs and row.get("frame_ref") == summary["frame_ref"]
                 and row.get("proposal_ref") == proposal_ref(proposals[index])
                 and all(row.get(k) == v for k, v in scope.items()), "foreign or repeated proposal confirmation")
        ids.add(item)
        refs.add(ref)
        if row.get("verified") is True and row.get("independent_of_detector") is True:
            linked[index] = item
        else:
            unresolved.add(index)
    return linked


def _anchors(frame, items, proposals, linked):
    shape = (frame["height"], frame["width"])
    seen = np.zeros(shape, bool)
    rows = []
    for index, item_id in linked.items():
        item = items[item_id]
        proposal = proposals[index]
        inside, _ = region_masks(frame, proposal)
        for other in frame["candidates"]:
            if other is not proposal and "reflected_box" in other:
                inside[_box(other["reflected_box"], *shape[::-1])] = False
        mask = _grid(item["anchor_mask"], shape, boolean=True)
        _require(item.get("frame_ref") == "sha256:" + frame["image_sha256"] and mask.any()
                 and not (mask & (~inside | seen)).any(), "cup anchor conflicts with exclusive original/reflected region")
        seen |= mask
        if "bbox_xyxy" in item:
            _require(item["bbox_xyxy"] == proposal["bbox_xyxy"], "cup observation and detector bounds disagree")
        rows.append(dict(item, bbox_xyxy=proposal["bbox_xyxy"].copy()))
    return rows


def prepare_visual_view(task, packet, view, calibration, rgbd, visual):
    """Prepare a detector-linked view through the existing sensor admission function.

    The caller supplies the independent instance records and their masks. A
    proposal cannot create identity, count, visibility, empty state or a mask.
    """
    _require(isinstance(visual, dict) and isinstance(rgbd, (list, tuple)) and len(rgbd) == 3,
             "expected a visual batch and original RGB-D files")
    frame, planes = visual.get("frame"), visual.get("planes")
    if planes is not None:
        _require(isinstance(planes, dict) and planes.get("depth") == rgbd[1], "visual and sensor depth bytes differ")
    audit = inspect_visual_frame(frame, rgbd[0], planes=planes)
    diagnostics = dict(frame_ref=audit["frame_ref"], cup_proposals=audit["cup_proposals"], confirmed_proposals=[],
                       regions=[{k: row[k] for k in ("proposal_index", "eligible_px", "retained_px", "color_hint")}
                                for row in audit["regions"]], independent_blocking_observation=False)
    if packet is None or view is None:
        result = prepare_sensor_view(task, packet, view, calibration, rgbd)
        return dict(result, visual_diagnostics=diagnostics)
    _require(task in ("04", "05") and isinstance(view, dict) and isinstance(packet, dict)
             and isinstance(packet.get("request"), dict), "invalid visual request scope")
    rgb_key = "frame_id" if task == "04" else "frame_ref"
    _require(view.get(rgb_key) == audit["frame_ref"], "visual and sensor observations use different frames")
    rows_key = "cups" if task == "04" else "instances"
    req = packet["request"]
    obstruction = task == "05" and desk_obstruction(req, view)
    if obstruction or task == "04" and req.get("fields") == ["bowl_ready"]:
        diagnostics["independent_blocking_observation"] = obstruction
        result = prepare_sensor_view(task, packet, view, calibration, rgbd)
        return dict(result, visual_diagnostics=diagnostics)
    proposals = {r["proposal_index"]: r for r in frame["candidates"] if r["label"] == "cup"}
    linked = _confirmations(packet, visual.get("confirmations", []), proposals, audit)
    rows = view.get(rows_key)
    missing = []
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not _id(r.get("id")) for r in rows):
        missing.append("independent_cup_identity")
    else:
        items = {row["id"]: row for row in rows}
        _require(len(items) == len(rows) and set(linked.values()) <= items.keys(), "foreign or repeated physical cup ID")
        if proposals.keys() != linked.keys() or items.keys() != set(linked.values()):
            missing.append("independent_visual_confirmation")
        if any(row.get("anchor_mask") is None for row in rows):
            missing.append("independent_cup_axis_anchors")
    if planes is not None and not missing and rows:
        shape = (frame["height"], frame["width"])
        source = _plane(planes["depth_source"], frame, np.uint8)
        _, _, excluded = _depth(frame, planes)
        _require(np.array_equal(source, _grid(view.get("source"), shape, boolean=False))
                 and np.array_equal(excluded, _grid(view.get("excluded"), shape, boolean=True)),
                 "visual and sensor depth masks differ")
    staged = view if missing else dict(view, **{rows_key: _anchors(frame, items, proposals, linked)})
    result = prepare_sensor_view(task, packet, staged, calibration, rgbd)
    diagnostics["confirmed_proposals"] = [
        {k: row[k] for k in ("proposal_index", "item_id", "proposal_ref", "source_ref")}
        for row in visual.get("confirmations", []) if row["proposal_index"] in linked]
    if missing:
        result.update(status="unknown", view=None, missing=sorted(set(missing + result["missing"])))
    return dict(result, visual_diagnostics=diagnostics)
