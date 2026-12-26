"""Single-image tabletop receipts for TopAgent, including local CPU inference.

The historical report has masked, resized images and local frame numbers. Only
an independently linked detector receipt on the original JPEG can enter the
host. All object IDs are local to a receipt, even when their labels recur.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

from .action_evidence import _id
from .station_frame import camera_linked, validate_rgb_image
from .topagent_relations import review_relations
from .topagent_scene import table_source
from .v6_log import _matches, _require, digest


_LINK = ("run_id", "task_id", "observation_call_id", "evidence_ref", "image_sha256")
_CONTEXT = _LINK + ("camera_session", "source_id", "frame_id", "web_frame_id", "scene_version",
                    "map_version", "after_call_id", "device_timestamp_ms",
                    "clock_id", "timestamp_source", "exposure_ns", "exposure_error_ns")
_ROW = {"id", "label", "color", "kind", "confidence", "on_id", "evidence", "boxes", "px"}


def _single_frame(record):
    _require(isinstance(record, dict), "expected a detector receipt")
    frames = record.get("frames")
    _require(isinstance(frames, list) and len(frames) == 1
             and type(frames[0]) is int and frames[0] >= 0, "expected one frame")
    ref = record.get("receipt_sha256")
    _require(_id(record.get("model")) and _id(ref) and re.fullmatch("[0-9a-f]{64}", ref)
             and isinstance(record.get("rows"), list), "invalid model receipt")
    return frames[0]


def _box(row, frame, size):
    # Qwen report convention: A is the only input, xyxy edges in [0, 1000].
    boxes = row.get("boxes")
    _require(isinstance(boxes, dict) and set(boxes) == {"A"}, "expected only image A")
    box = boxes["A"]
    _require(isinstance(box, list) and len(box) == 4 and all(
        type(v) in (int, float) and 0 <= v <= 1000 for v in box)
        and box[0] < box[2] and box[1] < box[3], "invalid normalized box")
    px = [v * span / 1000 for v, span in zip(box, size * 2)]
    if "px" in row:
        original = row["px"]
        _require(isinstance(original, dict) and set(original) == {str(frame)}
                 and isinstance(original[str(frame)], list) and len(original[str(frame)]) == 4
                 and all(type(x) in (int, float) and 0 <= x <= limit and abs(x - y) <= .001
                         for x, y, limit in zip(original[str(frame)], px, size * 2)),
                 "pixel coordinates disagree with the source frame")
    return px


def _inventory(record, frame, size, *, archived):
    rows = []
    for row in record["rows"]:
        _require(isinstance(row, dict) and (archived or row.keys() <= _ROW)
                 and type(row.get("id")) is int and _id(row.get("label"))
                 and isinstance(row.get("evidence", ""), str)
                 and (row.get("color") is None or isinstance(row["color"], str))
                 and (row.get("on_id") is None or type(row["on_id"]) is int),
                 "invalid detection row")
        # Never import human matches, depth derived after the fact or task labels.
        px = _box(row, frame, size)
        rows.append(dict(id=row["id"], label=row["label"], color=row.get("color"),
                         on_id=row.get("on_id"), evidence=row.get("evidence", ""),
                         px={str(frame): px}))
    source = table_source(f"F{frame:02d}", dict(record, frames=[frame], rows=rows))
    for row, raw in zip(rows, record["rows"]):
        oid = f"o{row['id']}"
        parent = row["on_id"]
        _require(parent is None or (parent != row["id"] and f"o{parent}" in source["objects"]),
                 "unknown or self-referential parent")
        source["evidence"][oid]["boxes"] = {"A": list(raw["boxes"]["A"])}
        source["objects"][oid]["bbox_xyxy"] = list(row["px"][str(frame)])
    return dict(source, receipt_sha256=record["receipt_sha256"], image_size=list(size),
                inventory_scope="semantic_2d_only", archived=archived, synthetic=False)


def archive_inventory(record):
    """Replay one tables.html DATA.records entry in its 320x180 report coordinates."""
    return _inventory(record, _single_frame(record), (320, 180), archived=True)


def _context(jpeg, data, frame):
    _require(type(frame) is int and frame >= 0
             and validate_rgb_image(jpeg, "image/jpeg") == (640, 480), "wrong camera frame or size")
    _require(data.get("source_kind") in ("coral", "dexhand") and camera_linked(data)
             and _matches(data, synthetic=False, frame_id=frame,
                      image_sha256=sha256(jpeg).hexdigest(), objects={})
             and "inventory_scope" not in data and type(data.get("scene_version")) is int
             and data["scene_version"] >= 0 and all(_id(data.get(k)) for k in
                 (*_LINK, "source_id", "camera_session"))
             and not any(data.get(k) for k in ("archived", "simulated", "preview_only")),
             "expected an unpopulated camera observation for this image")
    return {k: data[k] for k in _CONTEXT if k in data}


def frame_inventory(jpeg, data, receipt):
    """Project a trusted detector's original-image receipt onto camera observe data.

    Use as inventory_for_frame(jpeg, data) after obtaining the detector receipt.
    The producer supplies its own call IDs, input JPEG hash, image_size, frames,
    model, receipt_sha256 and rows. Never backfill IDs from a later observation.
    The response hash is an opaque provenance reference, not a signature.
    """
    frame = _single_frame(receipt)
    context = _context(jpeg, data, frame)
    size = (640, 480)
    _require(receipt.get("image_size") == list(size)
             and all(type(v) is int for v in receipt["image_size"]), "wrong camera image size")
    allowed = context.keys() | {"frames", "image_size", "model", "receipt_sha256", "rows"}
    _require(receipt.keys() <= allowed and _matches(receipt, **{
        k: v for k, v in context.items() if k in _LINK or k in receipt}),
        "foreign detector receipt")
    inventory = _inventory(receipt, frame, size, archived=False)
    inventory.update(context, source_kind=data["source_kind"])
    for item in inventory["objects"].values():
        item["image_sha256"] = context["image_sha256"]
    return inventory


def observation_inventory(jpeg, data, receipt, *, relations=None):
    """TopAgent inventory_for_frame callback with injected detector and optional reviewer output.

    The same JPEG may be processed more than once with different object numbers.
    A review must therefore name the detector receipt as well as the input image.
    """
    return _review(frame_inventory(jpeg, data, receipt), relations)


def _review(inventory, relations):
    if relations is not None:
        _require(isinstance(relations, dict) and relations, "missing relation evidence")
        inventory["relation_evidence"] = relations
    return review_relations(inventory)


def cpu_inventory(jpeg, data, model, *, profile=None, relations=None):
    """Inspect the original camera JPEG with the pinned local ONNX weights.

    A reviewer can cite receipt_sha256 on a second pass. The digest covers
    the pre-review detections and their exact frame, independent of the goal.
    """
    from .tabletop_semantics import MODEL_SHA, TabletopDetector
    from .topagent_shelf import PINK_PROFILE_ID, appearance_regions, semantic_regions

    context = _context(jpeg, data, data.get("frame_id"))
    cues = None
    if profile is not None:
        from .bowl_appearance import BowlAppearance

        appearance = BowlAppearance(**json.loads(Path(profile).read_bytes())["profile"])
        _require(appearance.profile_id == PINK_PROFILE_ID, "unexpected pink profile")
        cues = appearance_regions(jpeg, appearance)
    result = semantic_regions(jpeg, TabletopDetector(model), cues)
    receipt = dict(provider="local_cpu", model_sha256=MODEL_SHA, context=context,
                   semantic=result, appearance=cues)
    # Keep the original detector objects separate from subsequent relation updates.
    inventory = dict(context, source_kind=data["source_kind"], synthetic=False, archived=False,
                     inventory_scope="semantic_2d_only", frames=[context["frame_id"]],
                     image_size=[640, 480], objects=deepcopy(result["objects"]),
                     detector_receipt=receipt, receipt_sha256=digest(receipt))
    return _review(inventory, relations)
