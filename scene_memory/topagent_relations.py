"""Check a single inventory against independently supplied observations.

The optional relation_evidence is a trusted observer's result, not model text.
It repeats the five _FRAME identifiers, synthetic=False and source_kind
("rgbd" or "visual_review"). Lists contain one verdict per subject or layer:

* support: object_id, table_id, contact_visible and direct
* layers: rack_id, layer (positive integer), boundaries_visible, fully_visible,
  occupancy ("free", "occupied" or "unknown")
* boxes: box_id, bottom_visible, fully_visible and occupancy
* surfaces: a separately observed table or rack missing from a CPU inventory
* disposal: independently reviewed carton designation, bin side and pedal in this image

These checks establish linkage and consistency, not the observer's accuracy.
"""
from copy import deepcopy
import re

from .action_evidence import _id
from .station_frame import CAMERA_KINDS, camera_linked, camera_source
from .topagent_scene import _INSIDE, _UNCERTAIN
from .v6_log import _matches, digest


_FRAME = ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")


def _check_link(source, review):
    frame = source.get("frame_id")
    if (not camera_linked(source)
            or review.get("source_kind") not in ("rgbd", "visual_review")
            or any(record.get("synthetic") is not False for record in (source, review))
            or not all(_id(source.get(k)) for k in (*_FRAME, "source_id", "camera_session"))
            or not _matches(review, **{k: source[k] for k in _FRAME})
            or ("receipt_sha256" in source and not _matches(
                review, receipt_sha256=source["receipt_sha256"]))
            or not re.fullmatch("[0-9a-f]{64}", source["image_sha256"])
            or source.get("frames", [frame]) != [frame]):
        raise ValueError("Expected independent observations of this camera frame")
    for row in (source, review, *source["objects"].values(), *source.get("evidence", {}).values(),
                *review.get("support", []), *review.get("layers", []), *review.get("boxes", [])):
        if (not isinstance(row, dict) or row.get("independent_of_executor", True) is not True
                or any(row.get(k) for k in ("synthetic", "simulated", "archived", "preview_only"))
                or row.get("source_kind") in ("map", "synthetic", "simulated", "manual_reference", "executor")
                or row.get("source_kind") in CAMERA_KINDS and camera_source(row) != camera_source(source)
                or any(k in row and not _matches(source, **{k: row[k]}) for k in
                       (*_FRAME, "scene_version", "camera_session", "frame_id", "source_id", "web_frame_id",
                        "after_call_id", "map_version", "clock_id", "timestamp_source", "exposure_ns",
                        "exposure_error_ns", "device_timestamp_ms", "receipt_sha256"))):
            raise ValueError("Foreign or archived relation evidence")


def _add_surfaces(result, review):
    """Allow an independent observer to identify a visible fixture, never a movable target."""
    original = result.get("detector_receipt", {})
    if (original.get("provider") != "local_cpu" or result.get("receipt_sha256") != digest(original)
            or result.get("image_size") != [640, 480]):
        raise ValueError("Expected linked local detector output")
    objects = result["objects"]
    for row in review["surfaces"]:
        oid, noun = row.get("id"), row.get("noun")
        box = row.get("bbox_xyxy")
        if (set(row) != {"id", "noun", "bbox_xyxy", "visible", "review_ref"}
                or not _id(oid) or oid in objects or noun not in ("table", "rack")
                or any(o["noun"] == noun for o in objects.values())
                or row["visible"] is not True or not _id(row["review_ref"])
                or not isinstance(box, list) or len(box) != 4
                or not all(type(n) is int for n in box)
                or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480)):
            raise ValueError("Invalid or ambiguous independent surface")
        objects[oid] = dict(id=oid, noun=noun, bbox_xyxy=box, review_ref=row["review_ref"],
                            source_kind=review["source_kind"], image_sha256=result["image_sha256"])


def _index(rows, key, objects, noun=None):
    indexed = {}
    for row in rows:
        oid = row[key]
        if oid not in objects or (noun and objects[oid]["noun"] != noun):
            raise ValueError("Invalid relation endpoint")
        index = oid
        if key == "rack_id":
            layer = row["layer"]
            if type(layer) is not int or layer < 1:
                raise ValueError("Expected a positive integer layer")
            index = (oid, layer)
        if index in indexed:
            raise ValueError("Duplicate relation observation")
        indexed[index] = row
    return indexed


def _obstructed(*records):
    return any(r.get("visible", True) is not True or r.get("occluded", False) is not False
               or r.get("clipped", False) is not False for r in records)


def _occupancy(row, boundary, blocked, container):
    occupancy = row.get("occupancy")
    if occupancy == "free" and blocked:
        return "conflict"
    if (row.get(boundary) is not True or row.get("fully_visible") is not True
            or _obstructed(row, container) or occupancy not in ("free", "occupied")):
        return "unknown"
    return occupancy


def _placement(oid, item, objects, evidence, support, parent):
    row = evidence.get(oid, {})
    text = row.get("evidence", "").lower()
    # A contained object cannot inherit its container's table. In F11 even
    # the raw parent points to a table while the explanation says "inside".
    if re.search(r"\binside\b", text):
        if _UNCERTAIN.search(text):
            return "unknown"
        if (_INSIDE.search(text) and parent in objects and objects[parent]["noun"] == "box"
                and oid in evidence.get(parent, {}).get("inside_mentions", ()) and parent != oid):
            item["inside"] = parent
            return "conflict" if support else "inside"
        return "conflict"
    if not support:
        return "unknown"
    table = support["table_id"]
    if table == oid or objects.get(table, {}).get("noun") != "table":
        raise ValueError("Invalid direct table support")
    if (item.get("inside") or item.get("held_by") or item.get("on") not in (None, table)
            or parent not in (None, table)):
        return "conflict"
    if (support.get("direct") is not True or support.get("contact_visible") is not True
            or _obstructed(support, row, item, objects[table])):
        return "unknown"
    return "direct"


def _disposal(objects, row):
    """Keep the right-bin role and disposable designation independent of the planner's chosen item."""
    if (not isinstance(row, dict) or set(row) != {"carton_id", "bin_id", "discardable", "designation_ref",
                                                 "side", "foot_pedal", "review_ref"}
            or not all(_id(row[k]) for k in ("carton_id", "bin_id", "review_ref", "designation_ref"))
            or row["designation_ref"] == row["review_ref"]
            or type(row["discardable"]) is not bool or type(row["foot_pedal"]) is not bool
            or row["side"] not in ("left", "right")):
        raise ValueError("Invalid disposal review")
    carton, container = (objects.get(row[k]) for k in ("carton_id", "bin_id"))
    if (not carton or carton.get("noun") not in ("carton", "paper carton", "box")
            or not container or container.get("noun") != "trash bin"):
        raise ValueError("Unexpected disposal role")
    for item, fields in ((carton, ("discardable",)), (container, ("side", "foot_pedal"))):
        if (item.get("visible", True) is not True or item.get("occluded", False) is not False
                or any(k in item and not _matches(item, **{k: row[k]}) for k in fields)):
            raise ValueError("Conflicting disposal facts")
        item.update({k: row[k] for k in fields})


def review_relations(source):
    """Return a new inventory. Unverified table support and vacant slots stay unset."""
    result = deepcopy(source)
    objects = result["objects"]
    evidence = result.get("evidence", {})
    if source.get("source_kind") == "model_observation":
        result["archived"] = True
    review = result.get("relation_evidence", {})
    if not isinstance(review, dict) or any(
            not isinstance(review.get(k, []), list) or not all(isinstance(r, dict) for r in review.get(k, []))
            for k in ("support", "layers", "boxes", "surfaces")):
        raise ValueError("Invalid relation evidence")
    if review:
        _check_link(result, review)
        if review.get("surfaces"):
            _add_surfaces(result, review)
        if "disposal" in review:
            _disposal(objects, review["disposal"])
    support = _index(review.get("support", []), "object_id", objects)
    layers = _index(review.get("layers", []), "rack_id", objects, "rack")
    boxes = _index(review.get("boxes", []), "box_id", objects, "box")
    placement, shelf, contents = {}, {}, {}
    result["relation_review"] = dict(placement=placement, layers=shelf, boxes=contents)
    result["inventory_scope"] = "semantic_2d_only"
    children = {}
    unresolved_inside = False
    for oid, obj in objects.items():
        if obj.get("id", oid) != oid or obj.get("object_id", oid) != oid:
            raise ValueError("Invalid local object identity")
        index = evidence.get(oid, {}).get("on_id")
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError("Invalid model parent")
        parent = f"o{index}" if index is not None else None
        for key in (parent, obj.get("on"), obj.get("inside")):
            if key is not None:
                children.setdefault(key, []).append(obj)
        obj.pop("free_layers", None)
        placement[oid] = obj["placement_status"] = _placement(
            oid, obj, objects, evidence, support.get(oid), parent)
        # In F11 a cup was described inside a container without a valid
        # container ID. Until disambiguated, no box is safely known empty.
        if (not obj.get("inside")
                and re.search(r"\binside\b", evidence.get(oid, {}).get("evidence", ""), re.I)):
            unresolved_inside = True
        obj.pop("on", None)
        if placement[oid] == "direct":
            obj["on"] = support[oid]["table_id"]
            result["inventory_scope"] = "scene_relations"
        if obj["noun"] == "box":
            if obj.get("has_items") is False:
                obj.pop("has_items")
            if obj.get("contents") == []:
                obj.pop("contents")

    for (rack, layer), row in layers.items():
        blocked = any(type(o.get("layer")) is not int or o["layer"] < 1 or o["layer"] == layer
                      for o in children.get(rack, []))
        state = _occupancy(row, "boundaries_visible", blocked, objects[rack])
        shelf.setdefault(rack, {})[str(layer)] = state
        if state == "free":
            objects[rack].setdefault("free_layers", []).append(layer)
            result["inventory_scope"] = "scene_relations"
    for box, row in boxes.items():
        item = objects[box]
        blocked = unresolved_inside or item.get("has_items") or item.get("contents") or children.get(box)
        state = _occupancy(row, "bottom_visible", blocked, item)
        contents[box] = state
        if state in ("occupied", "free"):
            item["has_items"] = state == "occupied"
            result["inventory_scope"] = "scene_relations"
    return result
