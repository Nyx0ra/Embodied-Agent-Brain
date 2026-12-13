"""Review host-offered open-search locations, without assigning objects or judging absence."""
from core.structured_output import strict_json

from .furniture_links import incomplete, observation_only, part_ids
from .household_grounding import TableScene, _TABLE, _bbox, _finite, _label


_FLOOR = {"floor", "floor surface", "flooring", "wooden floor", "wood floor", "ground", "ground surface",
          "地面", "地板", "木地板"}
_LOW = {"coffee table", "low table", "stool", "low stool", "footstool", "ottoman", "sofa", "couch",
        "bench", "chair", "tv stand", "茶几", "矮桌", "凳子", "矮凳", "沙发", "长凳", "椅子", "电视柜"}
_TYPES = {"object", "furniture", "structure", "object_part", "unknown"}
_FURNITURE_PARTS = {"table leg", "desk leg", "furniture leg", "table edge", "desk edge",
                    "sofa section", "couch section", "seat cushion",
                    "桌腿", "桌脚", "桌边", "家具腿", "沙发局部", "坐垫"}


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _check_scope(scene, *rows):
    expected = dict(scene_digest=scene.digest, scene_id=scene.scene_id, coordinate_frame=scene.coordinate_frame,
                    unit="metre", up_axis="z")
    if any(k in row and row[k] != v for row in rows for k, v in expected.items()):
        raise ValueError("anchor evidence outside the scene frame")


def _semantics(row, *, required=False):
    kind, complete = row.get("entity_type"), row.get("is_complete_object")
    if ((required or kind is not None) and (not isinstance(kind, str) or kind not in _TYPES)
            or (required or complete is not None) and type(complete) is not bool
            or kind == "object_part" and complete is True):
        raise ValueError("invalid object completeness evidence")
    return kind, complete


def _part_records(scene, nodes, parts):
    """A separate caption record must describe the original node, before any host relabel."""
    records = {}
    for item in parts:
        if (not isinstance(item, dict) or item.get("scene_digest") != scene.digest
                or not _named(item.get("source_ref")) or not isinstance(item.get("record"), dict)):
            raise ValueError("unbound part evidence")
        record = item["record"]
        key, raw = record.get("id"), record.get("qwen")
        version = record.get("semantic_schema_version")
        if (type(key) is not int or key not in nodes or key in records
                or record.get("status") != "SUCCESS" or type(version) is not int or version != 2
                or not isinstance(raw, dict)):
            raise ValueError("invalid or duplicate part record")
        _check_scope(scene, item, record, raw)
        node = nodes[key]
        if (not all(_named(raw.get(k)) and raw[k] == node.get(k) for k in ("object_tag", "caption"))
                or not _finite(raw.get("confidence")) or not 0 <= raw["confidence"] <= 1):
            raise ValueError("unmatched part caption")
        values = _semantics(raw, required=True)
        if any(a is not None and a != b for a, b in zip(_semantics(node), values)):
            raise ValueError("conflicting part evidence")
        records[key] = (*values, item["source_ref"])
    return records


def _reason(scene, node, label, top, kind, complete):
    if not node.get("active", True) or node.get("alias_of") is not None:
        return "inactive_or_alias"
    if kind == "object_part" or complete is False:
        return "incomplete_or_part"
    if kind == "unknown" or node.get("uncertainty_reason") or node.get("semantic_status") in (
            "unknown", "uncertain", "uncertain_or_incomplete_region"):
        return "uncertain_semantics"
    if top is None:
        return "invalid_bbox"
    if label in _FLOOR:
        return ("floor_candidate" if scene.floor_z_m <= top < scene.floor_z_m + scene.min_table_height_m
                else "floor_height_conflict")
    if label not in _LOW and label not in _TABLE:
        return "unsupported_surface"
    # The configured minimum for a table is not a minimum for a seat or a low table.
    if top <= scene.floor_z_m or label not in _LOW and top < scene.floor_z_m + scene.min_table_height_m:
        return "support_height_conflict"
    return "support_candidate"


def parent_review_ids(scene, reviews):
    """Flag furniture fragments for parent lookup only, never as visit destinations.

    Derive this view from the bound inventory without changing its persisted hash.
    No captions, alternative tags, nearest-object guesses or trial annotations.
    """
    return [r["anchor_id"] for r in reviews
            if not r["eligible"] and r["reason"] in ("unsupported_surface", "incomplete_or_part")
            and _label(r["label"]) in _FURNITURE_PARTS
            and r["top_z_m"] is not None and r["top_z_m"] > scene.floor_z_m]


def review_anchors(scene: TableScene, anchors, *, parts=()) -> list[dict]:
    """Keep order and original IDs. Eligibility is permission to consider an observation only.

    TableScene pins original z-up metre sources and height policy. Without part
    evidence a plausible name and box still leave completeness unknown.
    """
    if not isinstance(scene, TableScene) or not all(isinstance(x, (list, tuple)) for x in (anchors, parts)):
        raise ValueError("expected a TableScene and ordered anchor and part records")
    nodes = {r["id"]: r for r in strict_json(scene.nodes)}
    children = part_ids(strict_json(scene.edges))
    records = _part_records(scene, nodes, parts)
    seen, rows = set(), []
    for anchor in anchors:
        key = anchor.get("anchor_id") if isinstance(anchor, dict) else None
        if (type(key) is not int or key not in nodes or key in seen or not _named(anchor.get("label"))
                or not _named(anchor.get("region"))):
            raise ValueError("invalid or duplicate host anchor")
        _check_scope(scene, anchor)
        seen.add(key)
        node = nodes[key]
        tag, label = _label(node.get("object_tag")), _label(anchor["label"])
        if not tag or (tag != label and not (label == "floor" and tag in {"tabletop", "table top", "table surface"})):
            raise ValueError("host anchor label differs from source")
        kind, complete, ref = records.get(key, (*_semantics(node), None))
        box = _bbox(node)
        top = box[2][1] if box else None
        reason = _reason(scene, node, label, top, kind, complete)
        # Keep the surface type for offline review even when this version
        # explicitly disallows a visit. A nested negative overrides a claim.
        blocked = key in children or observation_only(node)
        if key in children or incomplete(node):
            complete = False
        eligible = not blocked and reason in ("floor_candidate", "support_candidate")
        # Never copy captions, possible tags, historical selections or free-form notes into a prompt.
        elevation = f"{top:.3f} m" if top is not None else "unknown"
        completeness = {None: "unknown", True: "reported complete", False: "reported incomplete"}[complete]
        surface = "floor" if label in _FLOOR else "possible support" if eligible else "unverified region"
        description = (f"{surface}. Map box top z={elevation}, floor z={scene.floor_z_m:.3f} m. "
                       f"Entity type: {kind or 'unknown'}. Completeness: {completeness}.")
        rows.append(dict(anchor_id=key, label=anchor["label"], region=anchor["region"], eligible=eligible,
                         reason=reason, top_z_m=top, is_complete_object=complete, entity_type=kind,
                         description=description, source_ref=ref))
        if blocked:
            rows[-1].update(observation_only=True, description="Observation clue only. No visit or object binding.")
    return rows
