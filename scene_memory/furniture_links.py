"""Explicit, scene-local furniture clues. A part edge never verifies an identity or a pose."""
from collections import defaultdict
from hashlib import sha256
from typing import TYPE_CHECKING

from core.structured_output import strict_json

if TYPE_CHECKING:
    from .household_grounding import TableScene


def incomplete(node: dict) -> bool:
    """An explicit partial observation overrides a contradictory completeness claim."""
    return any(not isinstance(row, dict) or row.get("entity_type") == "object_part"
               or row.get("kind") == "partial_table_observation"
               or row.get("is_complete_object", True) is not True or row.get("complete_object", True) is not True
               for row in (node, node.get("evidence", {})))


def observation_only(node: dict) -> bool:
    """An exclusion from binding. False on a legacy node supplies no positive proof."""
    return incomplete(node) or any(
        row.get("active", True) is not True or row.get("alias_of") is not None
        or row.get("experimental", False) is not False
        or any(row.get(key, True) is not True for key in
               ("deployable", "current_pose_verified", "physical_execution_available"))
        for row in (node, node.get("evidence", {})))


def _parts(edges):
    from .household_grounding import _label

    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("expected a scene edge")
        relation = _label(edge.get("relation"))
        if relation not in ("a part of b", "part of", "b part of a"):
            continue
        a, b = edge.get("source"), edge.get("target")
        if any(type(i) is not int or i < 0 for i in (a, b)) or a == b:
            raise ValueError("invalid part endpoints")
        yield (b, a, edge) if relation == "b part of a" else (a, b, edge)


def part_ids(edges) -> set[int]:
    """Keep the part-end exclusion even when its parent is ambiguous or unusable."""
    return {child for child, _, _ in _parts(edges)}


def furniture_links(scene: "TableScene") -> dict[int, list[int]]:
    """Direct, unambiguous hints only. No transitive links or inferred membership."""
    from .household_grounding import TableScene, _GRAPH_LABEL, _TABLE, _bbox, _label
    from .open_anchors import _FLOOR, _LOW

    if not isinstance(scene, TableScene):
        raise ValueError("expected a bound table scene")
    nodes = {n["id"]: n for n in strict_json(scene.nodes)}
    meta = strict_json(scene.metadata)
    scope = dict(scene_id=scene.scene_id, scene_digest=scene.digest, graph_hash=sha256(scene.nodes).hexdigest(),
                 coordinate_frame=scene.coordinate_frame, up_axis="z", unit="metre")
    scope.update(scene_version=meta.get("scene_version"), map_version=meta.get("map_version"))

    def usable(record):
        for row in (record, record.get("evidence", {})):
            if (not isinstance(row, dict) or row.get("active", True) is not True or row.get("alias_of") is not None
                    or any(k in row and (v is None or type(row[k]) is not type(v) or row[k] != v)
                           for k, v in scope.items())):
                return False
        return True

    parents = defaultdict(set)
    blocked = set()
    for child, parent, edge in _parts(strict_json(scene.edges)):
        parents[child].add(parent)
        if (not usable(edge) or edge.get("negated", False) is not False or edge.get("verified", True) is not True
                or _label(edge.get("status")) in ("rejected", "invalid", "negated")):
            blocked.add(child)

    groups = defaultdict(list)
    for child in sorted(parents):
        if child in blocked or len(parents[child]) != 1:
            continue
        parent, = parents[child]
        # A parent which is itself a part cannot be the furniture root. This
        # also rejects cycles without choosing an arbitrary edge to break them.
        if parent in parents or _label(nodes[parent].get("object_tag")) not in _TABLE | _LOW:
            continue
        tag = _label(nodes[child].get("object_tag"))
        if not tag or tag in _GRAPH_LABEL or tag in _FLOOR:
            continue
        if all(usable(n) and _bbox(n) is not None for n in (nodes[child], nodes[parent])):
            groups[parent].append(child)
    return dict(groups)
