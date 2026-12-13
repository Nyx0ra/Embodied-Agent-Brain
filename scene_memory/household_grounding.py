"""Conservative, graph-only grounding of a household tabletop search."""

from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from zipfile import ZipFile

from core.structured_output import strict_json
from .furniture_links import observation_only, part_ids


# Match the entire request. An unhandled modifier, negation or second action
# must go back to the caller rather than silently changing the user's goal.
_FIND = re.compile(
    r"(?:(?:请)?(?:帮我|给我)?(?:找找|寻找|找(?:到|一下)?)(?:一[个只])?(?:在)?"
    r"桌[子面]?上(?:面)?的(?:一[个只])?([\u4e00-\u9fff]+)"
    r"|(?:please )?(?:find|look for) (?:me )?(?:the|a) ([a-z]+) on (?:the|a) table)[。.!！]?"
)
_NOUNS = {
    "bowl": ("碗", "bowl"),
    "cup": ("杯", "杯子", "水杯", "马克杯", "cup", "mug"),
    "bottle": ("水瓶", "瓶子", "bottle"),
}
_REQUEST_LABEL = {noun: label for label, nouns in _NOUNS.items() for noun in nouns}
_GRAPH_LABEL = {**_REQUEST_LABEL, "rice bowl": "bowl", "饭碗": "bowl"}
_TABLE = {"table", "table top", "tabletop", "table surface", "desk", "coffee table",
          "dining table", "workbench", "work table", "桌子", "桌面", "工作台", "餐桌", "茶几"}
_PART = {"leg", "table leg", "desk leg", "furniture leg", "diagonal support leg",
         "table corner", "table edge", "桌腿", "桌脚", "桌角"}


def _label(value):
    return " ".join(value.casefold().replace("_", " ").split()) if isinstance(value, str) else ""


def _finite(x):
    try:
        return type(x) in (int, float) and isfinite(x)
    except OverflowError:
        return False


def _bbox(node):
    center, size = node.get("bbox_center"), node.get("bbox_extent")
    if not all(isinstance(v, (list, tuple)) and len(v) == 3 and all(map(_finite, v)) for v in (center, size)):
        return None
    if min(size) <= 0:
        return None
    bounds = tuple((x - width / 2, x + width / 2) for x, width in zip(center, size))
    return bounds if all(isfinite(lo) and isfinite(hi) and lo < hi for lo, hi in bounds) else None


def _can_bind(node):
    visual = node.get("visual_evidence", {})
    return (not observation_only(node)
            and node.get("semantic_status", "recognized") in ("recognized", "verified")
            and node.get("uncertainty_reason") in (None, "")
            and node.get("instance_identity_verified", True) is True
            and isinstance(visual, dict)
            and ("visual_evidence" not in node or visual.get("independently_verified") is True))


def _supports(edges, ids, allow_verified):
    """D3 encodes both directions. No verified flag means hypothesis only."""
    supports = defaultdict(set)
    contained = set()
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("expected a scene edge")
        a, b = edge.get("source"), edge.get("target")
        if any(type(i) is not int or i not in ids for i in (a, b)) or a == b:
            raise ValueError("invalid scene edge endpoints")
        if not allow_verified or edge.get("verified") is not True or edge.get("physics_verified", True) is not True:
            continue
        relation = _label(edge.get("relation"))
        if relation in ("a on b", "on"):
            supports[a].add(b)
        elif relation == "b on a":
            supports[b].add(a)
        elif relation in ("a in b", "in"):
            contained.add(a)
        elif relation == "b in a":
            contained.add(b)
    return supports, contained


def _graph_pairs(nodes, edges, floor_z_m, min_table_height_m, *, allow_verified):
    if (not _finite(floor_z_m) or not _finite(min_table_height_m) or min_table_height_m <= 0
            or not _finite(floor_z_m + min_table_height_m)):
        raise ValueError("expected finite floor and positive table height in metres")
    if not isinstance(nodes, (list, tuple)) or not isinstance(edges, (list, tuple)):
        raise ValueError("expected scene node and edge arrays")
    by_id = {}
    for node in nodes:
        key = node.get("id") if isinstance(node, dict) else None
        if type(key) is not int or key < 0 or key in by_id:
            raise ValueError("scene nodes require unique nonnegative integer IDs")
        by_id[key] = node
    supports, contained = _supports(edges, by_id, allow_verified)
    # A table leg (or other part) cannot stand in for a support or a target,
    # even when a conflicting primary tag or a second edge claims otherwise.
    parts = part_ids(edges)
    by_id = {k: v for k, v in sorted(by_id.items()) if k not in parts}
    return {label: _target_pairs(by_id, supports, contained, floor_z_m + min_table_height_m, label)
            for label in _NOUNS}


def _target_pairs(by_id, supports, contained, min_top, label, *, tables_only=False):
    """A verified pair for another noun must never suppress an unvisited table."""
    tables, targets, rejected = {}, {}, []
    for key, node in by_id.items():
        tag = _label(node.get("object_tag"))
        is_target = not tables_only and _GRAPH_LABEL.get(tag) == label
        if tag not in _TABLE and not is_target:
            tags = node.get("possible_tags")
            if tag in _PART or (isinstance(tags, list) and any(_label(t) in _TABLE for t in tags)):
                rejected.append(dict(id=key, reason="no_primary_table_label"))
            continue
        box = _bbox(node)
        if node.get("active", True) is not True or node.get("alias_of") is not None:
            rejected.append(dict(id=key, reason="inactive"))
        elif box is None:
            rejected.append(dict(id=key, reason="invalid_bbox"))
        elif is_target:
            targets[key] = box
        elif box[2][1] < min_top:
            rejected.append(dict(id=key, reason="below_table_height"))
        else:
            tables[key] = box

    items = defaultdict(list)
    for item, box in targets.items():
        if len(supports[item]) != 1 or item in contained:
            rejected.append(dict(id=item, reason="missing_or_conflicting_support"))
            continue
        table, = supports[item]
        if table not in tables or item in supports[table]:
            rejected.append(dict(id=item, reason="invalid_support"))
            continue
        if not _can_bind(by_id[item]) or not _can_bind(by_id[table]):
            rejected.append(dict(id=item, reason="unverified_identity"))
            continue
        # Check direct contact against the declared top, allowing only
        # arithmetic roundoff. This cannot establish physical contact.
        x, y, z = by_id[item]["bbox_center"]
        (left, right), (front, back), (_, top) = tables[table]
        if not (left <= x <= right and front <= y <= back and z > top and abs(box[2][0] - top) <= 1e-9):
            rejected.append(dict(id=item, reason="support_geometry_conflict"))
            continue
        items[table].append(item)

    count = sum(map(len, items.values()))
    if count == 1:
        status, reason = "bound", "unique_graph_pair"
    elif count > 1:
        status, reason = "ambiguous", "multiple_graph_pairs"
    else:
        status = "needs_observation"
        reason = "no_verified_pair" if tables else "no_table_candidate"
    candidates = [dict(table_id=k, top_z_m=box[2][1], item_ids=items.get(k, []))
                  for k, box in tables.items() if not count or k in items]
    return dict(status=status, reason=reason, target_label=label, candidates=candidates, rejected=rejected)


def _query(instruction, reports):
    text = " ".join(instruction.casefold().split()) if isinstance(instruction, str) else ""
    match = _FIND.fullmatch(text)
    label = _REQUEST_LABEL.get(match[1] or match[2]) if match else None
    if label is None:
        return dict(status="unsupported", reason="unsupported_instruction", candidates=[], rejected=[])
    return reports[label]


def ground_table_search(instruction, nodes, edges, *, floor_z_m, min_table_height_m):
    """Resolve a finite Chinese/English query in caller-scoped D3 arrays.

    Bounds are full-size, z-up, in metres. The caller supplies a floor datum
    and a task-specific lower limit for the top. A passing table is only an
    observation candidate. Even a unique graph pair is not live confirmation,
    a reachable pose or permission to dispatch a command. For a file bundle,
    use TableScene.from_json to enforce metadata restrictions.
    """
    return _query(instruction, _graph_pairs(nodes, edges, floor_z_m, min_table_height_m, allow_verified=True))


@dataclass(frozen=True, slots=True)
class TableScene:
    """Pin original bytes and height policy together. Each query gets a fresh result."""

    nodes: bytes = field(repr=False)
    edges: bytes = field(repr=False)
    metadata: bytes = field(repr=False)
    floor_z_m: float = field(kw_only=True)
    min_table_height_m: float = field(kw_only=True)
    scene_id: str = field(init=False)
    coordinate_frame: str = field(init=False)
    digest: str = field(init=False)
    _pairs: str = field(init=False, repr=False)

    @classmethod
    def from_json(cls, nodes: bytes, edges: bytes, metadata: bytes, *, floor_z_m, min_table_height_m):
        return cls(nodes, edges, metadata, floor_z_m=floor_z_m, min_table_height_m=min_table_height_m)

    @classmethod
    def load(cls, path, *, floor_z_m, min_table_height_m):
        """Open a scene directory or the three scene members of a D3 input ZIP."""
        path = Path(path)
        names = ("scene_graph.json", "scene_graph_edges.json", "scene_metadata.json")
        if path.is_dir():
            data = [(path / name).read_bytes() for name in names]
        else:
            with ZipFile(path) as package:
                members = ["scene/" + name for name in names]
                manifest = "INPUT_MANIFEST_SHA256.json"
                if any(package.namelist().count(key) != 1 for key in (*members, manifest)):
                    raise ValueError("missing or duplicate scene inputs")
                index = strict_json(package.read(manifest))
                checks = index.get("files_sha256") if isinstance(index, dict) else None
                data = [package.read(key) for key in members]
                if not isinstance(checks, dict) or any(
                    sha256(raw).hexdigest() != checks.get(key) for raw, key in zip(data, members)
                ):
                    raise ValueError("scene input hash mismatch")
        return cls.from_json(*data, floor_z_m=floor_z_m, min_table_height_m=min_table_height_m)

    def __post_init__(self):
        sources = (self.nodes, self.edges, self.metadata)
        if not all(type(raw) is bytes for raw in sources):
            raise ValueError("expected original JSON bytes")
        nodes, edges, meta = map(strict_json, sources)
        if not isinstance(meta, dict) or meta.get("unit") != "metre" or meta.get("up_axis") != "z":
            raise ValueError("expected a z-up scene in metres")
        for key in ("scene_id", "coordinate_frame"):
            if type(meta.get(key)) is not str or not meta[key].strip():
                raise ValueError(f"missing {key}")
            object.__setattr__(self, key, meta[key])
        pairs = _graph_pairs(nodes, edges, self.floor_z_m, self.min_table_height_m,
                             allow_verified=meta.get("edges_are_verified", True) is True)
        for node in nodes:
            position = node.get("position_evidence", {})
            if not isinstance(position, dict) or any(
                key in row and row[key] != meta[key]
                for row in (node, position) for key in ("coordinate_frame", "unit", "up_axis", "scene_id")
            ):
                raise ValueError("node position is outside the declared scene frame")
            if type(node.get("active", True)) is not bool:
                raise ValueError("invalid active flag")
        active = sum(node.get("active", True) for node in nodes)
        counts = dict(node_count=len(nodes), edge_count=len(edges), active_node_count=active,
                      inactive_node_count=len(nodes) - active)
        for key, count in counts.items():
            if key in meta and (type(meta[key]) is not int or meta[key] != count):
                raise ValueError(f"invalid {key}")
        # Fixed-length member digests separate file boundaries without any
        # path convention. Version the interpretation along with both heights.
        heights = [int(x) if x == int(x) else x for x in (self.floor_z_m, self.min_table_height_m)]
        scope = ["table-search.v1", *(sha256(raw).hexdigest() for raw in sources), *heights]
        object.__setattr__(self, "digest", sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest())
        object.__setattr__(self, "_pairs", json.dumps(pairs, allow_nan=False))

    def ground(self, instruction, *, text_target=None):
        fixed = _query(instruction, json.loads(self._pairs))
        if (fixed["status"] != "unsupported" or not text_target or _label(text_target) in _GRAPH_LABEL
                or instruction not in (f"帮我找桌上的{text_target}", f"find a {text_target} on the table",
                                       f"find an {text_target} on the table")):
            return fixed
        # No object lookup for a new phrase. Even tables without verified
        # fixed-class items must remain available for a fresh observation.
        parts = part_ids(strict_json(self.edges))
        nodes = {n["id"]: n for n in strict_json(self.nodes) if n["id"] not in parts}
        tables = _target_pairs(dict(sorted(nodes.items())), {}, set(), self.floor_z_m + self.min_table_height_m,
                               text_target, tables_only=True)
        return dict(tables, text_conditioned=True)
