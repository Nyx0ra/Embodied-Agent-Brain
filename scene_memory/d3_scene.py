"""Read a D3-619 TopAgent scene graph archive as an offline map prior."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from core.structured_output import strict_json
from .household_grounding import _bbox, _finite


@dataclass(frozen=True, slots=True)
class D3Scene:
    """IDs are local to map_id. A named frame does not establish a navigation transform."""

    map_id: str
    coordinate_frame: str
    graph_sha256: str
    metadata: dict
    nodes: tuple[dict, ...]
    edges: tuple[dict, ...]
    id_mapping: tuple[dict, ...]
    candidates_unverified: tuple[dict, ...]
    uncertain_relations_candidates: tuple[dict, ...]


def _require(ok, message):
    if not ok:
        raise ValueError(f"D3-619: {message}")


def _members(raw):
    """Allow a common outer folder, never mix different exports or extract to disk."""
    with ZipFile(BytesIO(raw)) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]
        _require(sum(e.file_size for e in entries) <= 32 * 1024**2, "oversized scene JSON package")
        roots = {e.filename.rpartition("/")[0] for e in entries}
        names = {e.filename.split("/")[-1]: e for e in entries}
        _require(len(roots) == 1 and len(names) == len(entries), "mixed or duplicate members")
        _require(all(not e.filename.startswith("/") and "\\" not in e.filename
                     and ".." not in e.filename.split("/") for e in entries), "invalid member name")
        _require("CHECKSUMS.sha256" in names, "missing checksums")
        checks = archive.read(names.pop("CHECKSUMS.sha256")).decode("utf-8-sig")
        files = {}
        for line in checks.splitlines():
            fields = line.split(maxsplit=1)
            _require(len(fields) == 2 and fields[1] in names, "invalid or repeated checksum entry")
            digest, name = fields
            data = archive.read(names.pop(name))
            _require(sha256(data).hexdigest() == digest, f"checksum mismatch for {name}")
            files[name] = data
        _require(not names, "unchecked member")
        return files


def _frame(meta):
    frame = meta["coordinate_frame"]
    epochs = re.findall(r"\bepoch_[0-9]+\b", frame["source"])
    _require(meta["scene"] == "D3-619" and frame["name"] == "map" and len(epochs) == 1
             and frame["handedness"] == "right-handed, Z-up, meters"
             and _finite(frame["floor_z_median_m"]), "unsupported or ambiguous coordinate frame")
    convention = meta["bbox_convention"]
    _require(convention["bbox_extent"].replace(" ", "") == "bmax_p98-bmin_p02"
             and convention["bbox_center"].replace(" ", "") == "0.5*(bmin_p02+bmax_p98)",
             "expected full p02/p98 extents")
    day = date.fromisoformat(meta["capture_date"]).isoformat()
    return f"D3-619/{day}/{epochs[0]}/map"


def _id(value):
    return type(value) is int and value >= 0


def _label(value):
    return isinstance(value, str) and bool(value.strip())


def _check_sources(meta, tags, mapping, candidates):
    capture = meta["capture_date"] + "_" + meta["capture_pass"].split()[0]
    exported, raw, clean = set(), set(), set()
    for row in (*mapping, *candidates):
        _require(row["scene"] == meta["scene"] and row["capture_pass"] == capture
                 and _finite(row["score"]) and 0 <= row["score"] <= 1
                 and _id(row["voxel_points"]) and row["voxel_points"] > 0,
                 "invalid source or capture")
    for row in mapping:
        key = row["exported_id"]
        _require(_id(key) and key not in exported and key in tags and row["object_tag"] == tags[key],
                 "conflicting ID mapping")
        exported.add(key)
        originals, cleaned = row["source_raw_instance_ids"], row["source_clean_ids"]
        _require(isinstance(originals, list) and isinstance(cleaned, list)
                 and len(originals) == len(cleaned) > 0 and row["merged"] is (len(cleaned) > 1),
                 "invalid merge record")
        for a, b in zip(originals, cleaned):
            _require(_id(a) and _id(b) and a not in raw and b not in clean, "repeated source ID")
            raw.add(a)
            clean.add(b)
    _require(exported == tags.keys(), "incomplete ID mapping")
    for row in candidates:
        a, b = row["raw_instance_id"], row["clean_id"]
        _require(_id(a) and _id(b) and a not in raw and b not in clean and _label(row["object_tag"])
                 and _bbox(row) is not None, "invalid or reused candidate")
        raw.add(a)
        clean.add(b)


def _check_graph(nodes, edges, uncertain):
    tags = {}
    for node in nodes:
        key, tag, possible = node["id"], node["object_tag"], node["possible_tags"]
        _require(_id(key) and key not in tags and _label(tag) and _label(node["caption"])
                 and isinstance(possible, list) and tag in possible and all(map(_label, possible))
                 and _bbox(node) is not None, "invalid node ID, label or bounding box")
        tags[key] = tag
    seen = set()
    for rows, field in ((edges, "relation"), (uncertain, "candidate_relation")):
        for row in rows:
            a, b, relation = row["source"], row["target"], row[field]
            _require(_id(a) and _id(b) and a in tags and b in tags and a != b
                     and relation in ("a on b", "a in b") and (a, b, relation) not in seen,
                     "invalid or repeated relation")
            if field == "candidate_relation":
                _require(row["source_tag"] == tags[a] and row["target_tag"] == tags[b],
                         "conflicting relation candidate")
            seen.add((a, b, relation))
    return tags


def load_d3_scene(path):
    """Validate original IDs, geometry, provenance and sidecars before supplying map candidates."""
    raw = Path(path).read_bytes()
    try:
        files = _members(raw)

        def table(name):
            rows = strict_json(files[name + ".json"])
            _require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows),
                     f"expected {name} rows")
            return tuple(rows)

        meta = strict_json(files["metadata.json"])
        frame = _frame(meta)
        nodes, edges = table("scene_graph"), table("scene_graph_edges")
        mapping, candidates = table("id_mapping"), table("candidates_unverified")
        uncertain = table("uncertain_relations_candidates")
        tags = _check_graph(nodes, edges, uncertain)
        _check_sources(meta, tags, mapping, candidates)
        counts = dict(scene_graph_nodes=len(nodes), scene_graph_edges=len(edges),
                      merged_duplicate_instances=sum(r["merged"] for r in mapping),
                      unique_object_tags=len(set(tags.values())), candidates_unverified=len(candidates),
                      uncertain_relations_candidates=len(uncertain))
        _require(nodes and all(_id(meta["counts"][key]) and meta["counts"][key] == total
                               for key, total in counts.items()), "inconsistent scene counts")
        return D3Scene(sha256(raw).hexdigest(), frame, sha256(files["scene_graph.json"]).hexdigest(),
                       meta, nodes, edges, mapping, candidates, uncertain)
    except (BadZipFile, KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Invalid D3-619 TopAgent graph archive") from error
