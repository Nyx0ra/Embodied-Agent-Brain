"""Read-only object inventories for replay. IDs and relations are local to one source."""
import re


# Keep all candidates for the queried classes, not just task-compatible colors.
# Fragments such as "corner of a mat" are not complete objects.
_NOUN = {
    "floor mat": "mat", "small cup": "cup", "small bowl": "bowl",
    "small box": "box", "cardboard box": "box", "transparent storage box": "box",
    "plastic storage bin": "box", "plastic container": "box", "container": "box",
    "small container": "box",
}
_MAP_NOUN = {**_NOUN, "couch": "sofa", "shelf": "rack"}
_MAP_TERMS = re.compile(
    r"\b(cup|mug|bowl|rack|shelf|box|bin|container|table|desk|mat|rug|carpet|"
    r"sofa|chair|seat|bottle|drawer|carton|trash)\b")
_INSIDE = re.compile(r"\binside (?:transparent |plastic |open cardboard |cardboard )?(container|box)(?:,|$)")
_UNCERTAIN = re.compile(r"\b(not|no|possibly|maybe|unclear|uncertain|might|may|outside|without)\b")


def map_noun(label):
    """Canonical search term for a whole primary map label or a map query."""
    key = label.strip().lower()
    return _MAP_NOUN.get(key, key)


def _inventory(rows, *, graph):
    objects, evidence, seen = {}, {}, set()
    for row in rows:
        index = row["id"]
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError("Invalid or repeated object id in one observation")
        seen.add(index)
        label = row["object_tag" if graph else "label"].strip().lower()
        if not label:
            raise ValueError("Empty object label")
        noun = map_noun(label) if graph else _NOUN.get(label, label)
        if graph and not _MAP_TERMS.search(noun):
            continue
        oid = f"o{index}"
        item = {"id": oid, "noun": noun}
        color = row.get("color")
        if isinstance(color, str) and color.strip().lower() not in ("", "unknown", "n/a", "none"):
            item["color"] = color.strip().lower()
        objects[oid] = item
        # Map boxes and alternative tags are clues for selecting a view. Keep
        # them separate from a current observation's actionable attributes.
        fields = (("object_tag", "possible_tags", "bbox_center", "bbox_extent",
                   "caption", "review_status", "evidence") if graph else ("on_id", "evidence", "px"))
        evidence[oid] = {"label": label, **{k: row[k] for k in fields if k in row}}
    return objects, evidence


def map_source(nodes, ref):
    """Keep historical map descriptions out of actionable color and occupancy fields."""
    objects, evidence = _inventory(nodes, graph=True)
    return dict(source_id="map", source_kind="map", scope="related_map_labels_only",
                source_count=len(nodes), evidence_ref=ref, objects=objects, evidence=evidence)


def table_source(source_id, record):
    """Use only model rows from one receipt, never table references or post-hoc hits."""
    objects, evidence = _inventory(record["rows"], graph=False)
    for oid, row in evidence.items():
        # on_id alone can also mean supported on the lid. Require explicit containment.
        parent = row.get("on_id")
        if type(parent) is not int:
            continue
        target = f"o{parent}"
        if target == oid or objects.get(target, {}).get("noun") != "box":
            continue
        phrase = row.get("evidence", "").lower()
        match = _INSIDE.search(phrase)
        if (match and not _UNCERTAIN.search(phrase)
                and evidence[target]["label"].split()[-1] == match.group(1)):
            objects[target]["has_items"] = True
            evidence[target].setdefault("inside_mentions", []).append(oid)
    return dict(source_id=source_id, source_kind="model_observation", scope="all_model_rows",
                frames=record["frames"], model=record["model"], objects=objects,
                evidence_ref=record["receipt_sha256"], evidence=evidence)


def cup_sources(observations):
    """Use independent RGB readings, never the inferred choice or a human label."""
    if observations["scope"] != "offline_fixed_04_phone_rgb":
        raise ValueError("Expected the fixed-camera phone review")
    for trial, data in observations["trials"].items():
        for phase in ("departure", "final"):
            window = data[phase]
            view = window["view"]
            votes = [s for s in window["samples"] if s["view"] != "?"]
            if view == "?":
                continue
            if (view not in ("B0", "0W", "BW", "W0", "0B", "WB")
                    or len(window["samples"]) != 5
                    or len({s["index"] for s in window["samples"]}) != 5
                    or len({s["index"] for s in votes}) < 3
                    or any(s["view"] != view for s in votes)):
                raise ValueError("Unsupported RGB window")
            objects = {}
            for side, code in zip(("left", "right"), view):
                if code != "0":
                    objects[side] = dict(id=side, noun="cup", color={"W": "white", "B": "blue"}[code])
            yield dict(source_id=f"phone_{trial}_{phase}", source_kind="rgb_window", view=view,
                       scope="two_phone_cup_slots", evidence_ref=data["video_sha256"],
                       frames=[s["index"] for s in votes], objects=objects)
