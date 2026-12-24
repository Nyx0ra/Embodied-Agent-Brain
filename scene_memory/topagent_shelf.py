"""Read-only second-shelf preflight for the pink-bowl instruction, not all of 05."""
from .station_frame import camera_linked
from .topagent_skills import DOCUMENTED, SHELF


QUERIES = (dict(target_label="bowl", attributes={"color": "pink"}), dict(target_label="rack"))
PINK_PROFILE_ID = "ff3f24986a34b55b936c2ef06f43911cf3033c6561295960ffe7e31326b60953"


def appearance_regions(jpeg, profile):
    """Extract image-local search regions. Neither a unique colour nor overlap assigns a noun."""
    from io import BytesIO

    import numpy as np
    from PIL import Image

    from .bowl_tracking import prop_regions

    result = profile(jpeg)
    if result["reason"] == "reference_is_not_an_observation":
        raise ValueError("Cannot inspect the reference as a shelf observation")
    with Image.open(BytesIO(jpeg), formats=["JPEG", "PNG"]) as image:
        boxes = prop_regions(np.asarray(image), profile)
    # The two existing cues use the same colour reference. Keep their provenance
    # separate and never vote two overlapping windows into a confirmed object.
    regions = {}
    for method, windows in (("appearance", [c["bbox_xyxy"] for c in result["candidates"]]),
                            ("prop", boxes)):
        for i, window in enumerate(windows):
            key = f"{method}_{i}"
            regions[key] = dict(id=key, noun="appearance_region", method=method,
                                bbox_xyxy=list(window), image_sha256=result["image_sha256"])
    return dict(scope="appearance_only", image_sha256=result["image_sha256"],
                width=result["width"], height=result["height"], profile_id=result["profile_id"],
                appearance_status=result["status"], regions=regions)


def semantic_regions(jpeg, detector, cues=None, *, raw_dir=None):
    """Conservative, image-local 2D inventory. No support, shelf or occupancy from boxes."""
    results = detector.inspect(jpeg, include_context=True, raw_dir=raw_dir)
    return semantic_inventory(jpeg, results, cues)


def semantic_inventory(jpeg, results, cues=None):
    """Project trusted, same-image detector outputs, including frozen CPU replays."""
    from hashlib import sha256
    from .tabletop_semantics import MODEL_SHA, _iou

    digest = sha256(jpeg).hexdigest()
    if cues is not None and (cues.get("image_sha256") != digest or cues.get("scope") != "appearance_only"):
        raise ValueError("Appearance results belong to another image")
    objects, exclusions = {}, []
    for label, row in results.items():
        if (row["image_sha256"] != digest or row["model_sha256"] != MODEL_SHA or row["target_label"] != label
                or row["scope"] != "semantic_2d_only"):
            raise ValueError("Detector results belong to another image or target")
        if label not in ("bowl", "cup", "bottle", "table", "screen") or row["status"] != "unique":
            continue
        candidate, = row["candidates"]
        key = f"{label}_1"
        objects[key] = dict(id=key, noun=label, bbox_xyxy=candidate["bbox_xyxy"],
                            image_sha256=digest, scores=candidate["scores"])

    # Overlap can flag a display conflict, never prove what is physically in front.
    if "screen_1" in objects:
        screen = results["screen"]["candidates"][0]
        def inside(box):
            x, y, r, b = box
            return all(u <= x and v <= y and r <= s and b <= t for u, v, s, t in
                       (screen["bbox_xyxy"], screen["reflected_box"]))
        for key, item in list(objects.items()):
            if key != "screen_1" and inside(item["bbox_xyxy"]):
                exclusions.append(key)
                del objects[key]
        if cues:
            exclusions.extend(k for k, item in cues["regions"].items() if inside(item["bbox_xyxy"]))
    if ("bowl_1" in objects and cues and cues.get("profile_id") == PINK_PROFILE_ID
            and cues["appearance_status"] == "unique"
            and "appearance_0" not in exclusions):
        bowl = results["bowl"]["candidates"][0]
        region = cues["regions"]["appearance_0"]
        if (region["image_sha256"] == digest and all(_iou(region["bbox_xyxy"], bowl[k]) >= .5
                                                    for k in ("bbox_xyxy", "reflected_box"))):
            objects["bowl_1"]["color"] = "pink"
    # A label repeated in a later photo does not identify the same physical object.
    scoped = {}
    for key, obj in objects.items():
        oid = f"{key}_{digest[:16]}"
        scoped[oid] = dict(obj, id=oid)
    return dict(scope="semantic_2d_only", image_sha256=digest, objects=scoped,
                screen_conflicts=exclusions, detections=results)


def review_shelf(source, bindings, catalog):
    """Check host results against one inventory. Never infer an empty layer from silence."""
    if (source.get("source_kind") == "dexhand" or "web_frame_id" in source
            or str(source.get("evidence_ref")).startswith("dexhand:")):
        if not camera_linked(source) or source.get("archived") or source.get("preview_only"):
            raise ValueError("Invalid DexHand observation")
    if (source["source_kind"] in {"map", "synthetic", "simulated", "manual_reference"}
            or source.get("synthetic") or source.get("simulated") or len(source.get("frames", ())) > 1):
        raise ValueError("Expected a single external observation")
    if len(bindings) != 2:
        raise ValueError("Expected bowl and rack results")
    first = bindings[0]
    obs, version = first["observation_id"], first["scene_version"]
    if (type(version) is not int or version < 0 or not isinstance(obs, str) or not obs.strip()
            or type(source.get("scene_version", version)) is not int
            or source.get("scene_version", version) != version or source.get("observation_id", obs) != obs):
        raise ValueError("Invalid observation identity")
    items = source["objects"]
    missing, ids = [], {}
    for query, result in zip(QUERIES, bindings):
        if (result["query"] != query or result["observation_id"] != obs
                or type(result["scene_version"]) is not int or result["scene_version"] != version
                or any(not source[k] or result[k] != source[k]
                       for k in ("source_id", "source_kind", "evidence_ref"))):
            raise ValueError("Foreign or stale binding")
        role, oid = query["target_label"], result["selected_object_id"]
        if (result["status"] != "ready" or result["needs_followup"] is not False
                or not oid or result["candidate_ids"] != [oid]):
            missing.append("pink_bowl_on_table" if role == "bowl" else "rack_and_layer_2")
            continue
        item = items[oid]
        if (item["id"] != oid or item["noun"] != role or item.get("synthetic") or item.get("simulated")
                or any(item.get(k) != v for k, v in query.get("attributes", {}).items())):
            raise ValueError("Binding conflicts with inventory")
        ids[role] = oid

    if "bowl" in ids:
        bowl = items[ids["bowl"]]
        support = items.get(bowl.get("on"), {})
        if (support.get("noun") != "table" or support.get("id") != bowl.get("on")
                or support.get("synthetic") or support.get("simulated")
                or bowl.get("inside") or bowl.get("held_by")):
            missing.append("table_support")
    if "rack" in ids:
        rack = ids["rack"]
        layers = items[rack].get("free_layers")
        if (not isinstance(layers, list) or not all(type(n) is int and n > 0 for n in layers)
                or len(set(layers)) != len(layers) or 2 not in layers):
            missing.append("layer_2_free")
        elif any((obj.get("on") == rack or obj.get("inside") == rack)
                 and (type(obj.get("layer")) is not int or obj["layer"] < 1 or obj["layer"] == 2)
                 for obj in items.values()):
            missing.append("layer_2_occupancy_conflict")

    entry = catalog.get(SHELF, {})
    if "inventory_scope" in source and source["inventory_scope"] != "scene_relations":
        missing.append("independent_support_and_layer_evidence")
    step = DOCUMENTED[SHELF]
    if (entry.get("configured") is not True or entry.get("instruction_matches") is not True
            or type(entry.get("release_step")) is not int or entry["release_step"] != step
            or "shelve_bowl" not in entry.get("simulation_tools", ())):
        missing.append("skill_catalog")
    return dict(source_id=source["source_id"], evidence_ref=source["evidence_ref"],
                observation_id=obs, scene_version=version, bound=ids, layer=2, missing=missing,
                selection=None if missing else dict(task=SHELF, step=step),
                execution_authorized=False, sent=False, physical_result_verified=False)
