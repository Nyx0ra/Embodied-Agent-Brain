"""Diagnose what one TopAgent observation can establish for 619 tasks 05 and 02."""
import re

from .action_evidence import _id
from .station_frame import CAMERA_KINDS, camera_linked, camera_source
from .topagent_cups import _linked
from .topagent_relations import review_relations
from .v6_chains import _cups, _swap_step
from .v6_log import digest


_FRAME_KEYS = ("run_id", "task_id", "observation_call_id", "evidence_ref", "image_sha256")
_ARCHIVES = ("model_observation", "archived_rgb", "archived_rgbd")
_FLAGS = ("synthetic", "simulated", "preview_only")
_SHELF_FACTS = ("pink_bowl_candidate", "bowl_direct_table", "rack_candidate",
                "layer_2_boundaries", "layer_2_free")
_CUP_FACTS = ("brown_table_candidate", "white_cup_candidate", "blue_cup_candidate",
              "white_cup_direct_table", "blue_cup_direct_table", "three_slots",
              "center_slot_free", "target_cup", "protected_cup_visible",
              "target_cup_interior_visible", "target_cup_empty", "target_instance")


def _fact(status, reason, *, source="unknown", ids=(), value=None, followup=None):
    result = dict(status=status, reason=reason, source=source, object_ids=list(ids))
    if status == "established":
        result["value"] = value
    if followup:
        result["followup"] = followup
    return result


def _next(kind, region, *fields):
    return dict(kind=kind, region=region, fields=list(fields))


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _input_issue(data):
    kind = data.get("source_kind")
    objects = data.get("objects")
    frames = data.get("frames")
    if kind not in (*CAMERA_KINDS, *_ARCHIVES) or any(data.get(k) for k in _FLAGS):
        return "single_camera_observation_required"
    if not isinstance(objects, dict) or any(not isinstance(item, dict) for item in objects.values()):
        return "invalid_inventory"
    if frames is not None and (not isinstance(frames, list) or len(frames) != 1
                               or type(frames[0]) is not int or frames[0] < 0):
        return "single_camera_observation_required"
    if kind in CAMERA_KINDS:
        frame = data.get("frame_id")
        if (data.get("archived") or data.get("synthetic") is not False
                or not all(_id(data.get(k)) for k in (*_FRAME_KEYS, "source_id", "camera_session"))
                or not _sha(data.get("image_sha256")) or type(frame) is not int or frame < 0
                or type(data.get("scene_version")) is not int or data["scene_version"] < 0
                or not camera_linked(data)
                or frames is not None and frames != [frame]):
            return "missing_or_conflicting_frame_link"
        image_hash = data["image_sha256"]
    else:
        if (data.get("archived") is not True or not _sha(data.get("evidence_ref"))
                or kind == "model_observation" and frames is None):
            return "missing_archive_source_link"
        image_hash = data.get("image_sha256", data["evidence_ref"] if kind != "model_observation" else None)
    receipt = data.get("detector_receipt")
    if receipt is not None and (not isinstance(receipt, dict)
            or receipt.get("provider") != "local_cpu" or not isinstance(receipt.get("context"), dict)
            or data.get("receipt_sha256") != digest(receipt)
            or any(receipt["context"].get(k) != data.get(k) for k in (*_FRAME_KEYS, "web_frame_id"))):
        return "missing_or_conflicting_detector_link"
    for oid, item in objects.items():
        if (not _id(oid) or item.get("id", oid) != oid or item.get("object_id", oid) != oid
                or not _id(item.get("noun")) or any(item.get(k) for k in _FLAGS)
                or item.get("source_kind") in ("map", "synthetic", "simulated", "manual_reference")
                or item.get("source_kind") in CAMERA_KINDS and camera_source(item) != camera_source(data)
                or any(key in item and item[key] != data.get(key) for key in
                       ("run_id", "task_id", "observation_call_id", "frame_id", "web_frame_id", "evidence_ref"))
                or "image_sha256" in item and item["image_sha256"] != image_hash):
            return "invalid_or_foreign_object"
    return None


def _project(inventory):
    # cpu_inventory and observation_inventory already apply the projection. Recheck
    # the linked reviewer rows without treating appended surfaces as detections.
    prior = inventory.get("relation_review", {})
    relation = inventory.get("relation_evidence", {})
    if prior and relation.get("surfaces"):
        appended = {row["id"] for row in relation["surfaces"]}
        inventory = dict(inventory, objects={oid: item for oid, item in inventory["objects"].items()
                                             if oid not in appended or "review_ref" not in item})
    data = review_relations(inventory)
    # A previous projection can remove a contradictory parent. Preserve its veto
    # while re-deriving positive facts from the linked rows above.
    for oid, state in prior.get("placement", {}).items():
        if state == "conflict" and oid in data["objects"]:
            data["relation_review"]["placement"][oid] = "conflict"
    for rack, layers in prior.get("layers", {}).items():
        for index, state in layers.items():
            if state == "conflict" and rack in data["objects"]:
                data["relation_review"]["layers"].setdefault(rack, {})[index] = "conflict"
    return data


def _provenance(data, item):
    if item.get("source_kind") == "visual_review":
        return "manual"
    if item.get("source_kind") == "rgbd":
        return "unknown"
    if (data.get("model") or data.get("source_kind") in _ARCHIVES
            or data.get("detector_receipt", {}).get("provider") == "local_cpu"):
        return "automatic"
    return "unknown"


def _relation_provenance(row):
    # RGB-D identifies the input modality. It does not label who read the data.
    return "manual" if row.get("source_kind") == "visual_review" else "unknown"


def _seen(item):
    return item.get("occluded", False) is False and item.get("visible") is not False


def _candidate(data, noun, color=None):
    objects = data["objects"]
    of_kind = [(oid, item) for oid, item in objects.items() if item["noun"] == noun]
    match = [(oid, item) for oid, item in of_kind if color is None or item.get("color") == color]
    visible = [oid for oid, item in match if _seen(item)]
    region = f"{color}_{noun}" if color else noun
    if len(visible) == 1 and len(match) == 1:
        oid, = visible
        return _fact("established", "frame_local_candidate", source=_provenance(data, objects[oid]),
                     ids=visible, value=oid)
    if visible:
        return _fact("conflict", "multiple_matching_candidates", ids=[oid for oid, _ in match],
                     followup=_next("change_view", region, "unambiguous_candidate"))
    if match:
        return _fact("missing", "candidate_occluded", ids=[oid for oid, _ in match],
                     followup=_next("change_view", region, "visible_candidate"))
    cpu = (data.get("detector_receipt", {}).get("provider") == "local_cpu"
           or data.get("source_kind") in ("archived_rgb", "archived_rgbd"))
    if cpu and noun == "rack":
        reason, kind = "detector_category_unsupported", "change_recognition_source"
    elif cpu and noun == "cup":
        reason, kind = "detector_does_not_list_colored_cup_instances", "change_recognition_source"
    elif color and any(not item.get("color") for _, item in of_kind):
        reason, kind = "recognition_output_missing_color", "supply_fields"
    else:
        reason, kind = "no_matching_detection", "change_view"
    return _fact("missing", reason, ids=[oid for oid, _ in of_kind],
                 followup=_next(kind, region, "noun", *(["color"] if color else [])))


def _support(data, subject, surface=None):
    if subject["status"] != "established":
        return _fact("missing", "subject_candidate_required", followup=subject["followup"])
    oid = subject["value"]
    item = data["objects"][oid]
    state = data["relation_review"]["placement"][oid]
    relation = data.get("relation_evidence", {})
    source = _relation_provenance(relation)
    if state in ("inside", "conflict") or item.get("inside") or item.get("held_by"):
        if not any(row["object_id"] == oid for row in relation.get("support", [])):
            source = _provenance(data, item)
        return _fact("conflict", "container_or_support_conflict", source=source, ids=(oid,),
                     followup=_next("change_view", "base_and_table_contact", "support"))
    table_id = item.get("on")
    if state == "direct" and _seen(data["objects"][table_id]):
        if surface is None or surface.get("value") == table_id:
            return _fact("established", "direct_contact_reviewed", source=source,
                         ids=(oid, table_id), value=table_id)
        if surface["status"] == "established":
            return _fact("conflict", "different_support_surface", source=source, ids=(oid, table_id),
                         followup=_next("change_view", "specified_table", "support"))
    if surface is not None and surface["status"] != "established":
        return _fact("missing", "specified_table_candidate_required", ids=(oid,), followup=surface["followup"])
    row = next((r for r in relation.get("support", []) if r["object_id"] == oid), None)
    reason = "support_contact_not_visible" if row and (row.get("occluded") or row.get("contact_visible") is False) else "direct_contact_not_established"
    kind = "change_view" if reason == "support_contact_not_visible" else "review_relation"
    return _fact("missing", reason, ids=(oid,),
                 followup=_next(kind, "base_and_table_contact", "support", "direct", "contact_visible"))


def _layer(data, rack):
    if rack["status"] != "established":
        return tuple(_fact("missing", "rack_candidate_required", followup=rack["followup"]) for _ in range(2))
    oid = rack["value"]
    relation = data.get("relation_evidence", {})
    source = _relation_provenance(relation)
    row = next((r for r in relation.get("layers", []) if r["rack_id"] == oid and r["layer"] == 2), None)
    bounds = bool(row and row.get("boundaries_visible") is True and not row.get("occluded"))
    kind = "change_view" if row and (row.get("boundaries_visible") is False
                                      or row.get("fully_visible") is False or row.get("occluded")) else "review_relation"
    boundary = (_fact("established", "layer_boundaries_visible", source=source, ids=(oid,), value=2)
                if bounds else _fact("missing", "layer_boundaries_not_established", source=source, ids=(oid,),
                                     followup=_next(kind, "rack_layer_2", "boundaries_visible")))
    state = data["relation_review"]["layers"].get(oid, {}).get("2")
    if state == "free":
        vacancy = _fact("established", "layer_vacancy_reviewed", source=source, ids=(oid,), value=True)
    elif state in ("conflict", "occupied"):
        vacancy = _fact("conflict", "layer_occupied_or_conflicting", source=source, ids=(oid,),
                        followup=_next("review_relation", "rack_layer_2", "occupancy"))
    else:
        vacancy = _fact("missing", "layer_vacancy_not_established", source=source, ids=(oid,),
                        followup=_next(kind, "rack_layer_2", "boundaries_visible", "fully_visible", "occupancy"))
    return boundary, vacancy


def _shelf_facts(data):
    bowl = _candidate(data, "bowl", "pink")
    rack = _candidate(data, "rack")
    boundaries, vacancy = _layer(data, rack)
    return dict(pink_bowl_candidate=bowl, bowl_direct_table=_support(data, bowl), rack_candidate=rack,
                layer_2_boundaries=boundaries, layer_2_free=vacancy)


def _cup_parts(data, evidence, candidates, supports):
    slots_next = _next("review_relation", "three_slots_on_brown_table", "demo_slots", "destination_free")
    interior_next = _next("change_view", "target_cup_rim_and_inner_base", "interior_visible", "empty")
    instance_next = _next("supply_fields", "target_cup", "instance_id", "identity_method", "identity_ref")
    facts = {key: _fact("missing", "linked_cup_review_required", followup=next_step)
             for key, next_step in (("three_slots", slots_next), ("center_slot_free", slots_next),
                                    ("target_cup", slots_next), ("protected_cup_visible", slots_next),
                                    ("target_cup_interior_visible", interior_next),
                                    ("target_cup_empty", interior_next), ("target_instance", instance_next))}
    if not evidence:
        return facts
    obs = dict(data=data, observation_id=data.get("observation_id"), after_call=data.get("observation_call_id"),
               scene_version=data.get("scene_version"))
    if not _id(data.get("map_version")):
        return {key: _fact("missing", "unversioned_cup_observation",
                           followup=_next("supply_fields", "same_frame", "map_version")) for key in facts}
    if (not _linked(obs, evidence, data.get("run_id"), data.get("task_id"))
            or any(key in evidence and evidence[key] != data.get(key) for key in
                   ("observation_call_id", "scene_version", "receipt_sha256", "map_version", "after_call_id",
                    "frame_id", "web_frame_id", "camera_session"))):
        return {key: dict(fact, status="conflict", reason="unlinked_cup_review") for key, fact in facts.items()}
    source = _relation_provenance(evidence)
    selected = evidence.get("object_id")
    if not _id(selected) or all(fact.get("value") != selected for fact in candidates.values()):
        selected = None
    if selected is not None:
        interior_visible = evidence.get("interior_visible") is True
        if interior_visible:
            facts["target_cup_interior_visible"] = _fact("established", "linked_rim_and_interior_review",
                                                          source=source, ids=(selected,), value=True)
            if type(evidence.get("empty")) is bool:
                facts["target_cup_empty"] = (
                    _fact("established", "empty_cup_reviewed", source=source, ids=(selected,), value=True)
                    if evidence["empty"] else _fact("conflict", "contents_present", source=source,
                                                    ids=(selected,), followup=interior_next))
            else:
                facts["target_cup_empty"] = _fact("missing", "missing_contents_verdict", source=source,
                                                  ids=(selected,), followup=_next("supply_fields", "target_cup", "empty"))
        instance = evidence.get("instance_id")
        if _id(instance):
            if instance in data["objects"] or instance in candidates:
                facts["target_instance"] = _fact("conflict", "local_id_or_color_used_as_instance", source=source,
                                                 ids=(selected,), followup=instance_next)
            elif (evidence.get("identity_method") in ("physical_marker", "independent_review")
                  and _id(evidence.get("identity_ref"))):
                facts["target_instance"] = _fact("established", "linked_physical_instance_review", source=source,
                                                 ids=(selected,), value=instance)
    slots = _cups(evidence.get("demo_slots"), slots=True)
    src, dst = evidence.get("src"), evidence.get("dst")
    reference = _cups(evidence.get("reference_slots"), slots=True)
    # The first snapshot can describe a vacancy before a second table
    # has been reviewed. Subsequent moves must follow the saved orientation.
    transition = ((0, 1) if reference is None else _swap_step(reference, slots))
    if (not slots or type(src) is not int or type(dst) is not int or (src, dst) != transition
            or slots[src] not in candidates or slots[3 - src - dst] not in candidates):
        facts["three_slots"] = _fact("missing", "three_slot_boundaries_or_roles_unverified", source=source,
                                     followup=slots_next)
        return facts
    target, protected = slots[src], slots[3 - src - dst]
    oid, other = candidates[target].get("value"), candidates[protected].get("value")
    if (not oid or not other or supports[target]["status"] != "established"
            or supports[protected]["status"] != "established"):
        facts["three_slots"] = _fact("missing", "cup_candidates_or_support_required", source=source,
                                     followup=slots_next)
        return facts
    table = supports[target]["value"]
    if (oid != selected or table != evidence.get("table_id") or table != supports[protected]["value"]
            or evidence.get("same_surface") is not True):
        facts["three_slots"] = _fact("conflict", "cup_or_table_endpoint_conflict", source=source,
                                     ids=(oid, other), followup=slots_next)
        return facts
    facts.update(three_slots=_fact("established", "table_slot_review", source=source, ids=(oid, other),
                                   value=list(slots)),
                 target_cup=_fact("established", "observed_source_slot", source=source, ids=(oid,), value=oid),
                 protected_cup_visible=_fact("established", "visible_cup_in_preserved_slot", source=source,
                                             ids=(other,), value=other))
    key = "center_slot_free"
    if dst != 1:
        facts["destination_slot_free"] = facts.pop(key)
        key = "destination_slot_free"
    if slots[dst] is not None or evidence.get("destination_free") is False:
        facts[key] = _fact("conflict", "destination_occupied_or_blocked", source=source,
                           ids=(table,), followup=slots_next)
    elif evidence.get("destination_free") is True:
        facts[key] = _fact("established", "destination_vacancy_reviewed", source=source,
                           ids=(table,), value=True)
    return facts


def _cup_facts(data, evidence):
    table = _candidate(data, "table", "brown")
    candidates = {color: _candidate(data, "cup", color) for color in ("white", "blue")}
    supports = {color: _support(data, candidate, table) for color, candidate in candidates.items()}
    return dict(brown_table_candidate=table, **{f"{color}_cup_candidate": fact for color, fact in candidates.items()},
                **{f"{color}_cup_direct_table": fact for color, fact in supports.items()},
                **_cup_parts(data, evidence, candidates, supports))


def observation_needs(inventory, task, *, cup_evidence=None):
    """Report observation facts only, using frame-local IDs unless separately reviewed.

    Use the saved-frame inventory producers or the archival observation reader.
    For 02, cup_evidence optionally uses the existing review_cup_step evidence
    with the host's observation_id attached to the inventory by the caller. The
    existing cup binding fields interior_visible, identity_method and identity_ref
    distinguish visibility and physical identity from a bare verdict or label.
    Even established facts do not authorize an action or verify its result.
    """
    if task not in ("02", "05"):
        raise ValueError("Expected task '02' or '05'")
    if not isinstance(inventory, dict) or cup_evidence is not None and not isinstance(cup_evidence, dict):
        raise ValueError("Expected observation and review objects")
    issue = _input_issue(inventory)
    conflicts = []
    if not issue:
        try:
            projected = _project(inventory)
        except (KeyError, TypeError, ValueError, AttributeError):
            issue = "invalid_or_foreign_relation_evidence"
    if issue:
        facts = {key: _fact("missing", issue,
                            followup=_next("supply_fields", "same_frame", "source_link", "inventory"))
                 for key in (_SHELF_FACTS if task == "05" else _CUP_FACTS)}
    else:
        facts = _shelf_facts(projected) if task == "05" else _cup_facts(projected, cup_evidence)
        conflicts = [oid for oid, state in projected["relation_review"]["placement"].items()
                     if state == "conflict"]
    followups = [dict(fact=key, **value["followup"]) for key, value in facts.items() if "followup" in value]
    return dict(task=task, status="needs_observation" if followups else "facts_established",
                observation={key: inventory[key] for key in (*_FRAME_KEYS, "source_kind", "source_id", "frame_id", "web_frame_id",
                                                             "frames", "receipt_sha256", "archived", "model",
                                                             "observation_id", "scene_version", "after_call_id")
                             if key in inventory},
                facts=facts, followups=followups, placement_conflicts=conflicts,
                execution_authorized=False, sent=False, physical_result_verified=False)
