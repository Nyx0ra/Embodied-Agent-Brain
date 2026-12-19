from copy import deepcopy
import json

import pytest

from scene_memory.topagent_inventory import archive_inventory
from scene_memory.topagent_observation_needs import observation_needs
from scene_memory.topagent_relations import review_relations
from scene_memory.v6_log import digest


def frame(*items):
    source = dict(source_kind="coral", source_id="camera", camera_session="cam", frame_id=4,
                  frames=[4], evidence_ref="coral:camera:cam:4", observation_call_id="call4",
                  observation_id="obs4", run_id="run", task_id="task", scene_version=3,
                  device_timestamp_ms=100., map_version="map", synthetic=False,
                  model="unit-test-receipt", receipt_sha256="b" * 64, image_sha256="a" * 64,
                  objects={item["id"]: item for item in items})
    relation_keys = ("evidence_ref", "observation_call_id", "run_id", "task_id", "synthetic",
                     "receipt_sha256", "image_sha256")
    source["relation_evidence"] = dict({key: source[key] for key in relation_keys},
                                       source_kind="visual_review")
    return source


def item(oid, noun, **fields):
    return dict(id=oid, noun=noun, **fields)


def support(oid):
    return dict(object_id=oid, table_id="table", direct=True, contact_visible=True)


def archived(number, *rows):
    return archive_inventory(dict(frames=[number], model="qwen3-vl-plus", receipt_sha256="a" * 64,
                                  rows=[dict(row, boxes={"A": [0, 0, 40, 40]}) for row in rows]))


def test_f11_container_pointer_is_flagged_without_relabeling_light_blue():
    inventory = archived(11, dict(id=1, label="table", color="brown"),
                         dict(id=5, label="cup", color="light blue", on_id=1,
                              evidence="light blue cup inside transparent container"),
                         dict(id=15, label="bowl", color="white", on_id=1,
                              evidence="small white bowl inside transparent container"))
    result = observation_needs(inventory, "02")
    assert result["placement_conflicts"] == ["o5", "o15"]
    assert result["facts"]["brown_table_candidate"]["source"] == "automatic"
    assert result["facts"]["blue_cup_candidate"]["status"] == "missing"
    assert result["facts"]["protected_cup_visible"]["status"] == "missing"
    assert result["status"] == "needs_observation"


def test_f12_visible_white_cup_inside_box_has_no_direct_table_support_or_instance():
    inventory = archived(12, dict(id=1, label="table", color="brown"),
                         dict(id=2, label="container", on_id=1),
                         dict(id=8, label="cup", color="white", on_id=2,
                              evidence="white cup inside transparent container"))
    facts = observation_needs(inventory, "02")["facts"]
    assert facts["white_cup_candidate"]["value"] == "o8"
    assert facts["white_cup_direct_table"]["status"] == "conflict"
    assert facts["white_cup_direct_table"]["followup"]["kind"] == "change_view"
    assert facts["target_instance"]["status"] == "missing"


@pytest.mark.parametrize("new_fields", [dict(frames=[11, 12]), dict(synthetic=True),
                                         dict(source_kind="map")])
def test_map_synthetic_and_paired_inputs_supply_no_camera_facts(new_fields):
    inventory = archived(12, dict(id=8, label="cup", color="white"))
    report = observation_needs(dict(inventory, **new_fields), "02")
    assert all(row["status"] == "missing" and not row["object_ids"] for row in report["facts"].values())


def test_cpu_category_limit_is_distinct_from_in_frame_occlusion_and_appearance():
    inventory = dict(source_kind="archived_rgb", archived=True, evidence_ref="a" * 64,
                     objects={"pink_patch": item("pink_patch", "appearance_region", color="pink")})
    facts = observation_needs(inventory, "05")["facts"]
    assert facts["pink_bowl_candidate"]["object_ids"] == []
    assert facts["rack_candidate"]["reason"] == "detector_category_unsupported"
    assert facts["rack_candidate"]["followup"]["kind"] == "change_recognition_source"
    inventory["objects"]["rack"] = item("rack", "rack", occluded=True)
    rack = observation_needs(inventory, "05")["facts"]["rack_candidate"]
    assert rack["reason"] == "candidate_occluded"
    assert rack["followup"]["kind"] == "change_view"


def shelf_frame():
    data = frame(item("bowl", "bowl", color="pink"), item("table", "table"), item("rack", "rack"))
    data["relation_evidence"].update(support=[support("bowl")], layers=[dict(
        rack_id="rack", layer=2, boundaries_visible=True, fully_visible=True, occupancy="free")])
    return data


def test_linked_manual_shelf_facts_share_the_same_frame_but_do_not_authorize():
    inventory = review_relations(shelf_frame())
    before = deepcopy(inventory)
    report = observation_needs(inventory, "05")
    assert report["status"] == "facts_established"
    assert report["facts"]["pink_bowl_candidate"]["source"] == "automatic"
    assert report["facts"]["bowl_direct_table"]["source"] == "manual"
    assert report["facts"]["layer_2_free"]["source"] == "manual"
    assert inventory == before
    assert not (report["sent"] or report["execution_authorized"] or report["physical_result_verified"])
    json.dumps(report, allow_nan=False)


def test_cpu_appended_surface_can_be_rechecked_without_becoming_a_detection():
    source = shelf_frame()
    source["objects"].pop("rack")
    source.pop("model")
    keys = ("image_sha256", "evidence_ref", "run_id", "task_id", "observation_call_id")
    source.update(image_size=[640, 480], detector_receipt=dict(provider="local_cpu",
                  context={key: source[key] for key in keys}))
    source["receipt_sha256"] = digest(source["detector_receipt"])
    source["relation_evidence"].update(receipt_sha256=source["receipt_sha256"], surfaces=[dict(
        id="rack", noun="rack", bbox_xyxy=[0, 0, 12, 20], review_ref="review42", visible=True)])
    result = observation_needs(review_relations(source), "05")
    assert result["status"] == "facts_established"
    assert result["facts"]["rack_candidate"]["source"] == "manual"


def test_boundary_seen_does_not_make_layer_vacant_and_conflict_survives_projection():
    inventory = shelf_frame()
    inventory["relation_evidence"]["layers"][0]["fully_visible"] = False
    facts = observation_needs(inventory, "05")["facts"]
    assert facts["layer_2_boundaries"]["status"] == "established"
    assert facts["layer_2_free"]["status"] == "missing"
    assert facts["layer_2_free"]["followup"]["kind"] == "change_view"
    inventory["objects"]["box"] = item("box", "box", on="rack", layer=2)
    facts = observation_needs(review_relations(inventory), "05")["facts"]
    assert facts["layer_2_free"]["status"] == "conflict"


@pytest.mark.parametrize("owner", ["relation_evidence", "objects"])
def test_foreign_frame_metadata_never_produces_positive_facts(owner):
    inventory = shelf_frame()
    row = inventory[owner] if owner == "relation_evidence" else inventory[owner]["table"]
    row["image_sha256"] = "c" * 64
    facts = observation_needs(inventory, "05")["facts"]
    assert all(fact["status"] == "missing" and not fact["object_ids"] for fact in facts.values())


def cup_frame(target):
    inventory = frame(item("white", "cup", color="white"), item("blue", "cup", color="blue"),
                      item("table", "table", color="brown"))
    inventory["relation_evidence"]["support"] = [support("white"), support("blue")]
    other = "blue" if target == "white" else "white"
    evidence = {key: inventory[key] for key in ("run_id", "task_id", "observation_id", "image_sha256", "evidence_ref")}
    evidence.update(verified=True, independent_of_executor=True, source_kind="visual_review",
                    object_id=target, table_id="table", same_surface=True, src=0, dst=1,
                    destination_free=True, demo_slots=[target, None, other], interior_visible=True, empty=True,
                    identity_method="physical_marker", identity_ref="marker-in-observation", instance_id="cup-R42")
    return inventory, evidence, other


@pytest.mark.parametrize("target", ["white", "blue"])
def test_mirrored_two_cup_reviews_preserve_the_observed_target_and_protected_cup(target):
    inventory, evidence, other = cup_frame(target)
    report = observation_needs(inventory, "02", cup_evidence=evidence)
    facts = report["facts"]
    assert report["status"] == "facts_established"
    assert facts["target_cup"]["value"] == target
    assert facts["protected_cup_visible"]["value"] == other
    assert facts["center_slot_free"]["status"] == "established"
    assert facts["target_instance"]["value"] == "cup-R42"


def test_bare_cup_verdicts_and_detector_ids_are_not_enough():
    inventory, evidence, _ = cup_frame("white")
    evidence.update(interior_visible=False, instance_id="white", demo_slots=["white", None, "blue"])
    inventory["objects"]["blue_duplicate"] = item("blue_duplicate", "cup", color="blue", occluded=True)
    facts = observation_needs(inventory, "02", cup_evidence=evidence)["facts"]
    assert facts["target_cup_interior_visible"]["status"] == "missing"
    assert facts["target_cup_empty"]["status"] == "missing"
    assert facts["target_instance"]["reason"] == "local_id_or_color_used_as_instance"
    assert facts["blue_cup_candidate"]["status"] == "conflict"
    assert facts["protected_cup_visible"]["status"] == "missing"


def test_wrong_cup_review_call_never_supplies_slots_or_identity():
    inventory, evidence, _ = cup_frame("blue")
    evidence["observation_id"] = "previous"
    facts = observation_needs(inventory, "02", cup_evidence=evidence)["facts"]
    assert facts["blue_cup_candidate"]["status"] == "established"
    assert facts["three_slots"]["reason"] == "unlinked_cup_review"
    assert facts["target_instance"]["status"] == "conflict"
