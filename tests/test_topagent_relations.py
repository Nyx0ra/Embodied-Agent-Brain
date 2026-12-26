"""Real receipt excerpts for the 619 counterexamples; geometry fixtures are unit tests."""
from copy import deepcopy

import pytest

from scene_memory.topagent_relations import review_relations
from scene_memory.topagent_scene import table_source


def table(frame, *rows):
    return table_source(f"F{frame}", dict(rows=[dict(id=1, label="table"), *rows],
                                           frames=[frame], model="qwen3-vl-plus",
                                           receipt_sha256="excerpt"))


def test_f12_no_transitive_support_for_cup_inside_container():
    source = table(12, dict(id=2, label="container", on_id=1),
                   dict(id=8, label="cup", color="white", on_id=2,
                        evidence="white cylindrical cup inside transparent container"))
    original = deepcopy(source)
    result = review_relations(source)
    assert source == original
    assert result["objects"]["o8"]["inside"] == "o2"
    assert result["objects"]["o2"]["has_items"] is True
    assert all("on" not in item for item in result["objects"].values())
    assert result["inventory_scope"] == "semantic_2d_only"
    assert result["archived"] is True


def test_f11_conflict_between_table_pointer_and_container_text():
    result = review_relations(table(11, dict(id=15, label="bowl", on_id=1,
                                             evidence="small white bowl inside transparent container")))
    assert result["relation_review"]["placement"]["o15"] == "conflict"
    assert result["objects"]["o15"] == dict(id="o15", noun="bowl", placement_status="conflict")


def frame():
    identity = dict(run_id="R", task_id="05", observation_call_id="C",
                    evidence_ref="coral:camera:S:5", image_sha256="a" * 64, synthetic=False)
    result = table(1, dict(id=2, label="bowl", on_id=1, color="pink"),
                   dict(id=3, label="rack"), dict(id=4, label="box"))
    result.update(identity, source_kind="coral", source_id="camera", camera_session="S",
                  frame_id=5, frames=[5], inventory_scope="semantic_2d_only")
    result["relation_evidence"] = dict(
        identity, source_kind="rgbd",
        support=[dict(object_id="o2", table_id="o1", contact_visible=True, direct=True)],
        layers=[dict(rack_id="o3", layer=2, boundaries_visible=True, fully_visible=True, occupancy="free")],
        boxes=[dict(box_id="o4", bottom_visible=True, fully_visible=True, occupancy="free")])
    return result


def test_same_frame_review_can_supply_only_explicit_relations():
    result = review_relations(frame())
    assert result["inventory_scope"] == "scene_relations"
    assert result["objects"]["o2"]["on"] == "o1"
    assert result["objects"]["o3"]["free_layers"] == [2]
    assert result["objects"]["o4"]["has_items"] is False
    assert "on" not in result["objects"]["o4"]


def test_unknowns_cannot_pass_via_prefilled_fields():
    row = frame()
    row["objects"]["o2"]["on"] = "o1"
    row["objects"]["o3"]["free_layers"] = [2]
    row["objects"]["o4"]["has_items"] = False
    row["relation_evidence"]["layers"][0]["fully_visible"] = False
    row["relation_evidence"]["boxes"][0]["bottom_visible"] = False
    row["relation_evidence"]["support"][0]["contact_visible"] = False
    result = review_relations(row)
    assert result["inventory_scope"] == "semantic_2d_only"
    assert "on" not in result["objects"]["o2"]
    assert "free_layers" not in result["objects"]["o3"]
    assert "has_items" not in result["objects"]["o4"]


@pytest.mark.parametrize("key,value", [("synthetic", True), ("archived", True), ("run_id", "foreign"),
                                        ("observation_call_id", "stale"), ("image_sha256", "b" * 64),
                                        ("evidence_ref", "other"), ("source_kind", "map")])
def test_cannot_upgrade_using_foreign_or_non_camera_evidence(key, value):
    row = frame()
    row["relation_evidence"][key] = value
    with pytest.raises(ValueError):
        review_relations(row)


def test_refuse_foreign_frame_embedded_in_one_review_or_receipt():
    row = frame()
    row["relation_evidence"]["support"][0]["image_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        review_relations(row)
    row = frame()
    row["frames"] = [4]
    with pytest.raises(ValueError):
        review_relations(row)


def test_contact_and_free_space_do_not_survive_explicitly_obscured_endpoints():
    row = frame()
    row["objects"]["o2"]["clipped"] = True
    row["objects"]["o3"]["visible"] = False
    row["objects"]["o4"]["occluded"] = True
    result = review_relations(row)
    assert result["relation_review"]["placement"]["o2"] == "unknown"
    assert result["relation_review"]["layers"]["o3"]["2"] == "unknown"
    assert result["relation_review"]["boxes"]["o4"] == "unknown"
    assert result["inventory_scope"] == "semantic_2d_only"


@pytest.mark.parametrize("foreign", [dict(clock_id="another"), dict(after_call_id="previous"),
                                    dict(receipt_sha256="b" * 64), dict(independent_of_executor=False)])
def test_single_subrecord_cannot_override_a_valid_frame_link(foreign):
    row = dict(frame(), clock_id="current", after_call_id=None, receipt_sha256="a" * 64)
    row["relation_evidence"]["receipt_sha256"] = row["receipt_sha256"]
    row["relation_evidence"]["boxes"][0].update(foreign)
    with pytest.raises(ValueError, match="Foreign"):
        review_relations(row)


@pytest.mark.parametrize("layer", [2, None, True])
def test_rack_occupant_vetoes_free_even_if_its_layer_unknown(layer):
    row = frame()
    row["objects"]["o4"].update(on="o3", layer=layer)
    result = review_relations(row)
    assert "free_layers" not in result["objects"]["o3"]
    assert result["relation_review"]["layers"]["o3"]["2"] == "conflict"


def test_support_conflicts_and_box_contents_block_free_claims():
    row = frame()
    row["objects"]["o2"]["inside"] = "o4"
    result = review_relations(row)
    assert "on" not in result["objects"]["o2"]
    assert result["objects"]["o4"].get("has_items") is not False
    assert result["relation_review"]["boxes"]["o4"] == "conflict"


def test_f11_text_vetoes_even_explicit_free_box_and_direct_support_claims():
    row = frame()
    row["evidence"]["o2"]["evidence"] = "small white bowl inside transparent container"
    result = review_relations(row)
    assert result["objects"]["o2"]["placement_status"] == "conflict"
    assert "on" not in result["objects"]["o2"]
    assert "has_items" not in result["objects"]["o4"]
    assert result["relation_review"]["boxes"]["o4"] == "conflict"


def test_duplicate_or_wrong_layer_does_not_pass():
    for layer in (True, 0, 2):
        row = frame()
        row["relation_evidence"]["layers"].append(
            dict(row["relation_evidence"]["layers"][0], layer=layer))
        with pytest.raises(ValueError):
            review_relations(row)
