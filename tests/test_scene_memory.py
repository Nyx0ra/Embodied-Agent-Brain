import json
from pathlib import Path

import pytest

from scene_memory import SceneMemory, Fact, Relation


ROOT = Path(__file__).parent / "fixtures" / "scene_memory"


def load_memory():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    ext = json.loads((ROOT / "extensions.json").read_text(encoding="utf-8"))
    return SceneMemory.from_snapshot(
        payload,
        relations=[Relation(**item) for item in ext["relations"]],
        facts=[Fact(**item) for item in ext["facts"]],
    )


def test_evidence_description_keeps_geometry_and_unknowns():
    memory = load_memory()
    description = memory.describe("fixture/frame-1/1")
    assert description.object_id == "fixture/frame-1/1"
    assert description.observation_id == "frame-1"
    assert description.map_version == "fixture-v1"
    assert description.schema_version == "stage1.v1"
    assert description.coordinate_frame == "camera_optical"
    assert description.length_unit == "m"
    assert description.identity_scope == "frame_local"
    assert description.source_kind == "manual_fixture"
    assert description.bbox_extent == (1.0, 0.5, 0.0)
    assert description.evidence_refs == ("manual:desk-1",)
    assert "color" in description.unknown_fields
    assert "graspable" in description.unknown_fields


def test_ambiguous_same_class_does_not_select_by_id():
    result = load_memory().query_context({"target_label": "cup", "required_fact_ids": []}, "room-a", 10000)
    assert result.status == "ambiguous"
    assert set(result.candidate_ids) == {"fixture/frame-1/2", "fixture/frame-1/3"}
    assert result.selected_object_id is None


def test_relation_closure_and_protection_are_present():
    result = load_memory().query_context({"target_id": "fixture/frame-1/2"}, "room-a", 10000)
    assert result.status == "ready"
    assert {o.object_id for o in result.objects} >= {"fixture/frame-1/1", "fixture/frame-1/2", "fixture/frame-1/4"}
    assert "protect-plant" in {f.fact_id for f in result.facts}


def test_budget_returns_whole_failure_without_dropping_protection():
    result = load_memory().query_context({"target_id": "fixture/frame-1/2"}, "room-a", 1)
    assert result.status == "needs_more_budget"
    assert result.objects == ()
    assert "protect-plant" in result.missing_fact_ids
    assert result.needs_followup


def test_unsupported_capability_never_generates_action():
    result = load_memory().query_context({"target_id": "fixture/frame-1/2", "required_capabilities": ["grasp"]}, "room-a", 10000)
    assert result.status == "unsupported_capability"
    assert "grasp" in result.missing_capabilities
    assert not hasattr(result, "actions")


def test_missing_target_and_evidence_free_attribute():
    memory = load_memory()
    assert memory.query_context({"target_label": "lamp"}, "room-a", 10000).status == "target_missing"
    result = memory.query_context({"target_id": "fixture/frame-1/2", "required_attributes": ["color"]}, "room-a", 10000)
    assert result.status == "missing_facts"
    assert "color" in result.unknown_fields
    ambiguous = memory.query_context({"target_label": "cup", "required_attributes": ["color"]}, "room-a", 10000)
    assert ambiguous.status == "ambiguous"
    assert "color" in ambiguous.unknown_fields


def test_invalid_schema_version_rejected():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    payload["schema_version"] = "stage1.v0"
    with pytest.raises(ValueError):
        SceneMemory.from_snapshot(payload, relations=[], facts=[])


def test_budget_counts_exact_context_payload_bytes():
    memory = load_memory()
    task = {"target_id": "fixture/frame-1/2"}
    result = memory.query_context(task, "room-a", 10000)
    actual = len(result.context_json().encode("utf-8"))
    assert result.utf8_bytes == actual
    assert memory.query_context(task, "room-a", actual - 1).status == "needs_more_budget"
    assert memory.query_context(task, "room-a", actual).status == "ready"


def test_attribute_evidence_disambiguates_same_class():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    red = Fact("red-cup", "fixture/frame-1/2", "color", "red", ("manual:red-cup",))
    blue = Fact("blue-cup", "fixture/frame-1/3", "color", "blue", ("manual:blue-cup",))
    memory = SceneMemory.from_snapshot(payload, relations=[], facts=[red, blue])
    result = memory.query_context({"target_label": "cup", "attributes": {"color": "red"}}, "room-a", 10000)
    assert result.status == "ready"
    assert result.selected_object_id == "fixture/frame-1/2"
    assert result.facts == (red,)


def test_blank_evidence_is_rejected():
    with pytest.raises(ValueError):
        Fact("x", "fixture/frame-1/2", "color", "red", (" ",))


def test_empty_snapshot_does_not_fabricate_target():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    payload["status"] = "empty"
    payload["objects"] = []
    result = SceneMemory.from_snapshot(payload, relations=[], facts=[]).query_context({"target_label": "cup"}, "room-a", 10000)
    assert result.status == "target_missing"


def test_attribute_request_on_single_candidate_requires_matching_evidence():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    memory = SceneMemory.from_snapshot(payload, relations=[], facts=[])
    result = memory.query_context({"target_id": "fixture/frame-1/2", "attributes": {"color": "red"}}, "room-a", 10000)
    assert result.status == "missing_facts"
    assert result.needs_followup
    assert "color" in result.unknown_fields
    red = Fact("red-cup", "fixture/frame-1/2", "color", "red", ("manual:red",))
    memory = SceneMemory.from_snapshot(payload, relations=[], facts=[red])
    result = memory.query_context({"target_id": "fixture/frame-1/2", "attributes": {"color": "blue"}}, "room-a", 10000)
    assert result.status != "ready"


def test_context_retains_coordinate_labels_with_geometry():
    result = load_memory().query_context({"target_id": "fixture/frame-1/2"}, "room-a", 10000)
    context = json.loads(result.context_json())
    item = context["objects"][0]
    assert context["snapshot_metadata"]["coordinate_frame"] == "camera_optical"
    assert item["schema_version"] == "stage1.v1"
    assert item["coordinate_frame"] == "camera_optical"
    assert item["length_unit"] == "m"
    assert item["identity_scope"] == "frame_local"


def test_conflicting_attribute_evidence_cannot_bind_single_or_multiple_candidates():
    payload = json.loads((ROOT / "snapshot.json").read_text(encoding="utf-8"))
    red = Fact("red-cup", "fixture/frame-1/2", "color", "red", ("manual:red",))
    blue = Fact("blue-cup", "fixture/frame-1/2", "color", "blue", ("manual:blue",))
    other = Fact("other-cup", "fixture/frame-1/3", "color", "green", ("manual:green",))
    memory = SceneMemory.from_snapshot(payload, relations=[], facts=[red, blue, other])
    assert memory.query_context({"target_id": "fixture/frame-1/2", "attributes": {"color": "red"}}, "room-a", 10000).status == "attribute_conflict"
    assert memory.query_context({"target_label": "cup", "attributes": {"color": "red"}}, "room-a", 10000).status != "ready"
