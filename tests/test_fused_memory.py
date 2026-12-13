"""S7 fusion memory contract tests; model fixtures are synthetic, not B replay results."""

import json

import pytest
from pydantic import ValidationError

from core.fusion_contracts import FusedSnapshot
from scene_memory import Fact, Relation, SceneMemory


def fused_payload(count=2):
    observations = [
        dict(observation_id=f"0000{i}", frame_index=i, observed_at_ns=None,
             rgb_ref=f"rgb:{i}", depth_ref=f"depth:{i}", mask_ref=f"mask:{i}",
             pose_ref=f"pose:{i}") for i in range(2)
    ]
    objects = [
        dict(object_id=f"session-a/track-{i+1:06d}", label="chair",
             bbox_center=[float(i), 0.0, 1.0], bbox_extent=[0.3, 0.2, 0.1],
             evidence_refs=[f"manual-mask:{i}"],
             support_observation_ids=[observations[i]["observation_id"]],
             support_point_count=300 + i, voxel_count=200 + i)
        for i in range(count)
    ]
    return dict(
        schema_version="fusion.v1", dataset_id="synthetic-test-only",
        session_id="session-a", map_version="fixture-v1", region_id="room-a",
        observation_id="five-frame-window", observed_at_ns=None, time_basis="unknown",
        timestamp_source="unknown-in-rendered-sample", coordinate_frame="dataset_world",
        length_unit="m", source_kind="public_rendered_manual_mask",
        identity_scope="session_local", status="ok", calibration_id="dataset-k",
        calibration_source="dataset-reference", pose_source="dataset-trajectory",
        calibration_status="dataset_reference", geometry_scope="observed_surface_only",
        feature_kind="none", association_mode="geometry", voxel_size_m=0.02,
        observations=observations, objects=objects)


def memory(count=2, facts=None, relations=None):
    return SceneMemory.from_fused_snapshot(
        fused_payload(count), facts=facts or [], relations=relations or [])


def test_fused_entry_preserves_provenance_in_ambiguous_and_ready_payloads():
    m = memory()
    ambiguous = m.query_context({"target_label": "chair"}, "room-a", 20000)
    assert ambiguous.status == "ambiguous"
    assert len(ambiguous.candidate_ids) == 2
    metadata = json.loads(ambiguous.context_json())["snapshot_metadata"]
    assert metadata["observed_at_ns"] is None
    assert metadata["source_kind"] == "public_rendered_manual_mask"
    assert metadata["coordinate_frame"] == "dataset_world"
    assert metadata["identity_scope"] == "session_local"
    assert metadata["geometry_scope"] == "observed_surface_only"
    assert metadata["observations"][0]["observed_at_ns"] is None
    assert metadata["object_provenance"]["session-a/track-000001"] == {
        "support_observation_ids": ["00000"], "support_point_count": 300,
        "voxel_count": 200, "evidence_refs": ["manual-mask:0"]}
    ready = m.query_context({"target_id": "session-a/track-000001"}, "room-a", 20000)
    assert ready.status == "ready"
    assert ready.objects[0].bbox_extent == (0.3, 0.2, 0.1)
    assert len(ready.context_json().encode("utf-8")) == ready.utf8_bytes


def test_unknown_color_skill_and_budget_remain_honest():
    m = memory(count=1)
    missing = m.query_context({"target_label": "chair", "attributes": {"color": "white"}}, "room-a", 20000)
    assert missing.status == "missing_facts" and missing.unknown_fields == ("color",)
    skill = m.query_context({"target_label": "chair", "required_capabilities": ["grasp"]}, "room-a", 20000)
    assert skill.status == "unsupported_capability" and skill.needs_followup is False
    small = m.query_context({"target_label": "chair"}, "room-a", 1)
    assert small.status == "needs_more_budget" and small.needs_followup


def test_fused_entry_reuses_fact_relation_validation():
    good = Fact("color-1", "session-a/track-000001", "color", "white", ("manual:1",))
    with pytest.raises(ValueError, match="duplicate fact id"):
        memory(facts=[good, good])
    with pytest.raises(ValueError, match="fact subject outside snapshot"):
        memory(facts=[Fact("bad", "outside", "color", "white", ("manual:1",))])
    with pytest.raises(ValueError, match="relation endpoint outside snapshot"):
        memory(relations=[Relation("session-a/track-000001", "next-to", "outside", ("manual:1",))])


def test_fused_entry_validates_contract_and_old_entry_rejects_it():
    payload = fused_payload(1)
    with pytest.raises(ValueError, match="unsupported stage schema_version"):
        SceneMemory.from_snapshot(payload, facts=[], relations=[])
    bad = fused_payload(1)
    bad["objects"][0]["support_observation_ids"] = ["missing-frame"]
    with pytest.raises(ValidationError):
        SceneMemory.from_fused_snapshot(bad, facts=[], relations=[])
    with pytest.raises(ValidationError):
        FusedSnapshot.model_validate({**payload, "source_kind": "model_prediction"})
