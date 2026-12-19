"""Contract checks only. No scene observations or hardware claims."""
import pytest

from scene_memory.topagent_shelf import QUERIES, review_shelf
from scene_memory.topagent_skills import SHELF


@pytest.fixture
def sample():
    provenance = dict(source_id="one", source_kind="test", evidence_ref="test-frame",
                      observation_id="one:o1", scene_version=1)
    source = dict(provenance, objects={
        "b": dict(id="b", noun="bowl", color="pink", on="t"),
        "t": dict(id="t", noun="table"),
        "r": dict(id="r", noun="rack", free_layers=[1, 2]),
    })
    results = [dict(provenance, query=q, status="ready", candidate_ids=[oid],
                    selected_object_id=oid, needs_followup=False)
               for q, oid in zip(QUERIES, ("b", "r"))]
    catalog = {SHELF: dict(configured=True, instruction_matches=True, release_step=40000,
                           simulation_tools=["shelve_bowl"])}
    return source, results, catalog


def test_preview_only_when_same_scene_and_skill(sample):
    review = review_shelf(*sample)
    assert review["selection"] == {"task": SHELF, "step": 40000}
    assert not review["sent"] and not review["execution_authorized"]
    sample[2][SHELF]["instruction_matches"] = False
    assert review_shelf(*sample)["selection"] is None


@pytest.mark.parametrize("scope", ["semantic_2d_only", "appearance_only", "unrecognized"])
def test_image_proposals_cannot_supply_relations(sample, scope):
    sample[0]["inventory_scope"] = scope
    review = review_shelf(*sample)
    assert review["selection"] is None and "independent_support_and_layer_evidence" in review["missing"]


@pytest.mark.parametrize("change", [
    {"scene_version": True}, {"scene_version": 2}, {"observation_id": "other"},
    {"evidence_ref": "another-image"}, {"source_id": "another-session"},
])
def test_never_join_different_observations(sample, change):
    sample[1][1].update(change)
    with pytest.raises(ValueError, match="Foreign"):
        review_shelf(*sample)


@pytest.mark.parametrize("layers", [None, [1], [2.0], [True, 2], [2, 2]])
def test_whole_rack_free_cannot_replace_layer_free(sample, layers):
    sample[0]["objects"]["r"].update(free=True, free_layers=layers)
    result = review_shelf(*sample)
    assert result["selection"] is None and result["missing"] == ["layer_2_free"]


def test_bowl_already_on_rack_and_conflicting_free_layers(sample):
    sample[0]["objects"]["b"].update(on="r", layer=2)
    result = review_shelf(*sample)
    assert result["missing"] == ["table_support", "layer_2_occupancy_conflict"]
    assert result["selection"] is None


def test_unique_candidate_without_confirmed_binding_cannot_generate_preview(sample):
    sample[1][0].update(selected_object_id=None, needs_followup=True, status="missing_facts")
    result = review_shelf(*sample)
    assert result["missing"] == ["pink_bowl_on_table"] and result["selection"] is None


def test_combined_image_receipts_are_not_same_frame(sample):
    sample[0]["frames"] = [11, 12]
    with pytest.raises(ValueError, match="single"):
        review_shelf(*sample)
