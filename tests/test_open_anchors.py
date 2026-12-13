"""Synthetic graph-only controls for open search. No model or field data."""
from copy import deepcopy
import json

import pytest

from scene_memory.household_grounding import TableScene
from scene_memory.open_anchors import parent_review_ids, review_anchors


def node(tag, *, key=7, z=.55, **changes):
    return dict(dict(id=key, object_tag=tag, caption="Likely a tabletop. Prior answer: bowl here.",
                     possible_tags=["tabletop"], bbox_center=[0, 0, z], bbox_extent=[.4, .3, .1]), **changes)


def inputs(*nodes, floor=0):
    meta = dict(scene_id="demo", coordinate_frame="map", up_axis="z", unit="metre")
    scene = TableScene.from_json(json.dumps(nodes).encode(), b"[]", json.dumps(meta).encode(),
                                 floor_z_m=floor, min_table_height_m=.3)
    anchors = [dict(anchor_id=n["id"], label=n["object_tag"], region="room") for n in nodes]
    return scene, anchors


def part(scene, n, **changes):
    raw = dict(entity_type="object_part", is_complete_object=False, object_tag=n["object_tag"],
               caption=n["caption"], possible_tags=n["possible_tags"], parent_object_tag="furniture",
               confidence=.85)
    raw.update(changes)
    return dict(scene_digest=scene.digest, source_ref="map/caption.json",
                record=dict(id=n["id"], semantic_schema_version=2, status="SUCCESS", qwen=raw))


def test_keep_parent_lookup_separate_from_direct_candidates():
    scene, anchors = inputs(
        node("furniture_leg", key=78), node("桌边", key=1, entity_type="object_part", is_complete_object=False),
        node("table leg", key=2, active=False), node("desk leg", key=3, alias_of=1),
        node("furniture leg", key=4, z=-.1), node("table edge", key=5, bbox_extent=[1, 0, 1]),
        node("chair", key=6), node("fragment", key=7, possible_tags=["table leg"]),
        node("leg", key=8), node("table leg", key=9, uncertainty_reason="unclear"),
        node("table leg", key=10))
    rows = review_anchors(scene, anchors[:-1])
    assert parent_review_ids(scene, rows) == [78, 1]
    assert [r["anchor_id"] for r in rows if r["eligible"]] == [6]


def test_only_review_host_order_without_promoting_guesses_or_leaking_history():
    scene, anchors = inputs(node("table"), node("wooden surface fragment", key=2),
                            node("TV stand", key=4), node("sofa", key=5))
    offered = [dict(anchors[i], selected=True) for i in (2, 1, 0)]
    original = deepcopy(offered)
    rows = review_anchors(scene, offered)
    assert offered == original and [r["anchor_id"] for r in rows] == [4, 2, 7]
    assert [r["eligible"] for r in rows] == [True, False, True]
    for r in rows:
        assert r["entity_type"] is r["is_complete_object"] is None
        assert "unknown" in r["description"] and "0.600 m" in r["description"]
        assert "tabletop" not in r["description"] and "bowl" not in r["description"]
        assert "selected" not in r and "verdict" not in r


@pytest.mark.parametrize("tag", ["floor", "wooden floor", "地面", "凳子", "矮凳", "沙发", "coffee table", "茶几"])
def test_low_support_or_floor_is_still_an_open_search_opportunity(tag):
    scene, anchors = inputs(node(tag, z=1.05), floor=1.)
    row, = review_anchors(scene, anchors)
    assert row["eligible"] and row["top_z_m"] == pytest.approx(1.1)


def test_only_one_way_host_floor_review_and_preserve_original_label_for_evidence():
    n = node("tabletop", z=.03)
    scene, anchors = inputs(n)
    assert not review_anchors(scene, anchors)[0]["eligible"]
    corrected = [dict(anchors[0], label="floor")]
    row, = review_anchors(scene, corrected)
    assert row["eligible"] and row["reason"] == "floor_candidate" and row["description"].startswith("floor")
    assert not review_anchors(scene, corrected, parts=[part(scene, n)])[0]["eligible"]
    with pytest.raises(ValueError):
        review_anchors(inputs(node("floor", z=.03))[0], anchors)


@pytest.mark.parametrize("n", [
    node("wall"), node("furniture leg"), node("wooden panel"), node("surface_fragment"),
    node("floor"), node("desk", z=.02), node("sofa", z=-.1), node("desk", active=False),
    node("desk", alias_of=2), node("chair", bbox_extent=[1, 2, 0]), node("table", bbox_center=None),
    node("chair", entity_type="object_part"), node("stool", is_complete_object=False),
    node("desk", semantic_status="uncertain_or_incomplete_region"),
])
def test_unusable_or_conflicting_regions_cannot_be_promoted(n):
    row, = review_anchors(*inputs(n))
    assert not row["eligible"]
    if row["reason"] == "invalid_bbox":
        assert row["top_z_m"] is None


def test_bound_part_evidence_overrides_an_otherwise_plausible_support():
    n = node("sofa")
    scene, anchors = inputs(n)
    data = part(scene, n)
    row, = review_anchors(scene, anchors, parts=[data])
    assert row["reason"] == "incomplete_or_part" and not row["eligible"]
    assert row["is_complete_object"] is False and row["entity_type"] == "object_part"
    assert row["source_ref"] == data["source_ref"] and "object_part" in row["description"]
    whole = part(scene, n, entity_type="furniture", is_complete_object=True)
    assert review_anchors(scene, anchors, parts=[whole])[0]["eligible"]
    assert review_anchors(scene, [], parts=[whole]) == []


@pytest.mark.parametrize("change", [
    lambda a, p: a.append(a[0]), lambda a, p: a[0].update(anchor_id=True),
    lambda a, p: a[0].update(region=" "), lambda a, p: a[0].update(label="table"),
    lambda a, p: a[0].update(unit="cm"), lambda a, p: a[0].update(scene_id="other"),
    lambda a, p: p.append(p[0]), lambda a, p: p[0].update(scene_digest="foreign"),
    lambda a, p: p[0].update(source_ref=""), lambda a, p: p[0]["record"].update(id=8),
    lambda a, p: p[0]["record"].update(status="FAILED"),
    lambda a, p: p[0]["record"].update(coordinate_frame="camera"),
    lambda a, p: p[0]["record"]["qwen"].update(object_tag="floor"),
    lambda a, p: p[0]["record"]["qwen"].update(caption="a different caption"),
    lambda a, p: p[0]["record"]["qwen"].update(is_complete_object=1),
    lambda a, p: p[0]["record"]["qwen"].update(is_complete_object=True),
    lambda a, p: p[0]["record"]["qwen"].update(confidence=float("nan")),
    lambda a, p: p[0]["record"]["qwen"].update(entity_type="furniture", is_complete_object=True),
])
def test_bad_anchor_or_misbound_part_evidence_refused(change):
    n = node("desk", key=1, entity_type="object_part")
    scene, anchors = inputs(n)
    parts = [part(scene, n)]
    change(anchors, parts)
    with pytest.raises(ValueError):
        review_anchors(scene, anchors, parts=parts)
