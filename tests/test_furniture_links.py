"""Synthetic checks of explicit part hints. No field IDs or hardware."""
import json

import pytest

from scene_memory.furniture_links import furniture_links, incomplete, observation_only, part_ids
from scene_memory.household_grounding import TableScene


def node(key, label, **changes):
    return dict(dict(id=key, object_tag=label, bbox_center=[0, 0, .5], bbox_extent=[1, .6, .15]), **changes)


def edge(child, parent, relation="a part of b", **extra):
    return dict(source=child, target=parent, relation=relation, **extra)


TABLE = node(12, "table", evidence={"kind": "partial_table_observation", "complete_object": False},
             current_pose_verified=False, deployable=False, experimental=True)
LEG = node(7, "standing table foot")


def make_scene(edges, *nodes):
    meta = dict(scene_id="test", scene_version="abc", coordinate_frame="room", unit="metre",
                up_axis="z", edges_are_verified=False)
    return TableScene.from_json(*(json.dumps(v).encode() for v in (nodes, edges, meta)),
                                floor_z_m=0, min_table_height_m=.3)


def test_explicit_directions_and_duplicates_preserve_the_parent_as_a_clue():
    edges = [edge(7, 12, provenance="visual_part_or_support"), edge(12, 2, "b part of a"),
             edge(7, 12, "part_of"), edge(4, 20)]
    scene = make_scene(edges, TABLE, LEG, node(2, "standing table rim"), node(20, "sofa"),
                       node(4, "seat cushion"))
    assert furniture_links(scene) == {12: [2, 7], 20: [4]}
    assert scene.ground("找桌上的碗")["status"] == "needs_observation"
    assert observation_only(TABLE)


@pytest.mark.parametrize("changes", [
    dict(active=False), dict(alias_of=101), dict(bbox_extent=[.5, 0, 1]), dict(bbox_center=[0, False, .3]),
    dict(evidence={"scene_version": "other"}), dict(scene_digest="foreign")])
def test_bad_endpoint_is_not_used(changes):
    for child, parent in ((dict(LEG, **changes), TABLE), (LEG, dict(TABLE, **changes))):
        assert not furniture_links(make_scene([edge(7, 12)], child, parent))


@pytest.mark.parametrize("fields", [
    dict(scene_id="other"), dict(scene_version="foreign"), dict(graph_hash="bad"),
    dict(unit="cm"), dict(coordinate_frame="other"), dict(verified=False), dict(negated=True),
    dict(status="rejected"), dict(active=False), dict(relation="a not part of b"),
    dict(relation="a on b"), dict(relation="next to", reason="a part of b")])
def test_wrong_scope_or_non_part_edge_never_creates_a_link(fields):
    assert not furniture_links(make_scene([edge(7, 12, **fields)], TABLE, LEG))


def test_conflict_or_cycle_cannot_be_resolved_by_edge_order():
    other = node(3, "desk")
    for edges in ([edge(7, 12), edge(7, 3)], [edge(7, 12), edge(12, 3), edge(3, 7)],
                  [edge(7, 12), edge(7, 12, negated=True)]):
        for ordered in (edges, edges[::-1]):
            assert not furniture_links(make_scene(ordered, TABLE, LEG, other))


def test_part_exclusion_needs_neither_a_furniture_root_nor_a_verified_relation():
    edges = [edge(7, 12), edge(7, 13, verified=False), edge(9, 19, "b part of a"),
             edge(31, 12, "part_of"), edge(93, 12, "on"), edge(41, 12, "a not part of b")]
    assert part_ids(edges) == {7, 19, 31}


@pytest.mark.parametrize("bad", [None, edge(False, 2), edge(3, -1), edge(2, 2), edge("4", 9)])
def test_malformed_part_ids_cannot_shadow_a_real_node_id(bad):
    with pytest.raises(ValueError):
        part_ids([bad])


def test_no_geometric_guess_or_non_furniture_parent():
    assert not furniture_links(make_scene([], TABLE, LEG))
    assert not furniture_links(make_scene([edge(7, 12)], node(12, "robot"), LEG))
    assert not furniture_links(make_scene([edge(7, 12)], TABLE, node(7, "bowl")))


@pytest.mark.parametrize("fields", [
    dict(entity_type="object_part"), dict(is_complete_object=False), dict(evidence={"complete_object": False}),
    dict(is_complete_object=True, evidence={"complete_object": False}),
    dict(evidence={"kind": "partial_table_observation", "complete_object": True}),
    dict(evidence={"complete_object": "false"}), dict(evidence=None)])
def test_completeness_is_conservative(fields):
    assert incomplete(fields) and observation_only(fields)


@pytest.mark.parametrize("flags", [dict(deployable=False), dict(current_pose_verified=False),
                                   dict(physical_execution_available=False), dict(experimental=True)])
def test_complete_but_not_field_verified(flags):
    for row in (flags, {"evidence": flags}):
        assert not incomplete(row) and observation_only(row)
    assert not incomplete(LEG) and not observation_only(LEG)
