import json

import pytest

from scene_memory.household_grounding import TableScene, ground_table_search


QUERY = "帮我找一个在桌子上的碗"
TABLE = dict(id=8, object_tag="table", bbox_center=[0, 0, 0.4], bbox_extent=[1, 1, 0.8])
BOWL = dict(id=3, object_tag="bowl", bbox_center=[0, 0, 0.85], bbox_extent=[0.1, 0.1, 0.1])
ON = dict(source=3, target=8, relation="a on b", verified=True)


def search(nodes=(TABLE, BOWL), edges=(ON,), instruction=QUERY, floor=0, minimum=0.3):
    result = ground_table_search(instruction, nodes, edges, floor_z_m=floor, min_table_height_m=minimum)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


@pytest.mark.parametrize("instruction", [QUERY, "请帮我找到桌上的碗。", "找一下桌面上的碗",
                                         "Find the bowl on the table.", "please find a bowl on a table"])
def test_unique_pair_uses_verified_direction_and_deduplicates(instruction):
    reverse = dict(source=8, target=3, relation="b on a", verified=True)
    result = search(edges=[ON, reverse], instruction=instruction)
    assert result["target_label"] == "bowl"
    assert result["status"] == "bound"
    assert result["candidates"] == [{"table_id": 8, "item_ids": [3], "top_z_m": 0.8}]
    assert search(edges=[reverse]) == result


@pytest.mark.parametrize("text", ["帮我找碗", "请不要找桌上的碗", "找桌上的白色碗", "找左边桌上的碗",
                                  "找桌上的碗并拿走", "Find the bowl under the table", "find two bowls on a table"])
def test_no_silent_dropping_of_extra_constraints_or_actions(text):
    report = search(instruction=text)
    assert report["status"] == "unsupported" and not report["candidates"]


@pytest.mark.parametrize("instruction, tag, label", [
    ("请帮我找桌子上的杯。", "mug", "cup"),
    ("找到桌面上的一只杯子", "水杯", "cup"),
    ("给我找一个在桌上的水杯", "杯", "cup"),
    ("找找桌子上面的马克杯", "CUP", "cup"),
    ("Find me the cup on the table", "马克杯", "cup"),
    ("please look for a mug on a table!", "杯子", "cup"),
    ("寻找桌面上的水瓶", "瓶子", "bottle"),
    ("找一下桌上的一个瓶子", "bottle", "bottle"),
    ("find a bottle on the table.", "水瓶", "bottle"),
    (QUERY, "rice_bowl", "bowl"),
    ("find a bowl on the table", "饭碗", "bowl"),
])
def test_class_aliases_bind_only_the_requested_graph_pair(instruction, tag, label):
    nodes = [TABLE, dict(BOWL, object_tag=tag)]
    result = search(nodes, instruction=instruction)
    assert result["target_label"] == label
    assert result["status"] == "bound"
    assert result["candidates"] == [{"table_id": 8, "item_ids": [3], "top_z_m": 0.8}]
    assert scene(nodes=raw(nodes)).ground(instruction) == result


@pytest.mark.parametrize("text", [
    "找桌上的杯子和瓶子", "不要找桌上的水杯", "找桌上的两个杯子", "找桌上的杯子再拿走",
    "找桌上的红瓶子", "找桌上的杯垫", "找桌上的瓶盖", "找桌上的纸杯", "找左边桌上的杯",
    "find the mug on the table and grab it", "find a blue bottle on the table",
    "find a cup or a bottle on a table", "look for a cupboard on the table",
])
def test_extra_action_modifiers_and_similar_words_stay_unsupported(text):
    expected = dict(status="unsupported", reason="unsupported_instruction", candidates=[], rejected=[])
    assert search(instruction=text) == scene().ground(text) == expected


def test_geometry_flags_conflicts_without_relabeling_or_guessing_a_bowl():
    nodes = [
        dict(TABLE, id=1, object_tag="wooden surface fragment", possible_tags=["tabletop"]),
        dict(TABLE, id=2, object_tag="table top", bbox_center=[0, 0, 0.02], bbox_extent=[0.5, 0.3, 0.06]),
        dict(TABLE, id=4, object_tag="furniture leg"),
        dict(TABLE, id=5, object_tag="table surface", bbox_extent=None),
        dict(TABLE, id=6, object_tag="desk", active=False),
        TABLE,
    ]
    original = json.dumps(nodes)
    result = search(nodes, [])
    assert json.dumps(nodes) == original
    assert result["status"] == "needs_observation"
    assert result["candidates"] == [{"table_id": 8, "item_ids": [], "top_z_m": 0.8}]
    rejected = {row["id"]: row["reason"] for row in result["rejected"]}
    assert set(rejected) == {1, 2, 4, 5, 6}
    assert rejected[2] == "below_table_height"
    assert rejected[5] == "invalid_bbox"


def test_threshold_uses_upper_bound_in_scene_coordinates_in_metres():
    assert search(floor=0.5)["status"] == "bound"
    assert search(floor=0.6)["candidates"] == []
    assert search(minimum=0.81)["candidates"] == []


@pytest.mark.parametrize("bad", [None, [0, 1], [0, 1, float("nan")], [1, 2, float("inf")],
                                 [False, 0, 0.1], [10**500, 0, 1]])
def test_bad_geometry_on_either_subject_never_binds(bad):
    assert search([dict(TABLE, bbox_center=bad), BOWL])["candidates"] == []
    assert search([TABLE, dict(BOWL, bbox_extent=bad)])["status"] == "needs_observation"


@pytest.mark.parametrize("edge", [[], [dict(ON, relation="a in b")], [dict(ON, relation="b on a")],
                                  [dict(ON, verified=1)], [dict(ON, verified=False)],
                                  [dict(source=3, target=8, relation="a on b")],
                                  [ON, dict(ON, relation="b on a")], [ON, dict(ON, relation="a in b")]])
def test_no_support_or_conflicting_support_is_unknown(edge):
    report = search(edges=edge)
    assert report["status"] == "needs_observation"
    assert report["candidates"][0]["item_ids"] == []


@pytest.mark.parametrize("center", [[2, 0, 0.85], [0, 0, 0.2], [0, 0, 0.81], [0, 0, 3]])
def test_verified_edge_cannot_override_geometry(center):
    assert search([TABLE, dict(BOWL, bbox_center=center)])["status"] == "needs_observation"


def test_multiple_bowls_require_clarification_and_conflicting_support_requires_observation():
    other = dict(BOWL, id=1, bbox_center=[0.2, 0, 0.85])
    result = search([BOWL, other, TABLE], [ON, dict(ON, source=1)])
    assert result["status"] == "ambiguous"
    assert result["candidates"][0]["item_ids"] == [1, 3]
    result = search([BOWL, TABLE, dict(TABLE, id=4)], [ON, dict(ON, target=4)])
    assert result["status"] == "needs_observation"
    assert all(not row["item_ids"] for row in result["candidates"])


@pytest.mark.parametrize("kwargs", [
    dict(floor=float("nan")), dict(minimum=0), dict(minimum=True),
    dict(nodes=[TABLE, TABLE, BOWL]), dict(nodes=[dict(TABLE, id=True), BOWL]),
    dict(edges=[dict(ON, source=3.0)]), dict(edges=[dict(ON, target=999)]),
])
def test_invalid_graph_or_height_configuration(kwargs):
    with pytest.raises(ValueError):
        search(**kwargs)


META = dict(scene_id="fixture", coordinate_frame="map", unit="metre", up_axis="z")


def raw(value):
    return json.dumps(value).encode()


def scene(nodes=raw([TABLE, BOWL]), edges=raw([ON]), meta=raw(META), floor=0, minimum=0.3):
    return TableScene.from_json(nodes, edges, meta, floor_z_m=floor, min_table_height_m=minimum)


def test_table_scene_binds_policy_and_every_input_byte_without_caching_mutable_results():
    original = scene()
    assert (original.scene_id, original.coordinate_frame) == ("fixture", "map")
    assert (original.nodes, original.edges, original.metadata) == (raw([TABLE, BOWL]), raw([ON]), raw(META))
    assert len(original.digest) == 64 and original.digest == scene().digest
    assert original.digest == "8dcc5d5864dd4897bfbbcae313c48eab9a6e74a575a581e806e4768566d90e73"
    assert original.digest == scene(floor=-0.0).digest
    assert all(t.digest != original.digest for t in (
        scene(nodes=original.nodes + b" "), scene(edges=original.edges + b" "),
        scene(meta=original.metadata + b" "), scene(floor=0.1), scene(minimum=0.35)))
    with pytest.raises(AttributeError):
        original.scene_id = "changed"
    original.ground(QUERY)["candidates"].clear()
    assert original.ground(QUERY) == search()
    assert original.ground("找桌上的红碗")["status"] == "unsupported"


def test_switching_targets_in_one_scene_is_isolated_by_class_and_table():
    nodes = [TABLE, BOWL, dict(TABLE, id=9, bbox_center=[2, 0, .4]),
             dict(BOWL, id=4, object_tag="mug", bbox_center=[.2, 0, .85]),
             dict(BOWL, id=5, object_tag="cup", bbox_center=[2, 0, .85]),
             dict(BOWL, id=6, object_tag="水瓶", bbox_center=[2.2, 0, .85])]
    edges = [ON, dict(ON, source=4), dict(ON, source=5, target=9), dict(ON, source=6, target=9)]
    graph = scene(raw(nodes), raw(edges))
    for instruction, label, pairs in [
        ("找桌上的杯子", "cup", {8: [4], 9: [5]}),
        (QUERY, "bowl", {8: [3]}),
        ("找桌上的瓶子", "bottle", {9: [6]}),
        ("find a mug on the table", "cup", {8: [4], 9: [5]}),
    ]:
        view = graph.ground(instruction)
        assert view == search(nodes, edges, instruction)
        assert view["target_label"] == label
        assert view["status"] == ("ambiguous" if len(pairs) > 1 else "bound")
        assert {r["table_id"]: r["item_ids"] for r in view["candidates"]} == pairs
        view["candidates"][0]["item_ids"].clear()


@pytest.mark.parametrize("instruction,label", [("找桌上的水杯", "cup"), ("找桌上的水瓶", "bottle")])
def test_other_class_and_unverified_target_cannot_prove_presence(instruction, label):
    nodes = [TABLE, dict(BOWL, possible_tags=[label]), dict(BOWL, id=4, object_tag=label)]
    for edges in ([ON], [ON, dict(ON, source=4, verified=False)]):
        view = scene(raw(nodes), raw(edges)).ground(instruction)
        assert view == search(nodes, edges, instruction)
        assert view["target_label"] == label and view["status"] == "needs_observation"
        assert view["candidates"] == [{"table_id": 8, "item_ids": [], "top_z_m": .8}]
    blocked = scene(raw(nodes), raw([ON, dict(ON, source=4)]), raw(dict(META, edges_are_verified=False)))
    assert blocked.ground(instruction)["status"] == "needs_observation"


@pytest.mark.parametrize("flags", [
    dict(semantic_status="unknown"), dict(instance_identity_verified=False),
    dict(visual_evidence={"independently_verified": False}), dict(uncertainty_reason="occluded"),
])
def test_explicit_uncertainty_preserves_workbench_for_observation_only(flags):
    workbench = dict(TABLE, object_tag="workbench", position_evidence={"coordinate_frame": "map"})
    for nodes in [[dict(workbench, **flags), BOWL], [workbench, dict(BOWL, **flags)]]:
        report = scene(nodes=raw(nodes)).ground(QUERY)
        assert report["status"] == "needs_observation"
        assert report["candidates"] == [{"table_id": 8, "item_ids": [], "top_z_m": 0.8}]


def test_graph_verification_cannot_override_edge_or_metadata_limitations():
    meta = dict(META, node_count=2, active_node_count=2, inactive_node_count=0, edge_count=1)
    assert scene(meta=raw(dict(meta, edges_are_verified=False))).ground(QUERY)["status"] == "needs_observation"
    for edge in [dict(ON, verified=False), dict(ON, physics_verified=False)]:
        graph = scene(edges=raw([edge]), meta=raw(dict(meta, edges_are_verified=True)))
        assert graph.ground(QUERY)["status"] == "needs_observation"


@pytest.mark.parametrize("args", [
    dict(nodes=b'[{"id":2,"id":3}]'), dict(edges=b'[{"source":3,"target":8,"value":1e999}]'),
    dict(meta=raw(dict(META, unknown=float("nan")))), dict(nodes=bytearray(b"[]")),
    dict(nodes=raw([dict(TABLE, position_evidence={"coordinate_frame": "camera"}), BOWL])),
    dict(meta=raw(dict(META, unit="cm"))), dict(meta=raw(dict(META, up_axis="y"))),
    dict(meta=raw(dict(META, scene_id=" "))), dict(meta=raw(dict(META, coordinate_frame=None))),
    dict(meta=raw(dict(META, node_count=1))), dict(meta=raw(dict(META, edge_count=True))),
    dict(meta=raw(dict(META, active_node_count=1))), dict(meta=raw(dict(META, inactive_node_count=1))),
])
def test_invalid_metadata_or_json_never_pins_an_ambiguous_scene(args):
    with pytest.raises(ValueError):
        scene(**args)


def test_cli_and_zip_consume_the_same_original_bytes(tmp_path, capsys):
    from hashlib import sha256
    from zipfile import ZipFile
    from scene_memory.__main__ import table_search

    parts = {"scene_graph.json": raw([TABLE, BOWL]), "scene_graph_edges.json": raw([ON]),
             "scene_metadata.json": raw(META)}
    for key, payload in parts.items():
        (tmp_path / key).write_bytes(payload)
    assert table_search([str(tmp_path), QUERY, "--floor-z-m", "0.0", "--min-table-height-m", "0.3"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "static_graph_only" and result["status"] == "bound"
    expected = {"scene/" + key: sha256(payload).hexdigest() for key, payload in parts.items()}
    path = tmp_path / "inputs.zip"
    for suffix in (b"", b" "):
        with ZipFile(path, "w") as z:
            z.writestr("INPUT_MANIFEST_SHA256.json", raw({"files_sha256": expected}))
            for key, payload in parts.items():
                z.writestr("scene/" + key, payload + suffix)
        if suffix:
            with pytest.raises(ValueError, match="hash"):
                TableScene.load(path, floor_z_m=0, min_table_height_m=.3)
        else:
            assert TableScene.load(path, floor_z_m=0, min_table_height_m=.3).digest == result["scene_digest"]
