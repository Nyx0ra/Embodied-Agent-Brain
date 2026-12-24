"""Historical map / per-receipt VLM / fixed RGB must stay independent."""
import pytest

from scene_memory.topagent_scene import cup_sources, map_noun, map_source, table_source


def test_map_retains_partial_objects_without_inventing_attributes():
    source = map_source([
        dict(id=1, object_tag="table", caption="Dark brown worktable", evidence={"source": "brown"}),
        dict(id=2, object_tag="corner of a mat"),
        dict(id=3, object_tag="transparent storage box", caption="Unknown contents"),
        dict(id=4, object_tag="wall"),
    ], "map-ref")
    assert source["source_count"] == 4 and "o4" not in source["objects"]
    assert source["objects"]["o1"] == {"id": "o1", "noun": "table"}
    assert source["evidence"]["o1"]["caption"] == "Dark brown worktable"
    assert source["objects"]["o2"]["noun"] != "mat"
    assert source["objects"]["o3"] == {"id": "o3", "noun": "box"}


def test_map_aliases_only_match_primary_whole_labels_and_retain_raw_evidence():
    rows = [
        dict(id=16, object_tag="Couch", caption="White couch"),
        dict(id=71, object_tag="shelf", possible_tags=["shelf", "cart"],
             bbox_center=[1, 2, 0.5], bbox_extent=[0.6, 0.3, 1], free=True),
        dict(id=73, object_tag="rack", caption="Free on the second level"),
        dict(id=81, object_tag="corner of a shelf"),
        dict(id=89, object_tag="monitor", possible_tags=["monitor", "dish rack"]),
    ]
    source = map_source(rows, "d3")
    assert source["source_kind"] == "map"
    assert source["objects"]["o16"] == {"id": "o16", "noun": "sofa"}
    assert source["evidence"]["o16"]["object_tag"] == "Couch"
    assert map_noun(" Couch ") == map_noun("sofa")
    assert [k for k, item in source["objects"].items() if item["noun"] == map_noun("shelf")] == [
        "o71", "o73"]
    assert source["objects"]["o71"] == {"id": "o71", "noun": "rack"}
    assert source["evidence"]["o71"]["label"] == "shelf"
    assert source["evidence"]["o71"]["bbox_center"] == [1, 2, 0.5]
    assert source["evidence"]["o71"]["bbox_extent"] == [0.6, 0.3, 1]
    assert source["objects"]["o81"]["noun"] != "rack"
    assert "o89" not in source["objects"]


def record(*rows):
    return dict(rows=list(rows), frames=[11], model="archived", receipt_sha256="receipt")


def test_map_only_aliases_do_not_relabel_independent_observations():
    source = table_source("v", record(dict(id=1, label="shelf")))
    assert source["objects"]["o1"]["noun"] == "shelf"


def test_keep_each_receipt_isolated_and_exclude_reference_labels():
    common = dict(id=2, label="container", color="transparent")
    first = table_source("view1", record(common,
        dict(id=5, label="cup", color="light blue", evidence="cup inside container",
             on_id=1, check={"nearest": "bowl"}),
        dict(id=26, label="floor mat", color="beige", free=True)))
    second = table_source("view2", record(common,
        dict(id=9, label="bowl", on_id=2, evidence="green bowl inside transparent container")))
    assert first["objects"]["o5"] == {"id": "o5", "noun": "cup", "color": "light blue"}
    assert "free" not in first["objects"]["o26"]
    assert "has_items" not in first["objects"]["o2"]
    assert second["objects"]["o2"]["has_items"] is True
    assert second["evidence"]["o2"]["inside_mentions"] == ["o9"]
    assert "contents" not in second["objects"]["o2"]
    assert "nearest" not in str(first)


@pytest.mark.parametrize("phrase", [
    "cup on lid", "cup not inside container", "cup inside cardboard box", "may be inside container",
])
def test_support_link_alone_does_not_fill_container(phrase):
    source = table_source("frame", record(
        dict(id=1, label="container"), dict(id=2, label="cup", on_id=1, evidence=phrase)))
    assert "has_items" not in source["objects"]["o1"]


def test_reject_duplicate_id_before_filtering():
    with pytest.raises(ValueError, match="repeated"):
        map_source([dict(id=5, object_tag="wall"), dict(id=5, object_tag="table")], "ref")


def test_phone_rgb_does_not_use_choice_or_invent_empty_cup():
    window = dict(view="B0", samples=[dict(index=i, view="B0") for i in range(5)])
    trial = dict(video_sha256="ref", departure=window, final=dict(view="?", samples=[]),
                 choice=dict(target="white"))
    source = dict(scope="offline_fixed_04_phone_rgb", trials={"A": trial})
    result, = cup_sources(source)
    assert result["objects"] == {"left": {"id": "left", "noun": "cup", "color": "blue"}}
    window["samples"][2]["view"] = "BW"
    with pytest.raises(ValueError, match="Unsupported RGB"):
        list(cup_sources(source))
