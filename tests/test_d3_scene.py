"""D3 graph archive invariants. Test rows do not represent a field observation."""
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from scene_memory.d3_scene import load_d3_scene
from scene_memory.topagent_scene import map_source


@pytest.fixture
def bundle():
    geometry = dict(bbox_center=[0, 1, 0.6], bbox_extent=[0.6, 1.2, 0.7])
    graph = [dict(id=i, object_tag=tag, possible_tags=[tag], caption=tag, **geometry)
             for i, tag in ((1, "box"), (0, "table"), (2, "shelf"))]
    source = dict(scene="D3-619", capture_pass="2026-12-22_pass01_down20", voxel_points=350)
    mapping = [dict(exported_id=row["id"], object_tag=row["object_tag"], score=0.8, merged=False,
                    source_raw_instance_ids=[idx + 100], source_clean_ids=[idx], **source)
               for idx, row in enumerate(graph)]
    return {
        "scene_graph": graph,
        "scene_graph_edges": [dict(source=1, target=0, relation="a on b")],
        "id_mapping": mapping,
        "candidates_unverified": [dict(raw_instance_id=104, clean_id=4, object_tag="cup",
                                       score=0.4, **geometry, **source)],
        "uncertain_relations_candidates": [dict(source=1, target=2, source_tag="box",
                                                 target_tag="shelf", candidate_relation="a on b")],
        "metadata": dict(scene="D3-619", capture_date="2026-12-22", capture_pass="pass01_down20 (D555)",
                         coordinate_frame=dict(name="map", source="FAST-LIO2 epoch_0002",
                                               handedness="right-handed, Z-up, meters", floor_z_median_m=-0.06),
                         bbox_convention=dict(bbox_extent="bmax_p98 - bmin_p02",
                                              bbox_center="0.5 * (bmin_p02 + bmax_p98)"),
                         counts=dict(scene_graph_nodes=3, scene_graph_edges=1, unique_object_tags=3,
                                     merged_duplicate_instances=0, candidates_unverified=1,
                                     uncertain_relations_candidates=1)),
    }


def archive(tmp_path, bundle, *, tamper=None, extra=False, prefix="D3-619_场景图/"):
    path = tmp_path / "scene.zip"
    checks = []
    with ZipFile(path, "w") as package:
        for key, value in bundle.items():
            raw = json.dumps(value).encode()
            name = key + ".json"
            checks.append(f"{sha256(raw).hexdigest()}  {name}")
            package.writestr(prefix + name, raw + (b" " if tamper == key else b""))
        package.writestr(prefix + "CHECKSUMS.sha256", "\n".join(checks) + "\n")
        if extra:
            package.writestr("other/scene_graph.json", "[]")
    return path


@pytest.mark.parametrize("prefix", ("", "地图/"))
def test_d3_keeps_source_order_and_candidate_tables_separate(tmp_path, bundle, prefix):
    path = archive(tmp_path, bundle, prefix=prefix)
    scene = load_d3_scene(path)
    assert scene.map_id == sha256(path.read_bytes()).hexdigest()
    assert scene.graph_sha256 == sha256(json.dumps(bundle["scene_graph"]).encode()).hexdigest()
    assert scene.coordinate_frame == "D3-619/2026-12-22/epoch_0002/map"
    assert scene.nodes == tuple(bundle["scene_graph"])
    assert scene.edges == (dict(source=1, target=0, relation="a on b"),)
    assert scene.id_mapping == tuple(bundle["id_mapping"])
    assert scene.candidates_unverified == tuple(bundle["candidates_unverified"])
    assert scene.uncertain_relations_candidates == tuple(bundle["uncertain_relations_candidates"])
    objects = map_source(scene.nodes, scene.map_id)["objects"]
    assert [o["noun"] for o in objects.values()] == ["box", "table", "rack"]
    assert "has_items" not in objects["o1"]
    assert list(tmp_path.iterdir()) == [path]


def test_d3_rejects_mixed_exports_and_tampered_sidecars(tmp_path, bundle):
    with pytest.raises(ValueError, match="mixed"):
        load_d3_scene(archive(tmp_path, bundle, extra=True))
    with pytest.raises(ValueError, match="checksum"):
        load_d3_scene(archive(tmp_path, bundle, tamper="candidates_unverified"))
    del bundle["metadata"]
    with pytest.raises(ValueError):
        load_d3_scene(archive(tmp_path, bundle))


@pytest.mark.parametrize("change", [
    lambda b: b["metadata"]["coordinate_frame"].update(handedness="Y-up, mm"),
    lambda b: b["metadata"]["coordinate_frame"].update(source="map"),
    lambda b: b["metadata"]["bbox_convention"].update(bbox_extent="half"),
    lambda b: b["metadata"]["counts"].update(scene_graph_nodes=4),
    lambda b: b["scene_graph"][1].update(id=1),
    lambda b: b["scene_graph"][0].update(bbox_extent=[0.3, 0, 0.1]),
    lambda b: b["scene_graph"][1].update(bbox_center=[0, False, 0]),
    lambda b: b["scene_graph"][1].update(bbox_center=[0, float("nan"), 0]),
    lambda b: b["id_mapping"][1].update(exported_id=True),
    lambda b: b["id_mapping"][2].update(capture_pass="2026-12-22_other"),
    lambda b: b["id_mapping"][2].update(object_tag="chair"),
    lambda b: b["candidates_unverified"][0].update(clean_id=0),
    lambda b: b["scene_graph_edges"][0].update(target=4),
    lambda b: b["uncertain_relations_candidates"][0].update(target=0, target_tag="table"),
])
def test_d3_rejects_semantic_or_frame_conflicts_even_with_intact_hashes(tmp_path, bundle, change):
    change(bundle)
    with pytest.raises(ValueError):
        load_d3_scene(archive(tmp_path, bundle))
