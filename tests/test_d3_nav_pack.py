"""Offline 619 pairing and geometry checks, without robot or map server access."""
from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scene_memory.d3_nav_pack import (
    OFFLINE_MAP_ID, _check_grid, _check_objects, _crosses_room, _in_room, _semantic_pair,
    _wall_distance, load_nav_pack,
)


NAV = Path("data/navigation/map.zip")
SCENE = Path("data/619-navigation/scene.zip")


def test_unreviewed_bundle_rejected_before_parsing(tmp_path):
    path = tmp_path / "nav.zip"
    path.write_bytes(b"different export")
    with pytest.raises(ValueError, match="unrecognised navigation archive"):
        load_nav_pack(path, "unused")


def test_concave_wall_can_cut_a_box_with_all_four_corners_inside():
    room = [(0, 0), (5, 0), (5, 5), (3, 5), (3, 2), (2, 2), (2, 5), (0, 5)]
    assert _in_room(np.array([1, 1, 4, 4]), np.array([1, 4, 1, 4]), room).all()
    assert _crosses_room([(1, 4), (1, 4)], room)
    assert not _crosses_room([(1, 2), (1, 4)], room)  # touches one edge
    assert not _in_room(2, 3, room)
    assert not _in_room(2.5, 3, room)
    assert _wall_distance((2.5, 3), room) == pytest.approx(.5)


def test_csv_checks_identity_full_extents_and_exclusive_grid_limit():
    node = dict(id=1, object_tag="box", bbox_center=[4, 2, 1], bbox_extent=[2, 1, 1])
    grid = dict(origin=np.array([0., 0.]), res=1., occ=np.zeros((4, 5), bool))
    coordinates = dict(room_polygon_xy_m=[(0, 0), (5, 0), (5, 4), (0, 4)], task_keepouts=[],
                       conditional_clearing=dict(K1=dict(center_xy_m=[0, 0], radius_m=1)))
    table = (b"id,object_tag,center_x_m,center_y_m,bbox_xmin_m,bbox_xmax_m,bbox_ymin_m,bbox_ymax_m,"
             b"center_in_grid,full_box_in_grid,center_in_room_polygon,box_crosses_room_boundary,"
             b"center_in_task_keepout,center_in_k1,center_outside_old_grid_if_untransformed\n"
             b"1,box,4,2,3,5,1.5,2.5,True,False,True,False,,False,False\n")
    result = _check_objects([node], grid, coordinates, table)
    assert result["centres_outside_grid"] == [] and result["boxes_outside_grid"] == [1]
    for bad in (table.replace(b"1,box", b"2,box"), table.replace(b",3,5,", b",2,6,"),
                table.replace(b"True,False,True", b"True,True,True")):
        with pytest.raises(ValueError, match="CSV"):
            _check_objects([node], grid, coordinates, bad)


@pytest.fixture(scope="module")
def pair():
    if not NAV.is_file() or not SCENE.is_file():
        pytest.skip("optional original 619 navigation and semantic archives")
    return load_nav_pack(NAV, SCENE)


def test_delivered_pair_and_conditional_clearings(pair):
    report = pair.report
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["map_version"] == OFFLINE_MAP_ID and report["frame_id"] == "map"
    assert report["semantic_files_sha256"]["scene_graph.json"] == pair.scene.graph_sha256
    assert report["deployed"] is report["execution_authorized"] is report["pcd_verified"] is False
    objects = report["objects"]
    assert objects["count"] == 90 and objects["centres_outside_grid"] == objects["boxes_outside_grid"] == []
    assert objects["centres_outside_room"] == [80]
    assert objects["outside_room_distances_m"]["80"] == pytest.approx(.0805768, abs=1e-6)
    assert objects["boxes_crossing_room"] == [21, 53, 66, 72, 80, 81]
    assert objects["centres_in_keepouts"] == dict(K2=[6, 42], K3=[], K4=[35, 36], K5=[5, 18, 48, 60, 69, 88])
    assert objects["centres_in_k1"] == [71, 77]
    assert objects["boxes_intersecting_k1"] == [71, 72, 77]
    assert objects["boxes_intersecting_keepouts"]["K3"] == [11]
    stats = report["grid"]
    assert [stats[k] for k in ("free_without_overrides", "free_without_singleton", "free_cells")] == [
        45444, 47420, 47421]
    assert pair.grid["occ_without_singleton"][190, 252] and not pair.grid["occ"][190, 252]
    assert not pair.grid["occ"].flags.writeable


def test_matching_graph_alone_does_not_establish_registration(pair):
    wrong = deepcopy(pair.coordinates)
    wrong["semantic_files_sha256"]["scene_graph_edges.json"] = "0" * 64
    with pytest.raises(ValueError, match="different semantic export"):
        _semantic_pair(SCENE, wrong)
    wrong = deepcopy(pair.coordinates)
    wrong["T_map_from_topagent"][0][3] = 1
    with pytest.raises(ValueError, match="registration"):
        _semantic_pair(SCENE, wrong)


def test_occupancy_and_vertical_axis_are_checked_independently(pair):
    with ZipFile(NAV) as archive:
        yaml, pgm = (archive.read("D3-619_1222_导航对接/map/map." + suffix) for suffix in ("yaml", "pgm"))
    wrong = dict(pair.grid, occ_without_overrides=pair.grid["occ"])
    with pytest.raises(ValueError, match="occ_without_overrides"):
        _check_grid(wrong, pair.coordinates, yaml, pgm)
    header, pixels = pgm.split(b"255\n", 1)
    flipped = np.frombuffer(pixels, np.uint8).reshape(pair.grid["occ"].shape)[::-1].tobytes()
    with pytest.raises(ValueError, match="PGM/NPZ"):
        _check_grid(pair.grid, pair.coordinates, yaml, header + b"255\n" + flipped)
