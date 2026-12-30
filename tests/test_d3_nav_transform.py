"""Selected 619 map exports are geometry inputs only, never a live registration."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from core.structured_output import strict_json
from scene_memory.d3_nav_transform import DECEMBER_08, OCTOBER, load_planar_transform


@pytest.fixture
def exports():
    path = Path("data/navigation/map.zip")
    if not path.is_file():
        pytest.skip("optional original 619 navigation archive")
    with ZipFile(path) as package:
        return tuple(strict_json(package.read("D3-619_1222_导航对接/" + name))
                     for name in ("old_to_new_transforms.json", "coordinates.json"))


@pytest.mark.parametrize("source,forward,backward,rmse", [
    (OCTOBER, (-5.777028, 2.691547, 3.074436184), (-8.939120106, 3.304439656, -3.074436184), 5.16),
    (DECEMBER_08, (-5.771815, 2.675757, 3.059163461), (-8.979549970, 3.152397188, -3.059163461), 4.36),
])
def test_both_published_directions_and_yaw_wrap(exports, source, forward, backward, rmse):
    transform = load_planar_transform(*exports, source=source)
    old = dict(x=2, y=1, yaw=-3.14)
    new = dict(x=-16.532, y=5.742, yaw=3.14)
    # Pin off-axis positions independently in each direction. A consistent pair
    # swapped end-to-end would still pass a round trip alone.
    assert transform.to_new(old) == pytest.approx(dict(zip(old, forward)), abs=1e-9)
    assert transform.to_old(new) == pytest.approx(dict(zip(new, backward)), abs=1e-9)
    assert transform.to_new(transform.to_old(new)) == pytest.approx(new, abs=1e-5)
    assert transform.to_old(transform.to_new(old)) == pytest.approx(old, abs=1e-5)
    report = json.loads(json.dumps(transform.report, allow_nan=False))
    assert report["source"] == source and report["target_map_id"] == exports[1]["id"]
    assert report["reported_metrics"]["wall_2d_rmse_15cm_cm"] == rmse
    assert 0 < report["matrix_inverse_max_abs"] < 1e-5
    assert report["execution_authorized"] is report["registration_verified"] is False
    assert report["position_error_bound_m"] is report["yaw_error_bound_rad"] is None


def test_source_is_explicit_and_cannot_be_guessed():
    with pytest.raises(TypeError):
        load_planar_transform({}, {})
    for source in (None, "map", "scene", OCTOBER + " ", "619_go2base", []):
        with pytest.raises(ValueError, match="unknown_old_map"):
            load_planar_transform({}, {}, source=source)


def test_reject_foreign_map_even_if_matrices_are_inverses(exports):
    transforms, coordinates = exports
    for change in (dict(frame_id="scene"), dict(id="old"), dict(deployed=True),
                   dict(source_map_pcd_sha256="0"*64)):
        with pytest.raises(ValueError, match="target_map_mismatch"):
            load_planar_transform(transforms, dict(coordinates, **change), source=OCTOBER)
    old = transforms["transforms"][OCTOBER]
    old["se2_recommended_for_2d_nav"] = transforms["transforms"][DECEMBER_08]["se2_recommended_for_2d_nav"]
    with pytest.raises(ValueError, match="old_map_transform_mismatch"):
        load_planar_transform(*exports, source=OCTOBER)
    transforms["target_new_map"]["pcd_sha256"] = "0"*64
    with pytest.raises(ValueError, match="target_map_mismatch"):
        load_planar_transform(*exports, source=DECEMBER_08)


def test_reject_swapped_directions_invalid_matrices_and_se3(exports):
    old = exports[0]["transforms"][OCTOBER]
    plane = old["se2_recommended_for_2d_nav"]
    forward, inverse = "T_new_from_old_4x4", "T_old_from_new_4x4"
    plane[forward], plane[inverse] = plane[inverse], plane[forward]
    with pytest.raises(ValueError, match="old_map_transform_mismatch"):
        load_planar_transform(*exports, source=OCTOBER)
    plane[inverse][0][3] += .1
    with pytest.raises(ValueError, match="inconsistent_planar_inverse"):
        load_planar_transform(*exports, source=OCTOBER)
    for value in (float("inf"), True, "1"):
        plane[forward][0][0] = value
        with pytest.raises(ValueError, match="planar_matrix_required"):
            load_planar_transform(*exports, source=OCTOBER)
    old["se2_recommended_for_2d_nav"] = old["se3_full_3d"]
    with pytest.raises(ValueError, match="planar_matrix_required"):
        load_planar_transform(*exports, source=OCTOBER)


def test_invalid_pose_and_overflow_never_result_in_a_target(exports):
    transform = load_planar_transform(*exports, source=OCTOBER)
    for pose in (dict(x=0, y=1), dict(x=1, y=0, yaw=90), dict(x=1, y=True, yaw=0),
                 dict(x=float("nan"), y=0, yaw=0), dict(x=0, y=1, z=1, yaw=0),
                 dict(x=1.79e308, y=1.79e308, yaw=1)):
        with pytest.raises(ValueError):
            transform.to_new(pose)
