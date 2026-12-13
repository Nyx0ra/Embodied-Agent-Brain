"""Synthetic local geometry only. No private field data or hardware."""
import numpy as np
import pytest

from scene_memory.support_patch import review_patch
from scripts.review_619_support import _crop


def points(width=.20, height=.60, tilt=0):
    x, y = np.mgrid[.002:.302:.005, .002:width:.005]
    a = np.deg2rad(tilt)
    return np.column_stack([x.ravel(), y.ravel()*np.cos(a), height + y.ravel()*np.sin(a)])


@pytest.mark.parametrize("height,angle,kind", [
    (.6, 0, "elevated_horizontal"), (.60, 6, "elevated_horizontal"),
    (.03, 0, "ground_level"), (.125, 0, "local_only"),
    (.60, 25, "local_only"), (.60, 90, "vertical"),
])
def test_surface_orientation_and_floor_datum(height, angle, kind):
    p = points(height=height+1, tilt=angle)
    patch = review_patch(p, floor_z_m=1.)["patches"][0]
    assert patch["kind"] == kind
    assert patch["tilt_from_horizontal_deg"] == pytest.approx(angle, abs=1e-5)
    assert patch["filled_square_side_m"] >= .17
    assert patch["abs_residual_p90_m"] < 1e-6


def test_disconnected_strips_cannot_pool_area_or_fill_gap():
    strip = points(.024)
    group = np.vstack([strip + [0, j/10, 0] for j in range(6)])
    patch, = review_patch(group, floor_z_m=0)["patches"]
    assert patch["kind"] == "local_only"
    assert patch["filled_square_side_m"] <= .03
    assert patch["occupied_area_m2"] < .011


def test_reproducible_plane_with_outliers():
    rng = np.random.default_rng(1)
    surface = points()
    surface[:, 2] += rng.normal(0, .001, size=len(surface))
    cloud = np.vstack([surface, rng.uniform(-.5, .5, size=(120, 3))])
    result = review_patch(cloud, floor_z_m=0)
    assert result == review_patch(cloud, floor_z_m=0)
    assert result["patches"][0]["kind"] == "elevated_horizontal"


@pytest.mark.parametrize("xyz", [np.zeros((0, 3)), np.zeros((100, 3)), np.eye(3),
                                 np.column_stack([np.linspace(0, 1, 60), np.zeros((60, 2))])])
def test_no_plane_from_missing_sparse_duplicate_or_collinear_points(xyz):
    result = review_patch(xyz, floor_z_m=0)
    assert result["status"] == "unknown" and not result["patches"]


@pytest.mark.parametrize("xyz", [np.zeros((3, 4)), np.full((2, 3), np.nan),
                                 np.full((2, 3), True), points() * 1000])
def test_reject_malformed_or_nonlocal_points(xyz):
    with pytest.raises(ValueError):
        review_patch(xyz, floor_z_m=0)
    with pytest.raises(ValueError):
        review_patch(points(), floor_z_m=np.inf)


def test_backprojection_rejects_missing_body_far_and_foreground_depth():
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.60
    depth = np.full((100, 100), 1000, dtype=np.uint16)
    body = np.zeros_like(depth)

    def crop():
        return _crop(depth, body, K, pose, np.array([0, 0, .6]), np.array([.4, .4, .05]), 5.46)

    assert crop()["patches"][0]["kind"] == "elevated_horizontal"
    depth[:25] = 0
    depth[25:50] = 5461
    depth[50:75] = 800
    body[75:] = 255
    result = crop()
    assert result["valid_in_roi"] > 0 and result["input_count"] == 0
    assert result["status"] == "unknown"
