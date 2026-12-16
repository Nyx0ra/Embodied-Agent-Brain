"""Known raster and pose cases, without real model or device access."""
import numpy as np
import pytest

from scene_memory.v6_cup_depth import describe_region, region_masks, reproject


K = dict(image_width=30, image_height=20, fx=10., fy=10., cx=15., cy=10.)


def grid():
    z = np.full((20, 30), 1250, np.uint16)
    z[5:15, 10:20] = 1000
    return z, np.ones_like(z, bool)


def proposal():
    region = dict(proposal_index=0, bbox_xyxy=[10, 5, 20, 15],
                  colors=dict(white=dict(runs=[[7, 10, 20]], pixels=10)))
    frame = dict(width=30, height=20, candidates=[dict(region, label="cup")])
    return frame, region


def test_shared_and_reflected_pixels_are_not_depth_support():
    frame, region = proposal()
    frame["candidates"][0]["reflected_box"] = [11, 4, 25, 15]
    frame["candidates"].append(dict(label="bowl", bbox_xyxy=[17, 5, 24, 20]))
    inside, outside = region_masks(frame, region)
    assert inside.sum() == 60
    assert not outside[5:15, 10:24].any()
    assert not inside[5:15, 17:24].any()
    with pytest.raises(ValueError, match="unlinked color"):
        describe_region(*grid(), inside, outside, region)


def test_identical_distractor_box_removes_all_support():
    frame, region = proposal()
    frame["candidates"].append(dict(label="bowl", bbox_xyxy=region["bbox_xyxy"]))
    region["colors"] = {}
    result = describe_region(*grid(), *region_masks(frame, region), region)
    assert result["status"] == "no_exclusive_region"
    assert result["raw_box"]["pixels"] == 100 and result["exclusive"]["pixels"] == 0


def test_occluding_flank_and_unsupported_rows():
    frame, region = proposal()
    z, keep = grid()
    z[5:9, 5:10] = 830
    keep[7] = False
    result = describe_region(z, keep, *region_masks(frame, region), region)
    assert result["colors"]["white"]["pixels"] == 0
    assert result["exclusive"]["p05_median_p95_m"] == [1., 1., 1.]
    assert result["flank_rows"] == 9
    assert all(r["both_farther"] == 6 and r["either_nearer"] == 3 for r in result["relief"])


@pytest.mark.parametrize("zero, status", [("all", "no_measurement"), ("context", "insufficient_flanks")])
def test_no_fill(zero, status):
    frame, region = proposal()
    z, keep = grid()
    inside, outside = region_masks(frame, region)
    keep[:] = False if zero == "all" else inside
    assert describe_region(z, keep, inside, outside, region)["status"] == status


def view():
    return (*grid(), region_masks(*proposal())[0], np.eye(4))


def test_c2w_sign_and_depth_states_are_separate():
    a, b = view(), view()
    b[3][0, 3] = .2  # 2 pixels left in the second camera
    b[0][5:15, 10:12] = 800
    b[0][5:15, 12:15] = 1150
    b[1][5:15, 17] = False
    result = reproject(a, b, K)
    assert result["source_pixels"] == 100 and result["in_region"] == 80 and result["comparable"] == 70
    for row in result["states"]:
        assert row["within_region"] == dict(matched=20, nearer=20, farther=30, unknown=10)
        assert sum(row["whole_view"].values()) == 100
    assert result["physical_identity"] == "unknown"


def test_threshold_sensitivity_is_exposed():
    a, b = view(), view()
    b[0][:] = 1060
    assert [v["within_region"] for v in reproject(a, b, K)["states"]] == [
        dict(farther=100), dict(farther=100), dict(matched=100)]


@pytest.mark.parametrize("problem", ["missing_source_depth", "missing_target_depth", "outside_view",
                                     "disjoint_projection"])
def test_unobservable_directions(problem):
    a, b = view(), view()
    if problem == "missing_source_depth":
        a[1][:] = False
    elif problem == "missing_target_depth":
        b[1][:] = False
    elif problem == "outside_view":
        b[3][2, 3] = 2.
    else:
        b[3][0, 3] = 1.
    row = reproject(a, b, K)
    assert row["status"] == problem and row["comparable"] == 0


@pytest.mark.parametrize("problem", ["nan", "mirror", "scale", "zero", "k", "shape", "float"])
def test_invalid_geometry(problem):
    a, b = view(), view()
    k = K.copy()
    if problem == "nan":
        a[3][0, 3] = np.nan
    elif problem == "mirror":
        b[3][0, 0] = -1
    elif problem == "scale":
        b[3][1, 1] = 1000
    elif problem == "zero":
        b[0][0, 0] = 0
    elif problem == "k":
        k["fx"] = 0
    elif problem == "shape":
        k["image_width"] += 1
    else:
        a = (a[0].astype(float), *a[1:])
    with pytest.raises(ValueError):
        reproject(a, b, k)
