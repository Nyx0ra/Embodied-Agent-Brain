"""Reference-only selection for a known synthetic prop behind a foreground post."""
import numpy as np
import pytest

from scene_memory.rim_windows import select_rim_windows
from scene_memory.split_rim import compare_rims, summarize_rims
from test_split_rim import TIMES, scene


REGION = [0, 0, 240, 170]
FULL = [50, 40, 191, 131]
LEFT = [50, 42, 108, 121]


def fixture(post=None, *, twins=False, tilt=0):
    y, x = np.indices((170, 240))
    rgb = np.full((170, 240, 3), 160, np.uint8)
    for cx in ([55, 185] if twins else [120]):
        radius = 42 if twins else 70
        rgb[((x-cx)/radius)**2 + ((y-85)/45)**2 <= 1] = [222, 101, 130]
    if post is not None:
        column = x-post-np.rint((y-85)*tilt)
        rgb[(column >= 0) & (column < 20)] = 246
    return rgb


def checked_windows(reference, candidate, post=110):
    selection = select_rim_windows(reference, REGION, candidate)
    windows = selection["windows_xyxy"]
    assert windows is not None, selection
    left, right = windows
    assert left[2] <= post and right[0] >= post+20
    assert left[1::2] == right[1::2]
    for (x, y, r, b), tip in zip(windows, [50, 190]):
        assert 0 <= x < tip < r <= 240
        assert 0 <= y < 85 < b <= 170 and r-x >= 50 and b-y >= 90
    assert compare_rims(reference, reference, windows)["reason"] == "paired"
    return windows


@pytest.mark.parametrize("candidate", [FULL, LEFT])
def test_reference_in_full_image_uses_crop_local_pixels(candidate):
    rgb = scene()
    windows = checked_windows(rgb, candidate)
    # The surrounding image contains another prop. Only the declared shelf matters.
    image = np.tile(rgb, (2, 3, 1)).astype(np.int16)
    image[39:209, 277:517] = rgb
    translated = [value+offset for value, offset in zip(candidate, [277, 39, 277, 39])]
    result = select_rim_windows(image, [277, 39, 517, 209], translated)
    assert result["windows_xyxy"] == windows


@pytest.mark.parametrize("post,tilt", [(88, 0), (132, 0), (110, -.12)])
def test_post_is_not_assumed_at_the_shelf_midpoint(post, tilt):
    rgb = fixture(post, tilt=tilt)
    for x, y, r, b in checked_windows(rgb, FULL, post):
        assert not (rgb[y:b, x:r] == 246).all(axis=2).any()


def test_partial_box_does_not_truncate_far_rim_or_hide_a_slide():
    reference = scene()
    windows = checked_windows(reference, LEFT)
    # Reference windows stay fixed in shelf coordinates, including on the return.
    rows = [compare_rims(reference, im, windows) for im in (reference, scene(5), reference)]
    assert rows[1]["offset_xy_px"] == pytest.approx([5, 0], abs=1)
    assert summarize_rims(rows, TIMES)["status"] == "motion_2d"


@pytest.mark.parametrize("candidate", [None, [8, 12, 38, 55], [110, 42, 130, 128]])
def test_missing_or_unrelated_detection_does_not_select_the_visible_prop(candidate):
    result = select_rim_windows(scene(), REGION, candidate)
    assert result["windows_xyxy"] is None and result["reason"]


@pytest.mark.parametrize("case", ["shelf", "straight", "left_only", "no_post", "dark_gap", "twins"])
def test_reject_unsupported_or_unrelated_sides(case):
    candidate = FULL
    if case == "shelf":
        rgb = scene(shape="empty")
    elif case == "straight":
        rgb = scene(shape="straight")
    elif case == "left_only":
        rgb = scene()
        rgb[:, 130:] = 160
        candidate = LEFT
    elif case == "no_post":
        rgb = fixture()
    elif case == "dark_gap":
        rgb = scene()
        rgb[:, 110:130] = 40
    else:
        # Two complete, separate ovals must not become the two sides of one bowl.
        rgb = fixture(110, twins=True)
        candidate = [13, 40, 98, 131]
    result = select_rim_windows(rgb, REGION, candidate)
    assert result["windows_xyxy"] is None and result["reason"]


def test_distractor_clipping_and_malformed_reference():
    extra = scene()
    extra[30:100, 8:30] = [222, 101, 130]
    assert select_rim_windows(extra, REGION, FULL)["windows_xyxy"] is None
    assert select_rim_windows(scene(), [66, 0, 235, 160], FULL)["windows_xyxy"] is None
    with pytest.raises(ValueError):
        select_rim_windows(scene(), REGION, [0, 0, 245, 120])
    invalid = scene().astype(np.int16)
    invalid[30, 20] = 300
    with pytest.raises(ValueError):
        select_rim_windows(invalid, REGION, FULL)
