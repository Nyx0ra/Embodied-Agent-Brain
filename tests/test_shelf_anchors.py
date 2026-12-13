"""Synthetic pale shelf texture. Only the known image motion is ground truth."""
import numpy as np
import pytest
from scene_memory.shelf_anchors import select_shelf_anchors
from scene_memory.shelf_motion import register_shelf, _overlaps


REGION = [80, 75, 320, 245]


def rack():
    rng = np.random.default_rng(61)
    y = rng.integers(160, 246, (320, 400), dtype=np.uint8)
    y[75:245, 80:320] = 110
    return y


def pick(y, excluded=()):
    return select_shelf_anchors(np.repeat(y[..., None], 3, axis=2), y, REGION, excluded=excluded)


def test_even_spread_no_target_hand_or_duplicate_patches():
    a = rack()
    hands = [[35, 120, 55, 160], [335, 120, 355, 160]]
    result = pick(a, hands)
    pts = result["anchors_xy"]
    assert pts == pick(a, hands)["anchors_xy"]
    assert 5 <= len(pts) <= 16 and result["max_sector_gap_deg"] <= 160
    for i, (x, y) in enumerate(pts):
        assert not _overlaps(x, y, [REGION, *hands])
        assert all(max(abs(u-x), abs(v-y)) > 30 for u, v in pts[:i])
    shifted = np.roll(a, (6, -8), axis=(0, 1))
    fit = register_shelf(a, shifted, pts, REGION, excluded=hands)
    assert fit.factor == pytest.approx(1)
    assert fit.offset == pytest.approx(-8+6j)
    assert register_shelf(a, shifted, pts, REGION, current_excluded=[[0, 0, 400, 320]]) is None


@pytest.mark.parametrize("case", ["dark", "inside_only", "one_side", "repeated", "blank", "far"])
def test_no_automatic_fallback(case):
    texture = rack()
    a = np.full_like(texture, 210)
    if case == "repeated":
        a = np.tile(texture[:9, :10], (36, 40))[:320]
    elif case == "inside_only":
        a[75:245, 80:320] = texture[:170, :240]
    elif case == "dark":
        a = texture//2
    elif case == "one_side":
        a[:] = 40
        a[:70] = texture[:70]
    elif case == "far":
        a[:] = 40
        a[:32] = texture[:32]
        a[-32:] = texture[-32:]
    assert pick(a)["anchors_xy"] is None


def test_unrelated_high_contrast_background_excluded():
    a = rack()
    a[:, :45] = a[:, :45]//2
    a[:, -45:] = a[:, -45:]//2
    anchors = pick(a)["anchors_xy"]
    assert anchors and all(45 <= x < 355 for x, _ in anchors)


def test_bad_image_and_exclusions_rejected():
    a = rack()
    rgb = np.repeat(a[..., None], 3, axis=2)
    bad = a.astype(float)
    bad[30, 40] = float("nan")
    for y in (bad, a[:-1]):
        with pytest.raises(ValueError):
            select_shelf_anchors(rgb, y, REGION)
    with pytest.raises(ValueError):
        pick(a, [[0, 0, 401, 320]])
