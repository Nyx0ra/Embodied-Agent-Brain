"""Known image translations behind a shelf post. No depth or contact labels."""
import numpy as np
import pytest

from scene_memory.split_rim import compare_rims, summarize_rims


WINDOWS = [[24, 24, 102, 147], [138, 24, 216, 147]]
TIMES = [0, 500_000_000, 1_000_000_000]


def scene(dx=0, dy=0, *, shape="oval"):
    # The textured shelf and the post remain fixed even when the bowl moves.
    y, x = np.indices((170, 240))
    grey = 153 + 12 * ((x // 7 + y // 9) % 2)
    rgb = np.repeat(grey[..., None], 3, axis=2).astype(np.uint8)
    if shape == "oval":
        mask = ((x-120-dx)/70)**2 + ((y-85-dy)/45)**2 <= 1
        rgb[mask] = [222, 101, 130]
    elif shape == "straight":
        rgb[:, 50:191] = [222, 101, 130]
    rgb[:, 110:130] = 246
    return rgb


def observe(aligned):
    return compare_rims(scene(), aligned, WINDOWS)


def test_internal_color_threshold_crossing_preserves_both_contours():
    ref = scene()
    ref[65:104, 76:98] = [200, 102, 105]
    changed = ref.astype(np.float32)
    changed[65:104, 76:98] = [208, 98, 108]
    rows = [compare_rims(ref, im, WINDOWS) for im in (ref, changed, ref)]
    for row in rows:
        assert row["offset_xy_px"] == pytest.approx([0, 0], abs=1)
    assert summarize_rims(rows, TIMES)["status"] == "consistent_2d"


@pytest.mark.parametrize("dx,dy", [(5, -4), (-5, 4), (0, 5), (-5, 0)])
def test_slide_and_return_is_detected_through_static_post(dx, dy):
    moved = observe(scene(dx, dy))
    assert moved["offset_xy_px"] == pytest.approx([dx, dy], abs=1)
    rows = [observe(scene()), moved, observe(scene())]
    assert summarize_rims(rows, TIMES)["status"] == "motion_2d"


@pytest.mark.parametrize("side", [0, 1])
def test_one_missing_arc_cannot_be_bridged(side):
    partial = scene()
    x, y, r, b = WINDOWS[side]
    partial[y:b, x:r] = scene(shape="empty")[y:b, x:r]
    assert compare_rims(partial, scene(), WINDOWS)["offset_xy_px"] is None
    gap = observe(partial)
    assert gap["offset_xy_px"] is None
    rows = [observe(scene()), gap, observe(scene())]
    assert summarize_rims(rows, TIMES)["status"] == "unknown"


@pytest.mark.parametrize("left,right", [(-5, 5), (5, 0)])
def test_disagreeing_arcs_must_not_be_averaged(left, right):
    conflicting = scene(left)
    conflicting[:, 120:] = scene(right)[:, 120:]
    conflict = observe(conflicting)
    assert conflict["offset_xy_px"] is None
    first = observe(scene())
    summary = summarize_rims([first, conflict, first], TIMES)
    assert summary["status"] == "unknown" and summary["paired"] == 2
    assert summary["max_disagreement_px"] > 2
    assert summary["paired_max_disagreement_px"] == pytest.approx(0)


@pytest.mark.parametrize("shape", ["empty", "straight"])
def test_a_matching_shelf_or_straight_edges_do_not_support_a_rim(shape):
    bare = scene(shape=shape)
    assert compare_rims(bare, bare, WINDOWS)["offset_xy_px"] is None
    assert observe(bare)["offset_xy_px"] is None


def test_short_or_sparse_samples_remain_unknown():
    rows = [observe(scene()) for _ in TIMES]
    for times in (TIMES[:2], [0, 300_000_000, 600_000_000], [0, 900_000_000, 1_000_000_000]):
        assert summarize_rims(rows[:len(times)], times)["status"] == "unknown"


def test_exclude_other_candidate_or_hand_in_second_window():
    from scene_memory.shelf_motion import ShelfMotion
    from scene_memory.split_rim import registered_rims

    rgb = scene()
    motion = ShelfMotion(1+0j, 0j, (0, 1, 2, 3), 0)
    partial = [50, 42, 103, 122]
    args = (rgb, rgb, [0, 0, 240, 170], motion, WINDOWS, partial)
    assert registered_rims(*args, partial)["reason"] == "paired"
    assert registered_rims(*args, [110, 45, 130, 105])["reason"] == "outside_window"
    assert registered_rims(*args, None)["reason"] == "missing_candidate"
    assert registered_rims(*args, partial, current_hands=[[145, 55, 175, 96]])["reason"] == "hand_in_window"


def test_inconclusive_displacement_or_clipped_peak():
    ref = observe(scene())
    rows = [ref, observe(scene(3)), ref]
    assert summarize_rims(rows, TIMES)["status"] == "unknown"
    assert observe(scene(16))["offset_xy_px"] is None


def test_invalid_windows_numbers_and_order():
    ref = scene()
    for windows in (WINDOWS[::-1], [WINDOWS[0]]*2, [WINDOWS[0], [138, 20, 216, 147]]):
        with pytest.raises(ValueError):
            compare_rims(ref, ref, windows)
    invalid = ref.astype(float)
    invalid[30, 40] = np.nan
    with pytest.raises(ValueError):
        compare_rims(ref, invalid, WINDOWS)
    with pytest.raises(ValueError):
        summarize_rims([observe(ref)] * 3, [0, 0, TIMES[-1]])
