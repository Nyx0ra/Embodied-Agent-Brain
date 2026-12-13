"""Synthetic display pixels only. The tests do not establish physical placement."""
import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter

from scene_memory.shelf_motion import compare_candidate, motion_summary, register_shelf


ANCHORS = [(44, 40), (130, 40), (216, 40), (44, 160), (130, 160), (216, 160)]
REGION = [84, 66, 176, 134]
BOX = [110, 90, 150, 110]
TIMES = [0, 500_000_000, 1_000_000_000]
RACK = np.random.default_rng(57).integers(0, 160, (200, 260), dtype=np.uint8)


def frame(dx, dy, slide=0, color=(235, 80, 105)):
    rgb = np.repeat(np.roll(RACK, (dy, dx), axis=(0, 1))[:, :, None], 3, axis=2)
    x, y, r, b = BOX
    box = [x+dx+slide, y+dy, r+dx+slide, b+dy]
    rgb[box[1]:box[3], box[0]:box[2]] = color
    return rgb, box


def observation(dx=0, dy=0, *, missing=False, **kwargs):
    before, _ = frame(0, 0)
    after, box = frame(dx, dy, **kwargs)
    motion = register_shelf(before[..., 0], after[..., 0], ANCHORS, REGION,
                            excluded=[BOX], current_excluded=[box])
    assert motion is not None
    return compare_candidate(motion, before, after, BOX, None if missing else box, REGION)


def test_camera_motion_removed_in_local_coordinates():
    rows = [observation(), observation(-12, 9), observation(17, -8)]
    for row in rows:
        assert row["relative_xyxy"] == pytest.approx(BOX)
        assert row["projection"] == "inside" and row["changed_fraction"] == 0
    report = motion_summary(rows, TIMES)
    assert report["motion_2d"] == "consistent_visible_patch"
    assert report["raw"]["centre_span_xy_px"] == [29, 17]
    assert report["relative"]["max_edge_span_px"] == pytest.approx(0)


def test_small_zoom_and_roll_about_the_rack_centre():
    anchors = [(x, y) for x in (30, 130, 230) for y in (50, 150)]
    ref = gaussian_filter(RACK.astype(float), .8)
    # Scipy resamples in (row, col) order. The known forward map uses (x, y).
    centre = np.array([100, 130])
    inverse = np.linalg.inv([[1.02, .02], [-.02, 1.02]])
    after = affine_transform(ref, inverse, offset=centre - inverse @ centre, order=1)
    motion = register_shelf(ref, after, anchors, REGION)
    assert motion.factor == pytest.approx(1.02 + .02j)
    assert motion.offset == pytest.approx(-.6 - 4.6j)


def test_intermediate_slide_hidden_by_opposite_camera_motion():
    rows = [observation(), observation(14, slide=-14), observation()]
    report = motion_summary(rows, TIMES)
    assert report["raw"]["max_edge_span_px"] == 0
    assert report["relative"]["max_edge_span_px"] == pytest.approx(14)
    assert report["motion_2d"] == "change_or_jitter"


def test_identical_boxes_do_not_override_changed_appearance_or_occlusion():
    first, last = observation(), observation(12)
    changed = observation(6, color=(235, 180, 105))
    assert motion_summary([first, changed, last], TIMES)["motion_2d"] == "change_or_jitter"
    gap = observation(6, missing=True)
    assert gap["projection"] == "unknown" and gap["changed_fraction"] is None
    assert motion_summary([first, gap, last], TIMES)["motion_2d"] == "unknown"
    rgb, box = frame(0, 0)
    unregistered = compare_candidate(None, rgb, rgb, box, box, REGION)
    report = motion_summary([first, unregistered, last], TIMES)
    assert report["registered"] == 2 and report["motion_2d"] == "unknown"


def test_ambiguous_repeated_or_untextured_patches():
    repeated = np.tile(RACK[:10, :10], (20, 26))
    for a in (repeated, np.zeros_like(RACK)):
        assert register_shelf(a, np.roll(a, 7, axis=1), ANCHORS, REGION) is None
    one_side = [(x, 42) for x in (40, 100, 160, 220)]
    assert register_shelf(RACK, RACK, one_side, REGION) is None


def test_disagreeing_anchors_and_exclusions():
    shifted = np.roll(RACK, 8, axis=1)
    shifted[:100] = np.roll(RACK[:100], -9, axis=1)
    assert register_shelf(RACK, shifted, ANCHORS, REGION) is None
    assert register_shelf(RACK, RACK, ANCHORS, REGION, excluded=[[0, 0, 260, 60]]) is None
    assert register_shelf(RACK, RACK, ANCHORS, REGION, current_excluded=[[0, 0, 260, 60]]) is None


def test_one_bad_landmark_does_not_drag_consensus():
    shifted = np.roll(RACK, -11, axis=1)
    shifted[:80, :80] = RACK[:80, :80]
    motion = register_shelf(RACK, shifted, ANCHORS, REGION)
    assert motion.inliers == (1, 2, 3, 4, 5)
    assert motion.offset == pytest.approx(-11)


@pytest.mark.parametrize("point", [(10, 45), (120, 90), (130, 42)])
def test_reject_cropped_target_or_duplicate_anchor(point):
    with pytest.raises(ValueError):
        register_shelf(RACK, RACK, [point, *ANCHORS[1:]], REGION)


def test_clipping_unknown_and_out_of_bounds_rejected():
    before, _ = frame(0, 0)
    after, box = frame(12, 0)
    motion = register_shelf(before[..., 0], after[..., 0], ANCHORS, REGION)
    for ref, cur in (([230, 80, 258, 110], box), (BOX, [0, 80, 30, 110])):
        row = compare_candidate(motion, before, after, ref, cur, REGION)
        assert row["projection"] == "unknown" and row["relative_xyxy"] is None
    with pytest.raises(ValueError):
        compare_candidate(motion, before, after, BOX, [235, 80, 261, 110], REGION)
    invalid = after.astype(float)
    invalid[100, 120] = np.nan
    with pytest.raises(ValueError):
        compare_candidate(motion, before, invalid, BOX, box, REGION)


def test_partial_overlap_is_not_inside_or_outside():
    assert observation(slide=32)["projection"] == "unknown"
    assert observation(slide=72)["projection"] == "outside"


def test_reject_bad_timestamps_and_abstain_when_sparse_or_short():
    rows = [observation(i) for i in range(3)]
    for times in ([0, 500_000_000, 900_000_000], [0, 900_000_000, 1_500_000_000]):
        assert motion_summary(rows, times)["motion_2d"] == "unknown"
    for times in ([0, 0, 1], [0, 2, 1], [0, 1], [0, 1, float("nan")]):
        with pytest.raises(ValueError):
            motion_summary(rows, times)
