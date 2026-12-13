"""Shelf-coordinate inputs with measured arcs. No physical stability labels."""
import copy

import pytest

from scene_memory.split_rim import compare_rims
from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_rim_motion import _render, WINDOWS


def image(dx=0, dy=0, cover=None):
    return _render("wide", dx, dy, "left_cover" if cover else "clear", cover_height=cover)


def check(crops, times=None):
    rows = [compare_rims(crops[0], im, WINDOWS) for im in crops]
    before = copy.deepcopy(rows)
    result = temporal_rims(rows, times or [i*300_000_000 for i in range(len(rows))], crops, WINDOWS)
    assert rows == before
    return result


@pytest.mark.parametrize("dx,dy", [(0, 0), (5, 0), (-5, 0), (0, 5), (5, -5)])
def test_single_partial_sample_is_measured_not_interpolated(dx, dy):
    ref = image()
    result = check([ref, ref, image(dx, dy, 25), ref, ref])
    assert result["direct_status"] == "unknown"
    assert result["recovered"] == 1 and result["unresolved"] == 0
    assert result["status"] == ("motion_2d" if dx or dy else "unknown")
    attempt, = result["attempts"]
    assert attempt["offset_xy_px"] == pytest.approx([dx, dy], abs=.5)
    assert [m["anchor"] for m in attempt["matches"]] == [1, 3]


def test_both_neighbors_must_supply_evidence_and_agree():
    ref, mid = image(), image(5, 0, 25)
    crops = [ref, ref, mid, ref, ref]
    rows = [compare_rims(ref, im, WINDOWS) for im in crops]
    times = [i*300_000_000 for i in range(5)]
    crops[3] = image(4, 0)
    # A mismatched subsequent anchor would place the same arc elsewhere.
    result = temporal_rims(rows, times, crops, WINDOWS)
    assert not result["recovered"] and result["status"] == "unknown"
    crops[3] = None
    assert temporal_rims(rows, times, crops, WINDOWS)["attempts"][0]["reason"] == "not_bracketed"


def test_inconsistent_partial_arcs_and_missing_ends_are_not_motion():
    ref = image()
    opposed = image(5, 0, 25)
    opposed[:, 120:] = image(-5, 0)[:, 120:]
    top_missing = image(5, 0)
    top_missing[:85, :120] = 185
    for mid in (opposed, top_missing, _render("wide", 5, 0, "right_missing")):
        result = check([ref, ref, mid, ref, ref])
        assert result["status"] == "unknown" and not result["recovered"]


def test_tall_narrow_cover_leaves_both_tips_to_the_right_of_the_obstacle():
    ref, mid = image(), image(5, 0, 95)
    # The obstacle ends at x=63. Both ends of the left arc are still visible.
    clean = image(5, 0)
    assert (mid[:, 64:104] == clean[:, 64:104]).all()
    result = check([ref, ref, mid, ref, ref])
    assert result["status"] == "motion_2d"
    assert result["attempts"][0]["offset_xy_px"] == pytest.approx([5, 0], abs=.5)


def test_adjacent_losses_last_sample_and_clock_gaps_never_chain():
    ref, mid = image(), image(5, 0, 25)
    for seq in ([ref, ref, mid, mid, ref], [ref, ref, ref, ref, mid]):
        result = check(seq)
        assert result["status"] == "unknown" and not result["recovered"]
    seq = [ref, ref, mid, ref, ref]
    sparse = check(seq, [0, 10, 20, 800_000_000, 1_100_000_000])
    assert not sparse["recovered"] and sparse["status"] == "unknown"
    with pytest.raises(ValueError):
        check(seq, [0, 1, 1, 2, 3])


def test_small_visible_drift_and_subthreshold_slip_do_not_pass_as_still():
    ref = image()
    assert check([ref]*5)["status"] == "consistent_2d"
    for dx in (.5, 1.5, 3):
        assert check([ref, ref, image(dx), ref, ref])["status"] == "unknown"
    assert check([image(dx) for dx in (0, 1.5, 3, 4.5, 6)])["status"] == "motion_2d"


def test_blocks_hard_failures_even_with_identical_images_on_both_sides():
    ref = image()
    paired = compare_rims(ref, ref, WINDOWS)
    for reason in ("hand_in_window", "unregistered", "missing_candidate", "sides_disagree"):
        rows = [paired, dict(reason=reason, offset_xy_px=None), paired]
        result = temporal_rims(rows, [0, 500_000_000, 1_000_000_000], [ref]*3, WINDOWS)
        assert result["status"] == "unknown" and not result["attempts"]
