"""Lower masks, multi-frame gaps and observation limits in shelf coordinates."""
import copy

import pytest

from scene_memory.split_rim import compare_rims
from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_rim_motion import _render, WINDOWS


def _lower(dx=0, dy=0):
    image = _render("wide", dx, dy, "clear")
    image[93:118, 24:69] = 185
    return image


def _run(samples, *, step=250_000_000, barrier=None, enabled=True, smooth=False):
    ref = _render("wide", 0, 0, "clear")
    crops = [ref, *samples, ref]
    rows = [compare_rims(ref, im, WINDOWS) for im in crops]
    if barrier:
        rows[2] = dict(reason=barrier, offset_xy_px=None)
    before = copy.deepcopy(rows)
    result = temporal_rims(rows, [i*step for i in range(len(rows))],
                           crops, WINDOWS, partial_runs=enabled, smooth_reference=ref if smooth else None)
    assert rows == before
    return result


@pytest.mark.parametrize("steps,expected", [
    ((0, -5, 0), "motion_2d"), ((-1.5, -3, -5), "motion_2d"),
    ((0, 0, 0), "unknown"), ((0, -.5, 0), "unknown"),
    ((0, -1.5, 0), "unknown"), ((0, -3, 0), "unknown"),
])
def test_each_covered_frame_is_measured_from_both_original_anchors(steps, expected):
    samples = [_lower(dx) for dx in steps]
    assert _run(samples, enabled=False)["recovered"] == 0
    result = _run(samples)
    assert result["status"] == expected and result["recovered"] == 3
    for i, attempt in enumerate(result["attempts"], 1):
        assert attempt["index"] == i and attempt["method"] == "upper"
        assert [m["anchor"] for m in attempt["matches"]] == [0, 4]
        assert attempt["offset_xy_px"] == pytest.approx([steps[i-1], 0], abs=.5)


def test_smoothing_cannot_fill_conflicts_or_promote_static_evidence():
    samples = [_lower(), _lower(-5), _lower()]
    with pytest.raises(ValueError, match="requires partial runs"):
        _run(samples, enabled=False, smooth=True)
    for reason in ("hand_not_cleared", "missing_candidate", "sides_disagree", "unregistered"):
        r = _run(samples, barrier=reason, smooth=True)
        assert r["status"] == "unknown" and not r["recovered"]
    for dx in (0, -.5, -1.5, -3):
        r = _run([_lower(), _lower(dx), _lower()], smooth=True)
        assert r["status"] == "unknown"
    r = _run(samples, smooth=True)
    assert r["status"] == "motion_2d" and r["recovered"] == 3
    assert r["attempts"][1]["offset_xy_px"] == pytest.approx([-5, 0], abs=.5)


def test_shadow_check_vetoes_cancellation_of_individual_arc_drift():
    ref = _render("wide", 0, 0, "clear")
    pair = compare_rims(ref, ref, WINDOWS)
    first = dict(pair, left=dict(offset_xy_px=[0, .9]), right=dict(offset_xy_px=[0, -.7]),
                 offset_xy_px=[0, .1], disagreement_px=1.6)
    last = dict(pair, left=dict(offset_xy_px=[0, -.6]), right=dict(offset_xy_px=[0, .5]),
                offset_xy_px=[0, -.05], disagreement_px=1.1)
    args = ([pair, first, last], [0, 500_000_000, 1_000_000_000], [ref]*3, WINDOWS)
    assert temporal_rims(*args, partial_runs=True)["status"] == "consistent_2d"
    review = temporal_rims(*args, partial_runs=True, smooth_reference=ref)
    assert review["status"] == "unknown" and review["reason"] == "individual_arc_drift"
    assert review["recovered"] == 0
    assert _run([ref]*3, smooth=True)["status"] == "consistent_2d"


def test_no_chain_across_long_or_incomplete_runs():
    pair = [_lower(), _lower(-5)]
    assert _run(pair, step=350_000_000)["status"] == "motion_2d"
    for samples, step in ((pair*2, 200_000_000), (pair, 375_000_001)):
        result = _run(samples, step=step)
        assert result["status"] == "unknown" and not result["recovered"]
    for reason in ("hand_not_cleared", "missing_candidate", "sides_disagree", "unregistered"):
        result = _run([_lower(), _lower(-5), _lower()], barrier=reason)
        assert result["status"] == "unknown" and not result["recovered"]
    blank = _lower(-5)
    blank[:] = 185
    assert not _run([_lower(), blank, _lower()])["recovered"]


@pytest.mark.parametrize("dx,dy", [(-5, 0), (5, 0), (0, -5), (0, 5)])
def test_visible_half_cannot_override_conflicting_motion(dx, dy):
    mid = _lower(dx, dy)
    mid[:, 120:] = _render("wide", -dx, -dy, "clear")[:, 120:]
    assert _run([_lower(), mid, _lower()], smooth=True)["status"] == "unknown"
    result = _run([_lower(), mid, _lower()])
    assert result["status"] == "unknown"
    assert all(a["reason"] != "recovered" for a in result["attempts"] if a["index"] == 2)
