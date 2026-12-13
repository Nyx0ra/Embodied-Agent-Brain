"""Controlled anchor-origin perturbations test selection, not video accuracy."""
import pytest

from scene_memory.split_rim import compare_rims
from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_rim_motion import _render, WINDOWS


def _case(origins, limit=2, *, step=250_000_000, shift=-5, barrier=None):
    ref = _render("wide", 0, 0, "clear")
    mid = _render("wide", shift, 0, "clear")
    mid[93:118, 24:69] = 185
    crops = [ref, ref, mid, ref, ref]
    rows = [compare_rims(ref, im, WINDOWS) for im in crops]
    for i, dy in zip((0, 1, 3, 4), origins, strict=True):
        rows[i]["offset_xy_px"] = [0, dy]
        for side in ("left", "right"):
            rows[i][side]["offset_xy_px"] = [0, dy]
    if barrier:
        rows[1] = dict(reason=barrier, offset_xy_px=None)
    result = temporal_rims(rows, [i*step for i in range(5)], crops, WINDOWS,
                           partial_runs=True, smooth_reference=ref, anchor_limit=limit)
    assert rows[2]["reason"] == "missing_side"
    attempt, = result["attempts"]
    if result["recovered"] and limit:
        assert attempt["right"]["offset_xy_px"] == rows[2]["right"]["offset_xy_px"]
    return result["status"], attempt


def test_choose_by_local_agreement_and_keep_direct_side():
    origins = (0, 1.6, 0, 1.6)
    assert _case(origins, 1)[0] == "unknown"
    status, a = _case(origins)
    assert status == "motion_2d"
    assert [m["anchor"] for m in a["matches"]] == [0, 3]
    assert a["offset_xy_px"] == pytest.approx([-5, 0], abs=.5)
    assert _case(origins, step=375_000_000)[0] == "motion_2d"
    status, a = _case(origins, step=375_000_001)
    assert status == "unknown" and a["banks"] == [[1], [3]]


def test_keep_supported_neighbors_even_if_distant_pair_agrees_better():
    status, a = _case((0, .45, .45, 0))
    assert status == "motion_2d"
    assert a["pairs"] > 1 and not a["smooth"]
    assert [m["anchor"] for m in a["matches"]] == [1, 3]


def test_conflicting_pairs_are_not_resolved_by_desired_motion():
    status, a = _case((-.75, .75, -.75, .75))
    assert status == "unknown" and a["reason"] == "conflicting_pairs"


@pytest.mark.parametrize("reason", ["unregistered", "hand_not_cleared", "sides_disagree"])
def test_no_skipping_conflicts_to_get_a_better_reference(reason):
    assert _case((0, 0, 0, 0), barrier=reason) == ("unknown", dict(index=2, reason="not_bracketed"))


@pytest.mark.parametrize("shift", [0, -.5, -1.5, -3])
def test_recovered_positions_never_prove_consistency(shift):
    status, a = _case((0, 0, 0, 0), shift=shift)
    assert status == "unknown" and a["reason"] == "recovered"
    assert [m["anchor"] for m in a["matches"]] == [1, 3]


@pytest.mark.parametrize("limit", [True, -1, 3])
def test_reject_unsupported_anchor_search(limit):
    with pytest.raises(ValueError, match="anchor limit"):
        _case((0, 0, 0, 0), limit)
