from dataclasses import replace

import numpy as np
import pytest

from scene_memory.active_reinspection import Option, Reading, recommend
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.recognition_review import compare_boxes, framing, inspect_regions
from scene_memory.recognition_utility import View


def option(frame, fit=1.):
    idx = ProjectedCoverage("desk", "map", 7, "v1", frozenset(range(6)))
    view = View(idx, 0., np.ones(6, bool), np.full((6, 3), 80.))
    return Option(frame, view, np.ones(6), np.array([1., 0., 0.]), .5, framing=fit)


def observed(o, kind="competing_regions", matched=(0, 1, 2), extra=()):
    vote = dict(kind=kind, rect=(0, 0, 100, 100), digest=str(o.frame),
                boxes=[[1, 1, 81, 81]] * 2 if kind == "unique" else [], reason="multiple_candidates")
    depth = tuple("matched" if i in matched else "unknown" for i in range(6))
    r = Reading(o, (vote,), depth)
    a = (.85, 56, (1, 1, 81, 81))
    b = (.89, 56, (35, 1, 81, 81))
    rows = [(a, *extra), (a if kind == "unique" else b,)]
    review, _ = inspect_regions(r, [(40+i, 30) for i in range(6)], rows, 56)
    return replace(r, review=review)


def test_extent_changes_request_another_exposure_only():
    a, b, c = option(1), option(2, .1), option(3)
    first = observed(a)
    assert first.review.kind == "extent_change"
    choices = [a, b, c]
    assert recommend(choices, [first], budget=2)["next"] == "clarify_target"
    decision = recommend(choices, [first], budget=2, policy="recognition", recheck=True)
    assert decision["frame"] == 3 and not decision["allows_3d_object_binding"]
    assert recommend(choices, [first], budget=1, recheck=True)["next"] == "budget_exhausted"
    for last, expected in [
            (observed(c, "unique"), "verify_identity"),
            (observed(c, "unique", (3, 4, 5)), "clarify_target"),
            (observed(c, "unique", (0, 1)), "clarify_target"),
            (observed(c), "clarify_target")]:
        result = recommend(choices, [first, last], budget=3, recheck=True)
        assert result["next"] == expected and not result["allows_motion"]


@pytest.mark.parametrize("extra", [(.6, 56, (30, 0, 95, 70)), (.87, 23, (1, 1, 81, 81))])
def test_competing_region_or_category_keeps_stop(extra):
    a, b = option(1), option(2)
    r = observed(a, extra=[extra])
    assert recommend([a, b], [r], budget=2, recheck=True)["next"] == "clarify_target"


def test_geometry_alone_cannot_resolve_ambiguity():
    a, b = (1, 1, 81, 81), (35, 1, 81, 81)
    ids = frozenset(range(6))
    assert compare_boxes(a, b, ids, ids) == "extent_change"
    assert compare_boxes(a, b, ids, {1, 2, 3}) == "unknown"
    assert compare_boxes(a, b, set(), set()) == "unknown"
    assert compare_boxes(a, (21, 1, 101, 81), ids, ids) == "unknown"
    assert compare_boxes(a, (80, 0, 140, 100), ids, ids) == "separate_regions"
    assert compare_boxes(a, a, ids, ids) == "consistent"


def test_invalid_scope_and_invalid_margin():
    a, b = option(1), option(2)
    with pytest.raises(ValueError):
        replace(observed(a), review=observed(b).review)
    with pytest.raises(ValueError):
        replace(observed(a), depth=("unknown",)*6)
    with pytest.raises(ValueError):
        recommend([a, replace(b, framing=None)], [observed(a)], budget=2, policy="recognition")
    with pytest.raises(ValueError):
        framing([[15, float("nan")]], (100, 100))
    assert framing([[0, 5], [40, 55]], (100, 100)) < framing([[30, 25], [70, 75]], (100, 100))
