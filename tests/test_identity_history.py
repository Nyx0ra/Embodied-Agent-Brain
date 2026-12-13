from dataclasses import replace

import numpy as np
import pytest

from scene_memory.identity_history import (
    Exposure, Proposal, assess_pair, core_depth, history_support,
)
from scene_memory.observation_demand import ProjectedCoverage


IDX = ProjectedCoverage("task", "version", 79, "mask", frozenset(range(15)))


def sample(frame, pts=range(6), z=.9):
    ids = frozenset(pts)
    a = Proposal((0, 0, 100, 100), .9, ids, .8)
    b = Proposal((45, 0, 100, 100), .8, ids, z)
    return Exposure(IDX, frame, str(frame), (.1*frame, 0., 0.), (0., 0., 1.), ids, ((a,), (b,)))


def judge(*prefix, **kw):
    return assess_pair(prefix, (0, 0), (1, 0), **kw)


def test_history_requires_disjoint_views_not_just_more_boxes():
    a, b = sample(1), sample(2)
    assert judge(a)["kind"] == "unknown"
    assert judge(a, b, use_history=False)["kind"] == "unknown"
    assert judge(a, b)["kind"] == "compatible"
    assert judge(a, replace(b, centre_m=a.centre_m))["kind"] == "unknown"
    assert judge(a, replace(b, digest=a.digest))["views"] == (2,)
    assert judge(a, sample(18))["views"] == (18,)
    assert judge(a, sample(18))["kind"] == "unknown"
    assert judge(a, b, sample(3), sample(4))["views"] == (2, 3, 4)


def test_current_conflict_dominates_votes_even_for_an_identical_box():
    old = [sample(f) for f in range(5)]
    last = sample(5, z=2.3)
    a, b = last.directions
    last = replace(last, directions=(a, (replace(b[0], box=a[0].box),)))
    result = judge(*old, last)
    assert result["kind"] == "separate" and not result["allows_3d_object_binding"]
    assert judge(*old, sample(5, z=None))["kind"] == "unknown"
    assert judge(*old, sample(5, range(7, 14)))["kind"] == "unknown"


def test_no_identity_hopping_or_cross_task_votes():
    a, b, c = sample(1), sample(2, range(3, 9)), sample(3, range(6, 12))
    assert history_support([a, b, c], c.matched) == ((2, 3), frozenset((6, 7, 8)))
    for prefix in ([a, a], [b, a], [a, replace(b, index=replace(IDX, binding="other"))]):
        with pytest.raises(ValueError):
            judge(*prefix)
    with pytest.raises(ValueError):
        replace(a, matched=frozenset())
    with pytest.raises(ValueError):
        replace(a, axis=(0., 0., 0.))


def test_repeated_matches_do_not_override_a_competing_layer():
    last = sample(3)
    a, b = last.directions
    mixed = replace(last, directions=(a+(replace(a[0], core_m=1.9),), b))
    assert judge(sample(1), sample(2), mixed)["kind"] == "unknown"
    weak = replace(last, directions=(a, (replace(b[0], rival=True),)))
    assert judge(sample(1), sample(2), weak)["kind"] == "unknown"


def test_masked_pixels_are_not_evidence():
    d = np.ones((60, 60))
    box = (0, 0, 60, 60)
    mask = np.ones(d.shape, bool)
    assert core_depth(d, mask, box) is None
    mask[:, :] = False
    d[18:42] = float("nan")
    assert core_depth(d, mask, box) is None
    d[18:42] = .8
    assert core_depth(d, mask, box) == .8


def test_background_core_cannot_promote_a_foreground_anchor():
    current = sample(3)
    (a,), (b,) = current.directions
    far = replace(a, core_m=2.7, anchor_m=1.)
    near = replace(b, core_m=1., anchor_m=1.)
    for second, reason in ((near, "mixed_depth_layers"), (far, "off_anchor_depth")):
        mixed = replace(current, directions=((far,), (second,)))
        decision = judge(sample(1), sample(2), mixed)
        assert decision["kind"] == "unknown" and decision["reason"] == reason
    with pytest.raises(ValueError):
        replace(a, anchor_m=float("inf"))
