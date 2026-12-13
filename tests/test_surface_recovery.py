from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scene_memory.sparse_reinspection import SparseFrame
from scene_memory.surface_recovery import Witness, corroborate, estimate, surface_samples


def patch():
    return np.array([(x, y, 600+x) for x in range(0, 41, 4) for y in range(0, 41, 4)])


def test_mask_before_fit_and_no_extrapolation():
    s = patch()
    result = estimate(s, (20, 20), gap_px=6)
    assert result["reason"] == "estimate_only"
    assert abs(result["plane"]-620) < 1.
    s[np.linalg.norm(s[:, :2]-20, axis=1) <= 6, 2] = 1000
    assert estimate(s, (20, 20), gap_px=6) == result
    assert estimate(s, (0, 0), gap_px=0)["reason"] == "open_edge"


def test_depth_jump_and_missing():
    s = patch()
    s[s[:, 0] >= 20, 2] += 200
    assert estimate(s, (20, 20), gap_px=5)["reason"] == "discontinuity"
    s[:, 2] = 0
    assert estimate(s, (20, 20), gap_px=0)["reason"] == "empty"


@pytest.mark.parametrize("gap", [-1, 20, np.nan, 1.1, True])
def test_invalid_gap(gap):
    with pytest.raises(ValueError):
        estimate(patch(), (20, 20), gap_px=gap)


def test_source_isolation():
    buf = BytesIO()
    Image.new("RGB", (44, 44), (200, 130, 170)).save(buf, "PNG")
    image = buf.getvalue()
    s = patch()
    data = np.column_stack((s, np.tile([200, 130, 170], (len(s), 1))))
    frame = SparseFrame(sha256(image).hexdigest(), image, data)
    sel = s[:, 0] < 24
    review = frame.assess(frame.digest, (0, 0, 44, 44), "pink", sel)
    pts = surface_samples(frame, review, sel)
    assert len(pts) == sel.sum() and (pts[:, 0] < 24).all()
    with pytest.raises(ValueError):
        surface_samples(frame, dict(review, digest="foreign"), sel)
    with pytest.raises(ValueError):
        surface_samples(frame, review, ~sel)
    empty = np.zeros(len(s), dtype=bool)
    missing = frame.assess(frame.digest, (0, 0, 44, 44), "pink", empty)
    assert not len(surface_samples(frame, missing, empty))


def shot(i, ids):
    return Witness("task/map", i, str(i), (i*.1, 0., 0.), (1., 0., 0.), frozenset(ids), True)


A = shot(1, (1, 2, 3, 4))
B = shot(2, (2, 3, 4, 5, 6))
C = shot(3, (1, 2, 5, 6))


def test_partial_reappearance_needs_two_direct_links():
    result = corroborate(A, B, C)
    assert not result["first"] and result["dual"]
    assert result["physical_identity"] == "unknown"
    assert not corroborate(A, B, shot(3, (2, 5, 6)))["dual"]
    assert not corroborate(A, B, replace(C, compatible=False))["dual"]
    assert not corroborate(A, B, replace(C, digest=A.digest))["dual"]


def test_first_only_does_not_force_dual_review():
    d = shot(3, (1, 2, 3))
    assert corroborate(A, B, d)["dual"]
    other = shot(2, (2, 3, 4, 7))
    new = shot(1, (1, 2, 3, 4, 5))
    result = corroborate(new, other, shot(3, (1, 2, 5)))
    assert result["first"] and not result["dual"]


@pytest.mark.parametrize("other", [replace(B, scope="other"), replace(B, digest=A.digest),
                                   replace(B, frame=3), replace(B, centre_m=A.centre_m),
                                   replace(B, compatible=False), shot(2, (1, 2, 9))])
def test_invalid_witness(other):
    with pytest.raises(ValueError):
        corroborate(A, other, C)


def test_alternate_replay_is_not_new_support():
    again = replace(B, frame=4)
    result = corroborate(A, B, again)
    assert result["first"] and not result["dual"] and result["reason"] == "repeat"


def test_blocking_recomputes_review_and_never_writes_measurements():
    from scripts.evaluate_619_surface_recovery import blocked, propose_unmeasured
    buf = BytesIO()
    Image.new("RGB", (44, 44), (200, 130, 170)).save(buf, "PNG")
    image = buf.getvalue()
    s = patch()
    data = np.column_stack((s, np.tile([200, 130, 170], (len(s), 1))))
    frame = SparseFrame(sha256(image).hexdigest(), image, data)
    sel = np.ones(len(s), dtype=bool)
    box = (0, 0, 44, 44)
    trials = blocked(frame, box, "pink", sel, 8)
    assert len({tuple(t["pixel"]) for t in trials}) == len(s)
    assert any(t["plane"] is not None for t in trials)
    review = frame.assess(frame.digest, box, "pink", sel)
    surface = surface_samples(frame, review, sel)
    estimates = propose_unmeasured(frame, review, surface)["grid"]
    assert estimates and not {(e["u"], e["v"]) for e in estimates} & set(map(tuple, s[:, :2]))
    assert np.array_equal(frame.samples, data)
