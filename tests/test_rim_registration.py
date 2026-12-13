"""Independent perturbations of registration and the imaged prop."""
import numpy as np
import pytest

from scene_memory.rim_registration import _bounds, _contrast, audit_registration, control_anchors
from scene_memory.shelf_motion import ShelfMotion
from scene_memory.split_rim import registered_rims
from test_split_rim import WINDOWS, scene


IDENTITY = ShelfMotion(1+0j, 0j, (), 0)
REGION = [0, 0, 240, 170]
BOX = [50, 42, 103, 122]


def sides(left, right):
    return dict(reason="paired", left=dict(offset_xy_px=left), right=dict(offset_xy_px=right))


def test_translation_cancels_and_rotation_bounds_are_axis_specific():
    moved = ShelfMotion(1+0j, 10-4j, (), 0)
    assert _bounds(moved, IDENTITY, WINDOWS).tolist() == [0, 0]
    tilted = ShelfMotion(1+.01j, 10-4j, (), 0)
    # Extreme x separation is 215-24, y separation is 146-24.
    assert _bounds(tilted, IDENTITY, WINDOWS) == pytest.approx([1.22, 1.91])
    primary = sides([1, 0], [1, 0])
    other = sides([1, 1.91], [1, 0])
    result = _contrast(primary, other, tilted, IDENTITY, WINDOWS)
    assert result["excess_lower_bound_xy_px"] == pytest.approx([0, 0])
    other = sides([0, 1.5], [0, -1.5])
    other["reason"] = "sides_disagree"
    result = _contrast(primary, other, tilted, IDENTITY, WINDOWS)
    assert result["excess_lower_bound_xy_px"] == pytest.approx([0, 1.09])
    assert "offset_xy_px" not in result


def test_reserve_patches_disjoint_and_no_primary_fallback():
    rng = np.random.default_rng(37)
    ref = rng.integers(160, 246, (320, 400), dtype=np.uint8)
    rgb = np.repeat(ref[..., None], 3, axis=2)
    region = [80, 75, 320, 245]
    primary = [[x, y] for x in (50, 200, 350) for y in (42, 278)]
    assert control_anchors(rgb, ref, region, None, [])["anchors_xy"] is None
    pts = control_anchors(rgb, ref, region, primary, [])["anchors_xy"]
    assert pts and all(max(abs(x-u), abs(y-v)) > 30 for x, y in pts for u, v in primary)


def test_no_controls_does_not_remove_slide_or_override_missing_side():
    image, moved = scene(), scene(dx=5)
    current = [55, 42, 108, 122]
    primary = registered_rims(image, moved, REGION, IDENTITY, WINDOWS, BOX, current)
    args = (IDENTITY, {"anchors_xy": None}, REGION, WINDOWS,
            (image, image[..., 0]), (moved, moved[..., 0]), BOX, current)
    report = audit_registration(primary, *args)
    assert report["control"] == {"reason": "no_control_anchors"}
    assert primary["offset_xy_px"] == pytest.approx([5, 0], abs=1)
    # The window fills the image. Each half-pixel probe leaves the field of view.
    assert all(p["reason"] == "cropped" for p in report["probes"])
    assert report["sampling_decision"] == report["control_decision"] == "unknown"
    assert audit_registration(dict(reason="missing_side"), *args) == dict(
        reason="primary_unavailable", primary_reason="missing_side")


def test_conflicting_sides_stay_unmerged_under_diagnostic_sampling():
    ref = scene()
    image = scene(dy=4)
    image[:, 130:] = scene(dy=-4)[:, 130:]
    ref, image = [np.pad(a, ((1, 1), (1, 1), (0, 0))) for a in (ref, image)]
    region = [1, 1, 241, 171]
    primary = registered_rims(ref, image, region, IDENTITY, WINDOWS, BOX, BOX)
    report = audit_registration(primary, IDENTITY, {"anchors_xy": None}, region, WINDOWS,
                                (ref, ref[..., 0]), (image, image[..., 0]), BOX, BOX)
    assert report["left_minus_right_xy_px"] == pytest.approx([0, 8], abs=1)
    assert primary["reason"] == "sides_disagree" and primary["offset_xy_px"] is None
    assert all(p["reason"] == "sides_disagree" for p in report["probes"])
    assert report["sampling_decision"] == "unchanged"
