from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scene_memory.target_visibility import project, complement, overlap
from scripts.evaluate_619_bowl_pixels import probe, judge


K = dict(image_width=101, image_height=81, fx=100., fy=100., cx=50., cy=40.)


def test_scale_uses_optical_depth_not_slant_and_requires_full_width():
    p = project([[0, 0, 1], [.3, 0, 1], [0, 0, 2], [.49, 0, 1], [0, 0, -1]], K)
    assert p.distance[1] > p.distance[0]
    assert p.sampled(.12, 12).tolist() == [True, True, False, False, False]
    assert p.sampled(.12, 6).tolist() == [True, True, True, False, False]


def test_bad_projection():
    with pytest.raises(ValueError):
        project([[1, np.nan, 1]], K)
    with pytest.raises(ValueError):
        project([[1, 0, 1]], dict(K, fx=0))
    with pytest.raises(ValueError):
        project([[1, 0, 1]], K).sampled(0, 32)


def test_no_clear_line_from_invalid_masked_farther_or_outside():
    p = project([[i/100, 0, 1] for i in [0, 1, 2, 3, 4, 5, 51, -51]], K)
    depth = np.ones(p.shape)
    depth[40, 50:55] = [1.04, .8, 1.3, np.nan, 0]
    excluded = np.zeros(p.shape, bool)
    excluded[40, 55] = True
    assert p.depth_states(depth, excluded, .055).tolist() == [
        "matched", "nearer", "farther", "unknown", "unknown", "unknown", "outside", "outside"]
    with pytest.raises(ValueError):
        p.depth_states(depth.T, excluded, .05)


def test_partial_views_vs_best_and_unknown():
    result = complement([[1, 1, 2], None, [1, 2], [2, 3]])
    assert result["union"] == 3 and result["beyond_best"] == 1
    assert result["steps"][1] is None and result["steps"][2]["new"] == 0
    assert complement([None])["best"] is None
    assert complement([[], []])["best"] == 0


def test_same_box_evaluated_before_and_after_occlusion():
    buf = BytesIO()
    Image.new("RGB", (640, 480)).save(buf, format="PNG")
    roi = (220, 120, 412, 280)
    clear, meta = probe(buf.getvalue(), roi, None, "clear", 0)
    assert clear == buf.getvalue() and meta["roi"] == list(roi)
    _, masked = probe(clear, roi, 48, "bottom", .5)
    _, control = probe(clear, roi, 48, "control", .5)
    assert masked["width_input_px"] == 48 and masked["roi"] == control["roi"]
    assert overlap(masked["strip"], masked["roi"]) == .5
    assert overlap(control["strip"], control["roi"]) == 0


def test_only_consistent_localised_unique_counts():
    roi = [0, 0, 10, 10]
    candidate = dict(bbox_xyxy=roi, reflected_box=roi)
    result = dict(status="unique", candidates=[candidate])
    assert judge(result, roi)["unique_at_roi"]
    assert not judge(dict(result, status="ambiguous"), roi)["unique_at_roi"]
    candidate["reflected_box"] = [20, 20, 30, 30]
    assert not judge(result, roi)["unique_at_roi"]
    assert judge(result, roi)["proposal_at_roi"]
    with pytest.raises(ValueError):
        overlap(roi, [2, 3, 2, 5])
