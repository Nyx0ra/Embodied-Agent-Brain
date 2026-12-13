"""Known image shifts, partial occlusion and glare on synthetic arcs."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scene_memory.split_rim import compare_rims, soft_rim_comparison, summarize_rims
from test_split_rim import scene, WINDOWS, TIMES


def soft(image, limited=False):
    return compare_rims(scene(), image, WINDOWS, soft_edges=True, limit_gradient=limited)


@pytest.mark.parametrize("dx,dy", [(0, 0), (-5, 0), (0, 5), (5, -4)])
@pytest.mark.parametrize("effect", ["clean", "inner_spot", "blur", "small_cover"])
@pytest.mark.parametrize("limited", [False, True])
def test_soft_preserves_common_motion(dx, dy, effect, limited):
    image = scene(dx, dy)
    if effect == "inner_spot":
        image[76:81, 68:78] = 244
    if effect == "blur":
        image = gaussian_filter(image.astype(float), (1.2, 1.2, 0))
    if effect == "small_cover":
        image[77:83, 35:65] = 180
    row = soft(image, limited)
    assert row["offset_xy_px"] == pytest.approx([dx, dy], abs=1)
    first = soft(scene(), limited)
    status = summarize_rims([first, row, first], TIMES)["status"]
    assert status == ("motion_2d" if dx or dy else "consistent_2d")


@pytest.mark.parametrize("case", ["missing", "straight", "opposed", "out_of_range"])
def test_soft_retains_negative_cases(case):
    image = scene()
    if case == "missing":
        image[:, 130:] = 180
    if case == "straight":
        image = scene(shape="straight")
    if case == "opposed":
        image = scene(dy=4)
        image[:, 130:] = scene(dy=-4)[:, 130:]
    if case == "out_of_range":
        image = scene(dx=17)
    assert soft(image)["offset_xy_px"] is None
    assert soft(image, True)["offset_xy_px"] is None


@pytest.mark.parametrize("reason", ["missing_side", "hand_in_window", "missing_candidate", "unregistered"])
def test_shadow_never_fills_an_unavailable_primary(reason):
    result = soft_rim_comparison(dict(reason=reason), None, None, None, None, None)
    assert result == dict(reason="primary_unavailable", primary_reason=reason, offset_xy_px=None)
    assert soft_rim_comparison(dict(reason=reason), None, None, None, None, None,
                               limit_gradient=True) == result


@pytest.mark.parametrize("dx,effect", [(-5, "edge_spot"), (5, "cover")])
def test_local_interference_uses_same_threshold(dx, effect):
    im = scene(dx)
    if effect == "cover":
        im[75:87, 36:72] = 185
    else:
        y, x = np.indices(im.shape[:2])
        im[(im[..., 0] == 222) & ((x-56)**2+(y-65)**2 < 64)] = 240
    before, after = soft(im), soft(im, True)
    assert before["reason"] == "missing_side"
    assert before["left"]["score"] < .85 <= after["left"]["score"]
    assert after["offset_xy_px"] == pytest.approx([dx, 0], abs=.25)
    with pytest.raises(ValueError, match="requires soft edges"):
        compare_rims(scene(), im, WINDOWS, limit_gradient=True)
