import numpy as np
import pytest

from scene_memory.contact_review import adaptive, advise, segment, select_patch


BOX = (0, 0, 120, 70)


def scene(gap=0):
    rgb = np.full((70, 120, 3), (42, 95, 68), dtype=np.uint8)
    rgb[:, 43:70] = (10, 20, 19)
    depth = np.full((70, 120), 850, dtype=np.uint16)
    depth[:, 43:70] -= gap
    return rgb, depth


def test_contact_same_depth_separate_appearance_but_unknown_order():
    result = segment(*scene(), BOX, "green")
    assert result["competitor"][30, 55] and result["surface"][30, 30]
    assert not (result["competitor"] & result["surface"]).any()
    assert not result["stable"][30, 55]
    assert not result["separated"]
    assert advise(result, BOX, recognition=.97, question="surface")["next"] == "review_existing"
    assert advise(result, BOX, recognition=.97, question="order")["next"] == "request_new_view"
    assert advise(result, BOX, recognition=.97, question="order", spent=True)["next"] == "unknown"


def test_separated_layers_do_not_establish_identity():
    result = segment(*scene(130), BOX, "green")
    assert result["separated"]
    assert advise(result, BOX, recognition=.97, question="order")["next"] == "review_existing"
    for q in ("surface", "identity", "order"):
        verdict = advise(result, BOX, recognition=.97, question=q, lookalike=True)
        assert verdict["next"] == "request_new_view" and verdict["physical_identity"] == "unknown"
    assert advise(result, BOX, recognition=.97, question="identity")["next"] == "request_new_view"


def test_no_depth_does_not_create_surface_measurement():
    rgb, z = scene()
    z[:] = 0
    result = segment(rgb, z, BOX, "green")
    assert result["surface"].any() and not result["stable"].any()
    assert not result["separated"] and select_patch(result, BOX) is None
    assert advise(result, BOX, recognition=.97, question="surface")["reason"] == "weak_surface"


def test_wrong_colour_and_invalid_rasters():
    rgb, z = scene()
    assert not segment(rgb, z, BOX, "light_blue")["surface"].any()
    with pytest.raises(ValueError):
        segment(rgb, z.astype(float), BOX, "green")
    with pytest.raises(ValueError):
        segment(rgb, z, (-1, 0, 2, 2), "green")
    with pytest.raises(ValueError):
        segment(rgb, z[1:], BOX, "green")
    with pytest.raises(ValueError):
        segment(rgb, z, BOX, "pink")


def test_depth_change_rejects_conflicting_sample():
    rgb, z = scene()
    z[30, 20] = 440
    result = segment(rgb, z, BOX, "green")
    assert result["surface"][30, 20] and not result["stable"][30, 20]


def test_nonrecursive_adaptive_choice():
    s = np.array([(x, y, 800+x) for x in range(0, 40, 2) for y in range(0, 40, 2)])
    assert adaptive(s, (21, 21))["choice"] == "nearest"
    with pytest.raises(ValueError):
        adaptive(s, (20, 20))
    ring = s[np.linalg.norm(s[:, :2]-20, axis=1) > 7]
    assert adaptive(ring, (20, 20))["choice"] == "plane"
    ring[ring[:, 0] > 20, 2] += 150
    assert adaptive(ring, (20, 20))["adaptive"] is None


def test_unknown_if_no_observations():
    assert adaptive(np.zeros((0, 3), dtype=int), (9, 9))["choice"] == "unknown"


def test_recognition_changes_view_demand_without_overriding_layer_conflict():
    review = segment(*scene(), BOX, "green")
    for low in (None, .4):
        for question in ("surface", "order"):
            result = advise(review, BOX, question=question, recognition=low)
            assert result["reason"] == "weak_recognition"
            assert result["next"] == "request_new_view"
            assert advise(review, BOX, question=question, recognition=low, spent=True)["next"] == "unknown"
    for invalid in (False, float("nan"), -1, 1.01):
        with pytest.raises(ValueError):
            advise(review, BOX, question="surface", recognition=invalid)
    assert advise(review, BOX, question="order", recognition=1.)["reason"] == "layers_unresolved"


def test_depth_edge_excludes_neighbour_even_on_stable_colour():
    rgb, z = scene()
    z[30, 20] = 500
    review = segment(rgb, z, BOX, "green")
    assert review["before_boundary"][30, 21] and not review["stable"][30, 21]
    assert review["stable"][30, 23]
