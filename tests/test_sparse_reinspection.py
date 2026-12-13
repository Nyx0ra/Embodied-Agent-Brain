from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scene_memory.sparse_reinspection import SparseFrame, Station, next_look


def sample():
    rgb = np.full((40, 60, 3), [200, 120, 180], dtype=np.uint8)
    rgb[:, 40:] = [21, 20, 20]
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    data = buf.getvalue()
    points = np.array([(u, v, 650 if u < 40 else 450, *rgb[v, u])
                       for v in range(0, 40, 4) for u in range(0, 60, 4)], dtype=int)
    return data, points


def inspect(points, select, box=(0, 0, 60, 40)):
    data, _ = sample()
    frame = SparseFrame(sha256(data).hexdigest(), data, points)
    return frame.assess(frame.digest, box, "pink", select)


def test_other_surface_must_not_supply_target_depth():
    _, points = sample()
    ok = inspect(points, points[:, 0] < 40)
    assert ok["depth_mm"] == 650 and ok["nearer_gap_mm"] == 200
    assert ok["order"] == "nearer_neighbour" and ok["physical_identity"] == "unknown"
    bad = inspect(points, points[:, 0] >= 40)
    assert bad["state"] == "sample_conflict" and bad["depth_mm"] is None
    assert bad["order"] == "unknown"
    missing = inspect(points, np.zeros(len(points), bool))
    assert missing["state"] == "missing_depth" and missing["in_box"] == 150


def test_colour_cannot_override_two_layers():
    _, points = sample()
    points[::2, 2] += 300
    result = inspect(points, points[:, 0] < 40)
    assert result["state"] == "layer_ambiguity" and result["depth_mm"] is None


@pytest.mark.parametrize("z", [0, 100, 4001])
def test_invalid_depth(z):
    _, points = sample()
    points[:, 2] = z
    assert inspect(points, points[:, 0] < 40)["state"] == "missing_depth"


def test_repeated_and_disagreeing_pixel():
    _, points = sample()
    repeat = np.repeat(points[:1], 100, axis=0)
    assert inspect(repeat, np.ones(100, bool))["proposed"] == 1
    repeat[-1, 2] += 1
    assert inspect(repeat, np.ones(100, bool))["proposed"] == 0


def test_provenance_and_bounds():
    data, points = sample()
    digest = sha256(data).hexdigest()
    with pytest.raises(ValueError):
        SparseFrame("other", data, points)
    f = SparseFrame(digest, data, points)
    for key, box, proposal in [("foreign", (0, 0, 50, 40), points[:, 0] < 20),
                               (digest, (0, 0, 50, 40), np.ones(2, bool)),
                               (digest, (-1, 0, 50, 40), points[:, 0] < 20)]:
        with pytest.raises(ValueError):
            f.assess(key, box, "pink", proposal)
    points[0, 3] += 1
    with pytest.raises(ValueError):
        SparseFrame(digest, data, points)
    with pytest.raises(ValueError):
        SparseFrame(digest, data, points.astype(float))


VIEWS = [Station("start", "a", -1., 0., 0., 0.), Station("near", "b", -.5, 0., 0., 0.),
         Station("side", "c", 0., -1., 90., 3.)]
TARGET = [[0., 0.]]


def test_identity_request_changes_view_or_abstains():
    h = [dict(digest="a", state="supported", order="unknown")]
    assert next_look(VIEWS, TARGET, h, budget=2)["next"] == "review"
    assert next_look(VIEWS, TARGET, h, budget=2, lookalike=True)["frame"] == "side"
    h[0]["state"] = "missing_depth"
    assert next_look(VIEWS, TARGET, h, budget=2)["frame"] == "near"
    h[0]["state"] = "sample_conflict"
    assert next_look(VIEWS, TARGET, h, budget=2)["frame"] == "side"
    assert next_look(VIEWS[:2], TARGET, h, budget=2)["next"] == "need_new_evidence"
    assert next_look(VIEWS, TARGET, h, budget=1)["next"] == "budget_exhausted"


def test_angle_uncertainty_and_duplicate_views():
    assert not next_look([Station("x", "e", -1, 0, 10, 26)], TARGET, [], budget=1)["frame"]
    with pytest.raises(ValueError):
        next_look(VIEWS*2, TARGET, [], budget=1)
    with pytest.raises(ValueError):
        next_look(VIEWS, TARGET, [dict(digest="unbound")], budget=2)
    with pytest.raises(ValueError):
        next_look(VIEWS, [[np.nan, 1]], [], budget=2)


def test_requested_patch_is_on_target_side_but_never_creates_new_depth():
    from scene_memory.sparse_reinspection import sample_request
    data, points = sample()
    f = SparseFrame(sha256(data).hexdigest(), data, points)
    box = (0, 0, 60, 40)
    result = f.assess(f.digest, box, "pink", points[:, 0] >= 40)
    patch = sample_request(f, result, box, "pink")
    assert patch[2] <= 40 and patch[2]-patch[0] == patch[3]-patch[1] == 21
    assert result["depth_mm"] is None
    with pytest.raises(ValueError):
        sample_request(f, result, box, "green")
    with pytest.raises(ValueError):
        sample_request(f, result, (1, 0, 60, 40), "pink")
    assert sample_request(f, result, box, "pink", side=41) is None


def test_drop_foreground_requires_new_measurement_to_establish_order():
    data, points = sample()
    selected = points[:, 0] < 40
    points[:, 2] = 650
    assert inspect(points, selected)["order"] == "unknown"
    assert inspect(points[selected], selected[selected])["order"] == "unknown"


def test_one_sample_group_must_not_leak_into_another():
    from scripts.evaluate_619_sparse_reinspection import depth_controls
    data, points = sample()
    f = SparseFrame(sha256(data).hexdigest(), data, points)
    sel = points[:, 0] < 40
    result = depth_controls(f, np.where(sel, 1, 2), sel, (0, 0, 60, 40), "pink",
                            {"target": dict(index=1), "edge": dict(index=2)})
    assert result["no_z"]["state"] == "missing_depth"
    assert result["leave_out"]["edge"]["nearer_count"] == 0
    assert result["constant_z"]["order"] == "unknown"


def test_spread_can_find_surface_missed_by_centre():
    xy = [[1., 0.]]*4 + [[1., 2.]]*6
    s = Station("test", "d", 0., 0., 0., 0.)
    assert next_look([s], xy, [], budget=1)["frame"] == "test"
    assert next_look([s], [np.median(xy, axis=0)], [], budget=1)["frame"] is None
