import numpy as np
import pytest

from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.recognition_utility import View, choose, progress


def view(*widths, yaw=0, task="a"):
    index = ProjectedCoverage(task, "g", 374, "cloud", frozenset(range(len(widths))))
    return View(index, yaw, np.array([x is not None for x in widths], bool),
                np.array([[0 if x is None else x]*3 for x in widths], float).reshape(-1, 3))


def station(m, original, fixed):
    return m, dict(archive=original, fixed=fixed)


def pick(routes, shots=1, limit=1, mode="target", start=0):
    return choose(routes, shots=shots, limit_m=limit, start_yaw=start, mode=mode)


def test_repetition_upgrade_clipping_saturation_and_novelty():
    a = view(24, None)
    b = view(48, 0)
    c = view(12, 120)
    assert progress([a, a, b, c]) == (.25, .25, .5, 1.5)
    assert progress([b], area=True) == (2.,)
    assert progress([a, None]) is None
    assert progress([view()]) is None
    assert progress([view(0)]) == (0.,)


def test_width_scenarios_do_not_swap_across_frames():
    v = view(0)
    a = View(v.index, 0, v.visible, np.array([[48, 72, 0]]))
    b = View(v.index, 0, v.visible, np.array([[24, 36, 48]]))
    assert progress([a, b])[-1] == pytest.approx((48+72+48)/288)


def test_budget_chooses_complete_route_and_never_joins_stations():
    a, b, z = view(96, None), view(None, 96), view(None, None)
    routes = {"left": [station(1, a, z), station(2, z, a)],
              "right": [station(1, z, z), station(2, b, z)]}
    assert pick(routes, 2, 2).score == 1
    assert pick(routes, 2, 1) is None
    assert pick(routes, 3, 3) is None
    assert pick(routes, 1, 1).route == "left"
    assert pick(routes, 1, 1, "fixed").score == 0


def test_target_prefers_resolution_area_prefers_more_cells():
    r = {"a": [station(1, view(24, 24), view(96, None))]}
    assert pick(r).directions == ("fixed",)
    assert pick(r, mode="area").directions == ("archive",)
    assert pick(r, mode="archive").score == .5


def test_turn_limit_across_steps_and_wraparound():
    a = [station(0, view(0, yaw=179), view(0, yaw=179)),
         station(1, view(96, yaw=-179), view(0, yaw=179))]
    assert pick({"a": a}, 2, start=179).turn_deg == 2
    b = [station(1, view(48, yaw=100), view(0)),
         station(2, view(96, yaw=-100), view(0))]
    assert pick({"b": b}, 2, 2).directions == ("fixed", "archive")
    assert pick({"b": b}, 2, 2, "archive") is None


def test_missing_or_mismatched_evidence():
    assert pick({"a": [station(0, None, None)]}) is None
    with pytest.raises(ValueError):
        pick({"a": [station(0, view(96), view(96, task="b"))]})
    with pytest.raises(ValueError):
        pick({"a": [station(0, view(96), view(96, yaw=5))]})
    with pytest.raises(ValueError):
        view(float("nan"))
    with pytest.raises(ValueError):
        pick({}, limit=float("nan"))
    with pytest.raises(ValueError):
        pick({"a": [station(1, view(1), view(1)), station(.5, view(2), view(2))]}, 2)
