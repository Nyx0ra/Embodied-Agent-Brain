"""Static map and controlled input only. No robot start is inferred here."""
from copy import deepcopy
from math import atan2, pi
import os
from types import SimpleNamespace

import numpy as np
import pytest

from scene_memory.d3_nav_pack import load_nav_pack
from scene_memory.d3_nav_stations import BASE
from scene_memory.single_cup_station import _rank, _steps, select_single_cup_station


def test_corridor_respects_corners_and_detours():
    labels = np.ones((5, 5), dtype=int)
    labels[:4, 2] = 0
    assert _steps(labels, (1, 0))[3, 0] == 10
    labels[4, 3] = 0
    assert (3, 0) not in _steps(labels, (1, 0))
    with pytest.raises(ValueError, match="start_clearance_uncertain"):
        _steps(labels, (2, 0))


def test_heading_and_work_point_change_the_selected_station():
    grid = SimpleNamespace(labels=np.ones((5, 5), dtype=int), res=1., origin=[0, 0], cells=None)
    samples = [dict(sample=i, scene_pose=dict(x=x, y=2.5, yaw=.7)) for i, x in enumerate([1.5, 3.5])]
    request = dict(work_xy_m=[2.5, 2.5], distance_m=[.4, 1.6], start_pose=dict(x=2.5, y=1.5, yaw=0.))
    seen = []

    def owner(cells, origin, resolution, goal, *, radius, limit):
        assert limit == 0 and radius == 2
        seen.append(goal)
        return goal, 0.

    def point(grid, pose):
        return dict(free=True, cell=[int(pose["x"]), int(pose["y"])])

    def choose():
        return _rank(grid, point, owner, 2, .35, samples, request, {})

    assert choose()["sample"] == 0
    request["start_pose"]["yaw"] = -pi
    assert choose()["sample"] == 1
    request["work_xy_m"] = [2.4, 3.]
    request["distance_m"] = [1., 1.1]
    choice = choose()
    assert choice["sample"] == 0 and seen[-1][2] == pytest.approx(atan2(.5, .9))
    assert choice["selected_goal"]["yaw"] == seen[-1][2]
    grid.labels[:, 1] = 0
    with pytest.raises(ValueError, match="no_station_with_static_corridor"):
        choose()


@pytest.fixture(scope="module")
def pack():
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    from scripts.review_619_stations import ARCHIVE, PAIR

    if not (ARCHIVE.parent / PAIR).exists():
        pytest.skip("optional 619 delivery")
    return load_nav_pack(ARCHIVE.parent / PAIR, ARCHIVE / "scene.zip")


@pytest.fixture
def trial(pack):
    # Controlled yaw and #40 sample 87 XY, explicitly NOT a localization measurement.
    return dict(map_version=pack.report["map_version"], frame_id=pack.report["frame_id"],
                unit="m", angle_unit="rad", table_id=41, table_ref="controlled-41",
                work_xy_m=[-12.65, -2.94], start_pose=dict(x=-12.81911, y=-.73285, yaw=-1.57),
                start_ref="controlled-start", distance_m=[.4, 1.3])


def unchanged(cells, origin, resolution, goal, *, radius, limit):
    return goal, 0.


def test_archived_table_with_controlled_start_and_real_filter_if_available(pack, trial):
    owner, radius = unchanged, 1
    if os.environ.get("G1_NAV_ROOT"):
        from scripts.review_619_stations import _desktop_filter
        checked, _, cells, _ = _desktop_filter()
        if cells in (1, 2):
            owner, radius = checked, cells
    before = deepcopy(trial)
    result = select_single_cup_station(pack, trial, backoff=owner, goal_inflation_cells=radius)
    assert trial == before
    assert result["status"] == "candidate", result
    pose = result["selected_goal"]
    assert pose["yaw"] == pytest.approx(atan2(-2.94-pose["y"], -12.65-pose["x"]))
    assert result["reference_layer"] == BASE and result["corridor_length_m"] > 0
    assert .4 <= result["work_distance_m"] <= 1.3
    assert result["reachable"] is result["visible"] is None
    assert result["sent"] is result["execution_authorized"] is result["arm_reach_verified"] is False
    assert result["after_boxes"] == result["candidate_count"] + sum(result["excluded"].values())
    # A different table is supplied explicitly. The off-axis work point stays on that table.
    trial.update(table_id=29, table_ref="controlled-29", work_xy_m=[-16., -2.3])
    other = select_single_cup_station(pack, trial, backoff=owner, goal_inflation_cells=radius)
    assert other["status"] == "candidate" and other["table_id"] == 29, other
    assert other["selected_goal"] != pose


@pytest.mark.parametrize("difference", [
    dict(table_id=True), dict(table_id=0), dict(table_ref=""), dict(frame_id="world"),
    dict(grid_sha256="another"), dict(map_version="other"), dict(unit="cm"),
    dict(work_xy_m=[-12., -3.8]), dict(work_xy_m=[-12., float("nan")]),
    dict(distance_m=[1., .4]), dict(start_ref=None),
    dict(start_pose=dict(x=-12., y=-3., yaw=0.)),
    dict(start_pose=dict(x=-12., y=-2., yaw=180.)),
    dict(start_pose=dict(x=-20., y=1., yaw=0.)),
])
def test_reject_unbound_or_invalid_inputs(pack, trial, difference):
    result = select_single_cup_station(pack, dict(trial, **difference), backoff=unchanged)
    assert result["status"] == "paused" and result["selected_goal"] is None


def test_map_work_area_prefilters_both_sides_without_asserting_live_reach(pack, trial):
    slots = [[-12.77, -2.94], trial["work_xy_m"], [-12.53, -2.94]]
    trial["work_area"] = dict(profile_ref="example", hand="right", table_ref=trial["table_ref"],
        map_version=trial["map_version"], slot_xy_m=slots, error_m=.01, radius_m=.035,
        cup_height_m=.1, table_height_m=.75, usable_half_fov_rad=.5, table_range_m=[.7,.8],
        cup_range_m=[.06,.16], edge_distance_m=[.11,.12,.11], body_x_m=[.48,.9], body_y_m=[-.25,.25])
    got = select_single_cup_station(pack, trial, backoff=unchanged)
    assert got["status"] == "candidate" and got["excluded"]["work_area"] > 0, got
    assert not got["arm_reach_verified"] and got["work_profile_ref"] == "example"
    trial["work_area"]["edge_distance_m"][2] = .02
    assert select_single_cup_station(pack, trial, backoff=unchanged)["status"] == "paused"


def test_never_adjusts_or_reuses_a_missing_station(pack, trial):
    def moved(cells, origin, resolution, goal, **settings):
        return goal, .05
    assert select_single_cup_station(pack, trial, backoff=moved)["reason"] == "offline_goal_changed"
    assert select_single_cup_station(pack, trial, backoff=None)["status"] == "paused"
    assert select_single_cup_station(pack, trial, backoff=unchanged, goal_inflation_cells=True)["status"] == "paused"
    trial.update(table_id=88, table_ref="controlled-88", work_xy_m=[-17.995, -2.681])
    result = select_single_cup_station(pack, trial, backoff=unchanged)
    assert result["reason"] == "no_station_with_static_corridor"
    assert result["reachable"] is None and result["selected_goal"] is None
