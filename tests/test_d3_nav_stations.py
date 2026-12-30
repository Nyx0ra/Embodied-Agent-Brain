"""Archived stand-point and map comparisons. No inferred robot start or handoff."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scene_memory.d3_nav_stations import BASE, _components, _exact_filter, review_offline_stations
from scene_memory.d3_nav_transform import OCTOBER, DECEMBER_08
from scripts.review_619_stations import ARCHIVE, PAIR, main, review_navigation_archive


def test_disc_connectivity_bounds_distinguish_fringe_pinch_and_wall():
    cells = np.zeros((11, 15), dtype=bool)
    cells[:, 7] = True
    core, outer = _components(cells, 1., 1.)
    assert core[4, 2] and not core[4, 1] and outer[4, 1]
    assert not outer[4, 0] and not outer[4, 6]
    assert outer[4, 3] != outer[4, 11] and core[4, 3] != core[4, 11]
    # A tight opening leaves a possible route, not a certified whole-cell path.
    cells[4:7, 7] = False
    core, outer = _components(cells, 1., 1.)
    assert outer[4, 3] == outer[4, 11] and core[4, 3] != core[4, 11]
    cells[3:8, 7] = False
    core, _ = _components(cells, 1., 1.)
    assert core[4, 3] == core[4, 11] != 0


def test_only_unchanged_stations_pass_owner_screen():
    raster = SimpleNamespace(cells=np.zeros((10, 10), bool), origin=[0, 0], res=.05)
    pose = dict(x=.25, y=.25, yaw=-1.)
    def owner(cells, origin, resolution, goal, *, radius, limit):
        assert cells is raster.cells and goal == (.25, .25, -1.)
        assert limit == 0. and radius == 5
        return goal, 0.
    assert _exact_filter(owner, raster, pose)
    assert not _exact_filter(lambda *a, **k: None, raster, pose)
    with pytest.raises(ValueError, match="offline_goal_changed"):
        _exact_filter(lambda *a, **k: ((.2, .25, -1.), 0.), raster, pose)


@pytest.mark.skipif(not (ARCHIVE.parent / PAIR).exists(), reason="optional 619 delivery")
def test_field20_endpoint_filter_alone_never_replaces_the_platform_disc():
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    from scene_memory.d3_nav_pack import load_nav_pack
    pack = load_nav_pack(ARCHIVE.parent / PAIR, ARCHIVE / "scene.zip")
    seen = set()

    def endpoint(cells, origin, resolution, goal, *, radius, limit):
        assert limit == 0.
        seen.add(radius)
        return goal, 0.

    for radius in (1, 2):
        result = review_offline_stations(pack, target_ids=[73], backoff=endpoint, goal_inflation_cells=radius)
        first = result["targets"][0]["layers"][BASE]
        assert result["goal_inflation_cells"] == radius and first["owner_filter_unchanged"] > 0
        assert not first["retained"] and not result["execution_authorized"]
    assert seen == {1, 2}
    with pytest.raises(ValueError):
        review_offline_stations(pack, target_ids=[73], backoff=endpoint, goal_inflation_cells=True)


def test_unavailable_pair_never_replaces_historical_diagnostics(tmp_path):
    out = tmp_path / "review.json"
    assert main(["paired", "--pack", str(tmp_path / "missing.zip"), "--output", str(out)]) == 2
    report = json.loads(out.read_bytes())
    assert "offline_nav_pack" in report["errors"] and report["offline"] is None
    assert "same_origin_map_or_bounded_registration" in report["missing"]
    assert report["status"] == "paused" and not report["sent"]


@pytest.mark.skipif(not (ARCHIVE.parent / PAIR).exists(), reason="optional 619 delivery")
def test_paired_619_screening_preserves_original_frame_and_both_grid_assumptions():
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    pack = ARCHIVE.parent / PAIR
    report = review_navigation_archive(nav_pack=pack, target_ids=[71, 73, 48])
    assert not report["errors"] and report["status"] == "paused"
    assert len(report["identity_diagnostic"]["boxes_outside_ids"]) == 29
    assert "same_origin_map_or_bounded_registration" not in report["missing"]
    assert "same_request_post_result_odometry" in report["missing"]
    assert not report["navigation"]["host_verified_stops"]
    paired = report["offline"]
    assert not paired["deployment_verified"] and not paired["action_frame_binding_verified"]
    assert paired["old_exports"][OCTOBER]["centres_outside"] == []
    assert paired["old_exports"][OCTOBER]["boxes_outside"] == []
    assert "boxes_outside" not in paired["old_exports"][DECEMBER_08]
    stations = paired["stations"]
    assert stations["archived"] and stations["reference_layer"] == BASE
    assert stations["selected_goal"] is stations["start_pose"] is stations["reachable"] is None
    assert stations["owner_filter_checked"] is stations["execution_authorized"] is False
    a, b, c = stations["targets"]
    assert a["centre_in_k1"] and a["layers"][BASE]["retained"] == 10
    assert a["layers"][BASE]["owner_filter_unchanged"] is None
    assert a["layers"]["occ"]["retained"] == 74
    assert sum(BASE in p["component_by_layer"] for p in a["candidates"]) == 10
    assert b["layers"][BASE]["retained"] == 0
    assert c["anchor_id"] == 88 and c["centre_keepout"] == "K5" and not c["candidates"]
    alternate = review_navigation_archive(nav_pack=pack, target_ids=[73], clearance_m=.6, compact=True)
    wider = alternate["offline"]["stations"]["targets"][0]
    assert wider["layers"][BASE]["retained"] == 11 and "candidates" not in wider
    assert set(wider["layers"][BASE]["by_outer_component"]).isdisjoint(a["layers"][BASE]["by_outer_component"])
    assert not review_navigation_archive(nav_pack=pack, target_ids=[True])["offline"]
    json.dumps(report, allow_nan=False)
