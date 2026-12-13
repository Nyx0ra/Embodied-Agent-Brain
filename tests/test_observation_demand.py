"""Projection cannot reserve a visit or certify an observation."""
import json

import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.table_search import TableSearch, TableStation
from scripts.evaluate_619_observation_utility import select, score, split_cells, summary
from test_open_search import GOAL, read
from test_table_search import QUERY, visit


def _session(folder, *, goal=QUERY, partial=False, enabled=True, priority=True, budget=3, sid=None):
    agent = build_task_service(None, folder).agent
    node = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
    if partial:
        node["evidence"] = dict(complete_object=False)
    meta = dict(scene_id="fixture", coordinate_frame="map", up_axis="z", unit="metre")
    scene = TableScene.from_json(json.dumps([node]).encode(), b"[]", json.dumps(meta).encode(),
                                 floor_z_m=0, min_table_height_m=.3)
    station = TableStation(9, (1, 2, 0), .05, .1, "station", scene.digest, "grid", "map", "coverage/1")
    inventory = dict(anchors=[dict(anchor_id=9, label="table", region="R")], scene_sha256="a"*64)
    tool = TableSearch(agent, scene, stations=[station], map_version="grid", max_visits=budget,
                       open_inventory=inventory, control_session=lambda _: "current",
                       surface_priority=priority, observation_requests=enabled)
    session = agent.load_session(sid) if sid else agent.create_session(goal, "g1", "fixture")
    return tool, session


@pytest.mark.parametrize("goal", [GOAL, QUERY])
def test_read_only_hints_do_not_create_visits_or_reset_after_restart(tmp_path, goal):
    tool, s = _session(tmp_path, goal=goal, partial=True)
    state = read(tool, s)
    req = state["observation_request"]
    assert req["review_only"] and req["gap"] == "unverified_surface"
    assert req["surface_id"] == 9 and req["visits_remaining"] == 3
    assert not req["allows_motion"] and not req["allows_3d_object_binding"]
    with pytest.raises(ValueError, match="eligible"):
        tool.begin_visit(s, 9, nav_request_id="a", camera_session="c")
    assert read(*_session(tmp_path, goal=goal, partial=True, sid=s.id)) == state
    assert read(*_session(tmp_path, goal=goal, partial=True, sid=s.id, enabled=False)) == {
        k: v for k, v in state.items() if k != "observation_request"}


def test_does_not_select_an_open_anchor_or_drop_a_modifier(tmp_path):
    assert read(*_session(tmp_path/"open", goal=GOAL))["observation_request"] is None
    assert read(*_session(tmp_path/"color", goal="找桌上的白色碗"))["observation_request"] is None
    with pytest.raises(ValueError, match="surface priority"):
        _session(tmp_path/"disabled", priority=False)


@pytest.mark.parametrize("coverage,seen,budget,expected", [
    ("partial", False, 3, "incomplete_coverage"), ("partial", False, 1, None),
    ("full", False, 3, None), ("partial", True, 3, None),
])
def test_pending_partial_and_terminal_advice(tmp_path, coverage, seen, budget, expected):
    tool, session = _session(tmp_path, budget=budget)
    initial = tool.progress(session)["observation_request"]
    assert initial["gap"] == "unseen_surface"
    evidence = visit(tool, session, coverage=coverage, seen=seen)
    assert tool.progress(session)["observation_request"] is None
    tool.record_visit(session, **evidence)
    result = tool.progress(session)["observation_request"]
    if expected is None:
        assert result is None
    else:
        assert result["gap"] == expected and result["visits_remaining"] == budget-1
        assert result["binding_record_id"] == initial["binding_record_id"]
        tool.control_session = lambda _: "changed"
        assert tool.progress(session)["observation_request"] is None


def _coverage(**changes):
    request = dict(objective="new_visible_surface", graph_sha256="a"*64, surface_id=8,
                   allows_motion=False, allows_3d_object_binding=False, binding_record_id="request")
    request.update(changes)
    return ProjectedCoverage.start(request, graph_sha256="a"*64, surface_id=8,
                                   index_id="cloud/5cm", universe=[1, 2, 3, 4])


def test_coverage_is_local_and_missing_is_not_zero():
    with pytest.raises(ValueError):
        _coverage(surface_id=9)
    with pytest.raises(ValueError):
        _coverage(graph_sha256="b"*64)
    with pytest.raises(ValueError):
        _coverage(allows_motion=True)
    p = _coverage()
    q, m = p.measure([1, 1, 2])
    assert not p.seen and m == dict(new=2, repeated=0, total=2)
    assert q.measure(None) == (q, dict(new=None, repeated=None, total=2))
    assert q.measure([])[1] == dict(new=0, repeated=0, total=2)
    for bad in ([1, True], [1, 2.0], [-1], [5]):
        with pytest.raises(ValueError):
            q.measure(bad)


def test_disjoint_scoring_does_not_choose_from_test_data():
    halves = list(split_cells([5, 7, 8, 9], [1, 2, 2, 3]))
    assert halves == [([5, 7], [8, 9], {1, 2}, {3}), ([8, 9], [5, 7], {2, 3}, {1})]
    offers = [dict(archive=(0, {1, 2}), fixed=(0, {1, 2})),
              dict(archive=(90, {1, 2}), fixed=(0, {3}))]
    choice = select(_coverage(), offers, 0, "new")
    assert choice[1]["direction"] == "fixed" and choice[1]["new"] == 1
    assert select(_coverage(), offers, 0, "count")[1]["direction"] == "archive"
    # A gain in the proxy can translate to a loss on independent cells.
    held = [dict(archive=(0, set()), fixed=(0, set())), dict(archive=(90, {4}), fixed=(0, set()))]
    assert score(_coverage(), choice, held)[-1]["total"] == 0
    assert choice[1]["direction"] == "fixed"


def test_no_expected_gain_cannot_justify_skipping_a_view():
    steps = [{"step": i} for i in (0, 1)]
    metrics = {m: [dict(new=1, total=1, repeated=0), dict(new=2, total=3, repeated=0)]
               for m in ("archive", "fixed", "count", "new")}
    route = dict(steps=steps, choices={"new": [dict(new=0), dict(new=0)]},
                 runs=[dict(height=1.3, pitch=20, metrics=metrics)])
    report = summary({9: [dict(withheld=4, routes={"local": route})]})[9]
    assert "predicted_zero" not in report["default_1"]
    assert report["default_2"]["predicted_zero"] == dict(n=1, positive=1, cells=2)


def test_switch_must_respect_actual_prior_heading():
    rows = [dict(archive=(90, {1}), fixed=(0, {1, 2})),
            dict(archive=(180, {3}), fixed=(0, {1}))]
    assert [v["direction"] for v in select(_coverage(), rows, 0, "new")] == ["fixed", "fixed"]
