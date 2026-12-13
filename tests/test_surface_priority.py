"""Task boundaries for observation clues, host offers and object binding."""
from hashlib import sha256
import json

import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.open_anchors import review_anchors
from scene_memory.table_search import TableSearch, TableStation
from test_household_grounding import BOWL, ON, QUERY, TABLE, search
from test_open_search import GOAL, read


LEG = dict(TABLE, id=11, object_tag="standing table rim")
PART = dict(source=11, target=8, relation="a part of b")
PATCH = dict(TABLE, evidence=dict(complete_object=False, kind="partial_table_observation"))
FLOOR = dict(TABLE, id=5, object_tag="floor", bbox_extent=[1, 1, .05], bbox_center=[0, 0, .05])


def task(folder, *, goal=GOAL, table=PATCH, offered=(8,), priority=True, sid=None,
         restrict_open=False, blocked=False):
    nodes = [FLOOR, LEG, table, BOWL]
    meta = dict(scene_id="study", coordinate_frame="room", unit="metre", up_axis="z")
    scene = TableScene.from_json(*(json.dumps(v).encode() for v in (nodes, [PART, ON], meta)),
                                 floor_z_m=0, min_table_height_m=.3)
    agent = build_task_service(None, folder).agent
    station = TableStation(8, (1, 2, 0), .05, .17, "view-1", scene.digest, "map", scene.coordinate_frame)
    anchors = [dict(anchor_id=n["id"], label=n["object_tag"], region="R") for n in nodes
               if not (restrict_open and n["id"] == 8) and not (blocked and n["id"] == 5)]
    inventory = dict(anchors=anchors, scene_sha256=sha256(scene.nodes).hexdigest())
    tool = TableSearch(agent, scene, max_visits=3, map_version="map", stations=[station],
                       open_inventory=inventory, surface_priority=priority, tabletop_ids=offered,
                       control_session=lambda _: "control")
    session = agent.load_session(sid) if sid else agent.create_session(goal, "fixture-g1", "fixture")
    return tool, session


@pytest.mark.parametrize("flag", [dict(evidence={"complete_object": False}), dict(is_complete_object=False),
                                   dict(entity_type="object_part"), dict(experimental=True),
                                   dict(current_pose_verified=False), dict(deployable=False)])
def test_neither_partial_nor_unverified_endpoint_can_bind(flag):
    for nodes in ((dict(TABLE, **flag), BOWL), (TABLE, dict(BOWL, **flag))):
        graph = search(nodes)
        assert graph["status"] == "needs_observation" and graph["candidates"][0]["item_ids"] == []


def test_part_cannot_become_target_or_support_even_with_verified_on_edge():
    for key in (TABLE["id"], BOWL["id"]):
        report = search([TABLE, BOWL, LEG], [ON, dict(PART, source=key, target=11)])
        assert report["status"] == "needs_observation"
        assert all(c["table_id"] != key and not c["item_ids"] for c in report["candidates"])


@pytest.mark.parametrize("key", ["evidence", "top", "contradiction"])
def test_partial_patch_is_not_a_visit_even_with_a_matching_station(tmp_path, key):
    table = dict(PATCH)
    if key == "top":
        table = dict(TABLE, is_complete_object=False)
    if key == "contradiction":
        table.update(is_complete_object=True)
    tool, session = task(tmp_path, goal=QUERY, table=table)
    state = read(tool, session)
    assert state["search_scope"] == "tabletop" and state["grounding"] == "needs_observation"
    assert state["surface_plan"]["review_only_ids"] == [8]
    assert state["surface_plan"]["part_links"] == [{"parent_id": 8, "part_ids": [11]}]
    assert state["next_observation"]["action"] == "request_surface_review"
    assert state["candidates"][0]["station_configured"] and not state["candidates"][0]["can_review"]
    with pytest.raises(ValueError, match="no eligible visit"):
        tool.begin_visit(session, 8, nav_request_id="op", camera_session="view")
    assert not tool.progress(session)["pending"]


def test_nested_partial_and_part_do_not_leak_into_open_visits(tmp_path):
    tool, session = task(tmp_path)
    view = read(tool, session)
    assert view["surface_plan"]["tiers"] == dict(table=[8], other_support=[], floor=[5])
    assert view["eligible_ids"] == [5]
    assert view["parent_review_only"]["part_ids"] == [11]
    assert list(tool.open_search.proposal_inputs(session)) == [5]
    patch, = [r for r in tool.open_search.reviews() if r["anchor_id"] == 8]
    assert not patch["eligible"] and patch["observation_only"] and not patch["is_complete_object"]
    # Removing the parent from the host inventory must not promote its leg.
    other, s = task(tmp_path / "narrow", restrict_open=True)
    plan = read(other, s)["surface_plan"]
    assert not plan["part_links"] and not plan["tiers"]["table"]


def test_no_authorized_anchor_requests_review_without_observation(tmp_path):
    tool, session = task(tmp_path, blocked=True)
    state = read(tool, session)
    assert state["search_status"] == "unresolved" and state["eligible_ids"] == []
    assert state["next_observation"]["anchor_id"] == 8 and state["outcomes"] == []
    assert state["visits_remaining"] == 3 and not state["allows_motion"]


def test_legacy_flat_order_does_not_override_explicit_scene_restrictions(tmp_path):
    tool, session = task(tmp_path, priority=False, offered=None)
    rows = review_anchors(tool.scene, [dict(anchor_id=8, label="table", region="R")])
    assert rows[0]["observation_only"] and not rows[0]["eligible"]
    assert rows[0]["is_complete_object"] is False
    state = read(tool, session)
    assert "surface_plan" not in state and state["eligible_ids"] == [5]


def test_open_and_table_queries_retain_distinct_host_inventories(tmp_path):
    tool, session = task(tmp_path, table=TABLE, offered=[])
    assert read(tool, session)["eligible_ids"] == [8]
    limited = tool.agent.create_session(QUERY, "fixture-g1", "fixture")
    assert read(tool, limited)["candidates"] == []


def test_table_scope_never_widens_and_reopens_with_exact_host_list(tmp_path):
    tool, session = task(tmp_path, goal=QUERY, table=TABLE, offered=[])
    before = read(tool, session)
    assert before["surface_plan"]["tiers"] == dict(table=[], other_support=[], floor=[])
    assert before["candidates"] == [] and before["grounding"] != "bound"
    again, s = task(tmp_path, goal=QUERY, table=TABLE, sid=session.id, offered=[])
    assert read(again, s) == before
    changed, s = task(tmp_path, goal=QUERY, table=TABLE, sid=session.id, offered=[8])
    with pytest.raises(ValueError, match="binding"):
        changed.progress(s)
    enabled, s = task(tmp_path / "configured", goal=QUERY, table=TABLE, offered=[8])
    active = read(enabled, s)
    assert active["candidates"][0]["can_review"] and active["next_observation"]["table_id"] == 8
    assert active["surface_plan"]["tiers"]["floor"] == []


def test_open_policy_cannot_change_on_resume(tmp_path):
    tool, session = task(tmp_path, table=TABLE)
    before = read(tool, session)
    assert before["eligible_ids"] == [8] and before["surface_plan"]["active_tier"] == "table"
    again, s = task(tmp_path, table=TABLE, sid=session.id)
    assert read(again, s) == before
    changed, s = task(tmp_path, table=TABLE, sid=session.id, priority=False, offered=None)
    with pytest.raises(ValueError, match="binding"):
        changed.progress(s)


@pytest.mark.parametrize("params", [dict(priority=1), dict(offered=[True]), dict(offered=[999]),
                                    dict(offered=[8, 8]), dict(priority=False)])
def test_table_scope_rejects_bad_bindings(tmp_path, params):
    with pytest.raises(ValueError):
        task(tmp_path, **params)


@pytest.mark.parametrize("goal", ["不要找碗", "找地上的碗", "帮我找桌上的白碗", "find a bowl then pick it up"])
def test_priority_never_relaxes_unsupported_instructions(tmp_path, goal):
    tool, session = task(tmp_path, goal=goal)
    view = read(tool, session)
    assert view["grounding"] == "unsupported" and "surface_plan" not in view
