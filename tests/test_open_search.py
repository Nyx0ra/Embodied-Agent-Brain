"""Native offline open-search consumer and restart contracts. All receipts here are fixtures."""
import asyncio
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from primitive_vla.contracts import Domain, Record, ToolError
from primitive_vla.planning import Decision

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TOOL, TableSearch, TableStation
from test_open_arrival import arrival_fixture, bind_observation

GOAL = "帮我找一下碗"


def setup(directory, *, goal=GOAL, sid=None, budget=3, first="table", control=lambda _: "epoch-1", enabled=True):
    scope, evidence = arrival_fixture()
    nodes = [dict(id=i, object_tag=tag, bbox_center=[0, 0, z], bbox_extent=[.5, .5, .08],
                  caption="a wooden tabletop") for i, tag, z in
             [(271, first, .6), (9, "floor", .04), (8, "table leg", .5)]]
    meta = dict(scene_id="fixture", coordinate_frame=scope["coordinate_frame"], unit="metre", up_axis="z")
    graph = TableScene.from_json(json.dumps(nodes).encode(), b"[]", json.dumps(meta).encode(),
                                 floor_z_m=0, min_table_height_m=.3)
    scope.update(graph_hash=sha256(graph.nodes).hexdigest(), session_id="hume", hypothesis_id="round-01")
    evidence["observation"]["graph_hash"] = scope["graph_hash"]
    bind_observation(evidence)
    anchors = [dict(anchor_id=n["id"], label=n["object_tag"], region=scope["region"]) for n in nodes]
    inventory = dict(anchors=anchors, scene_sha256=scope["scene_sha256"]) if enabled else None
    station = TableStation(271, (1, 2, 0), .05, .17, "view-1", graph.digest,
                           scope["map_version"], graph.coordinate_frame)
    agent = build_task_service(None, directory).agent
    tool = TableSearch(agent, graph, map_version=scope["map_version"], max_visits=budget,
                       control_session=control, open_inventory=inventory, stations=[station])
    session = agent.load_session(sid) if sid else agent.create_session(goal, "fixture-g1", "fixture")
    return tool, session, scope, evidence


def read(tool, session):
    call = Decision("call_tool", {"name": TOOL, "arguments": {}})
    output = asyncio.run(tool.agent._dispatch(session, call, 0, 5))
    assert output["status"] == "completed" and not output["result"]["resource_refs"]
    return output["result"]["payload"]


def review(tool, session, scope, **fields):
    return dict(dict(scope=scope, arrival_record_id=tool.progress(session)["arrival_record_id"], reviewer="operator",
                     source_ref="review-1", reviewed_at=105., independent_of_executor=True,
                     kind="surface", observation="bowl_on_this_surface", target="bowl", this_trip_confirmed=True),
                **fields)


def clearance(tool, session, scope):
    return review(tool, session, scope, kind="close_unresolved", stop_move_confirmed=True, standstill=True,
                  balance_stand_confirmed=True, control_released=True, observation="unknown")


@pytest.mark.parametrize("goal", [GOAL, "找一个碗", "请帮我找一下碗！", "Find a bowl.", "look for the bowl"])
def test_open_native_and_no_cross_route_visit(tmp_path, goal):
    tool, session, scope, _ = setup(tmp_path, goal=goal)
    state = read(tool, session)
    assert state["search_scope"] == "open" and state["eligible_ids"] == [271, 9]
    assert state["withheld"] == {"unsupported_surface": 1} and not state["allows_motion"]
    assert state["parent_review_only"] == dict(part_ids=[8], count=1, visit_allowed=False)
    assert "a wooden tabletop" not in str(tool.open_search.proposal_inputs(session))
    assert not tool.agent.registry.get(TOOL).input_validator.is_valid({"anchor_id": 271})
    with pytest.raises(ValueError):
        tool.begin_visit(session, 271, nav_request_id="n", camera_session="c")
    with pytest.raises(ValueError):
        tool.open_search.begin_visit(session, dict(scope, anchor_id=8))
    assert tool.progress(session)["visits_remaining"] == 3


@pytest.mark.parametrize("goal", ["帮我找一下白碗", "别找碗", "找碗然后抓起来", "find a cup", "find a bowl by the sink"])
def test_modifiers_are_never_dropped(tmp_path, goal):
    tool, session, *_ = setup(tmp_path, goal=goal)
    assert read(tool, session)["grounding"] == "unsupported"


def test_tabletop_stays_separate_and_open_is_opt_in(tmp_path):
    tool, session, *_ = setup(tmp_path / "default", enabled=False)
    assert read(tool, session)["grounding"] == "unsupported"
    tool, session, *_ = setup(tmp_path / "explicit", goal="帮我找桌上的碗")
    assert [c["table_id"] for c in read(tool, session)["candidates"]] == [271]
    with pytest.raises(ValueError):
        tool.open_search.proposal_inputs(session)


def test_v5_offers_only_the_pinned_subset_and_stops_on_pending(tmp_path):
    scope, _ = arrival_fixture()
    nodes = [dict(id=i, object_tag=tag, bbox_center=[0, 0, .4], bbox_extent=[.4, .4, .1])
             for i, tag in ((271, "chair"), (5, "leg"))]
    meta = dict(scene_id="s", coordinate_frame=scope["coordinate_frame"], unit="metre", up_axis="z")
    raw = [json.dumps(x).encode() for x in (nodes, [], meta)]
    graph = TableScene.from_json(*raw, floor_z_m=0, min_table_height_m=.3)
    hashes = dict(zip(("graph_hash", "edges_hash", "metadata_hash"), (sha256(x).hexdigest() for x in raw)))
    region = scope["region"]
    index = [dict(object_id=n["id"], region_id=region, status="assigned") for n in nodes]
    source = dict(nodes=nodes, edges=[], hashes=hashes,
                  overlay=dict(scene_id="s", coordinate_frame=graph.coordinate_frame, length_unit="metre",
                               object_region_index=index))
    digest = sha256(json.dumps(source, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    anchors = [SimpleNamespace(id=n["id"], label=n["object_tag"], region=region) for n in nodes]
    config = dict(scene_sha256=digest, anchors=[dict(anchor_id=a.id, label=a.label, region=region) for a in anchors])
    agent = build_task_service(None, tmp_path).agent
    session = agent.create_session(GOAL, "fixture-g1", "fixture")
    opening = TableSearch(agent, graph, map_version=scope["map_version"], open_inventory=config,
                          max_visits=3, control_session=lambda _: "control").open_search
    route = dict(route="bowl_open", target="bowl", original_instruction=GOAL, scene_identity=hashes)
    args = dict(source=source, route=route, map_version=scope["map_version"],
                inventory=lambda *_: ({271: region, 5: region}, anchors, []))
    for change in (dict(route=dict(route, target="red bowl")), dict(map_version="foreign"),
                   dict(source=dict(source, nodes=[]))):
        with pytest.raises(ValueError):
            opening.v5_inputs(session, **dict(args, **change))
    descriptions, guard = opening.v5_inputs(session, **args)
    assert list(descriptions) == [271] and guard(source, None)[1] == (anchors[0],)
    anchors.append(anchors[0])
    with pytest.raises(ValueError, match="inventory changed"):
        guard(source, None)
    anchors.pop()
    opening.begin_visit(session, dict(scope, graph_hash=hashes["graph_hash"], scene_sha256=digest,
                                      session_id="v5", hypothesis_id="round"))
    with pytest.raises(ValueError, match="stale"):
        guard(source, None)


def test_interruption_keeps_original_visit_and_import_cannot_rebind_robot(tmp_path):
    tool, session, scope, evidence = setup(tmp_path)
    with pytest.raises(ValueError):
        tool.open_search.begin_visit(session, dict(scope, robot_id="other"))
    visit = tool.open_search.begin_visit(session, scope)
    tool, session, *_ = setup(tmp_path, sid=session.id)
    assert read(tool, session)["pending"] == [visit]
    with pytest.raises(ValueError):
        tool.open_search.begin_visit(session, dict(scope, anchor_id=9))
    tool.open_search.record_arrival(session, visit, evidence)
    state = read(tool, session)
    assert state["recovery"]["may_close_as"] == "unknown" and not state["recovery"]["retry_authorized"]
    assert state["search_status"] == "arrival_superseded"


@pytest.mark.parametrize("outcome, verdict, choices", [
    ("bowl_on_this_surface", "present", []), ("surface_complete_no_bowl", "absent", [9]),
    ("unknown", "unknown", [9]), ("surface_complete_no_white_bowl", "unknown", [9])])
def test_confirmed_arrival_requires_bound_manual_feedback(tmp_path, outcome, verdict, choices):
    tool, session, scope, evidence = setup(tmp_path)
    search = tool.open_search
    visit = search.begin_visit(session, scope)
    assert read(tool, session)["next_observation"]["action"] == "await_original_receipt"
    assert search.record_arrival(session, visit, evidence)["status"] == "confirmed"
    state = read(tool, session)
    assert state["search_status"] == "awaiting_surface" and not state["outcomes"] and not state["eligible_ids"]
    row = review(tool, session, scope, observation=outcome)
    for change in (dict(scope=dict(scope, anchor_id=9)), dict(arrival_record_id="other"), dict(reviewed_at=102),
                   dict(reviewed_at=410), dict(target="white bowl"), dict(this_trip_confirmed=False)):
        with pytest.raises(ValueError):
            search.resolve(session, visit, dict(row, **change))
    assert search.resolve(session, visit, row) == search.resolve(session, visit, row) == verdict
    current = read(tool, session)
    assert current["eligible_ids"] == choices and not current["allows_3d_object_binding"]
    assert current["outcomes"] == [dict(anchor_id=271, visit_id=visit, verdict=verdict)]
    with pytest.raises(ToolError):
        asyncio.run(tool.agent._dispatch(session, Decision("finish", {"outcome": "success", "message": "done"}), 0, 5))
    other, loaded, *_ = setup(tmp_path, sid=session.id)
    assert read(other, loaded)["eligible_ids"] == choices
    assert other.open_search.resolve(loaded, visit, row) == verdict


@pytest.mark.parametrize("change", ["reconnect", "restart", "motion"])
def test_stale_arrival_can_only_close_unknown(tmp_path, change):
    epoch = ["first"]
    tool, session, scope, evidence = setup(tmp_path, control=lambda _: epoch[0])
    visit = tool.open_search.begin_visit(session, scope)
    tool.open_search.record_arrival(session, visit, evidence)
    if change == "reconnect":
        epoch[0] = "second"
    elif change == "restart":
        tool, session, *_ = setup(tmp_path, sid=session.id)
    else:
        tool.memory.write(Record(session.id, session.task_id, "fixture", Domain.EXECUTION, "tool_started",
                                 "recorded", dict(robot_id=session.robot_id)))
    assert read(tool, session)["search_status"] == "arrival_superseded"
    with pytest.raises(ValueError):
        tool.open_search.resolve(session, visit, review(tool, session, scope))
    assert tool.open_search.resolve(session, visit, clearance(tool, session, scope)) == "unknown"
    assert read(tool, session)["eligible_ids"] == [9]


def test_unresolved_history_is_not_a_new_hypothesis_or_a_negative(tmp_path):
    tool, session, scope, evidence = setup(tmp_path, first="wooden surface fragment")
    for bad in ({}, evidence, dict(evidence, terminal={})):
        with pytest.raises(ValueError):
            tool.open_search.begin_visit(session, scope, stopped_history=bad)
    assert tool.progress(session)["visits_remaining"] == 3
    evidence["observation"]["robot_region_id"] = None
    bind_observation(evidence)
    visit = tool.open_search.begin_visit(session, scope, stopped_history=evidence)
    before = read(tool, session)
    assert not before["eligible_ids"] and before["pending"] == [visit]
    assert before["next_observation"] == dict(action="reconcile_arrival", reason="observed_region_missing")
    tool, session, *_ = setup(tmp_path, sid=session.id, first="wooden surface fragment")
    assert read(tool, session) == before
    assert tool.open_search.record_arrival(session, visit, evidence) == before["latest_arrival"]
    forged = deepcopy(evidence)
    forged["task"]["data"]["goal"]["pos_tol"] = 1.
    with pytest.raises(ValueError, match="conflicting"):
        tool.open_search.record_arrival(session, visit, forged)
    close = clearance(tool, session, scope)
    for bad in (review(tool, session, scope), dict(close, standstill=False), dict(close, control_released=False)):
        with pytest.raises(ValueError):
            tool.open_search.resolve(session, visit, bad)
    assert tool.open_search.resolve(session, visit, close) == "unknown"
    assert read(tool, session)["eligible_ids"] == [9]
    assert read(tool, session)["visits_remaining"] == 2


def test_journal_rejects_new_budget_and_broken_resource(tmp_path):
    tool, session, scope, evidence = setup(tmp_path, budget=1)
    visit = tool.open_search.begin_visit(session, scope)
    tool.open_search.record_arrival(session, visit, evidence)
    tool.open_search.resolve(session, visit, review(tool, session, scope, observation="unknown"))
    assert read(tool, session)["next_observation"]["action"] == "budget_exhausted"
    changed, loaded, *_ = setup(tmp_path, sid=session.id, budget=2)
    with pytest.raises(ValueError, match="binding changed"):
        changed.progress(loaded)
    ref = tool.memory.get_resource(tool.progress(session)["inventory_resource_id"])
    (tool.memory.blobs / ref.uri.removeprefix("blob:")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="evidence missing"):
        tool.progress(session)


@pytest.mark.parametrize("first", ["open", "table"])
def test_no_cross_route_replay(tmp_path, first):
    tool, session, scope, _ = setup(tmp_path)
    other = tool.agent.create_session("找桌上的碗", session.robot_id, "fixture")
    call = {k: scope[k] for k in ("session_id", "hypothesis_id", "v4_session", "command_id")}

    def tabletop():
        tool.begin_visit(other, 271, camera_session="cam", field_call=call, nav_request_id=scope["request_id"])

    def opened():
        tool.open_search.begin_visit(session, scope)

    one, two = (opened, tabletop) if first == "open" else (tabletop, opened)
    one()
    with pytest.raises(ValueError, match="replayed"):
        two()


def test_real_619_open_replay(tmp_path):
    from scripts.audit_619_hume_271 import PACKAGE
    root = Path(__file__).resolve().parents[1]
    checkout = os.environ.get("V5_619_CHECKOUT")
    archive = root / "artifacts/2026-12-12_619_v5/received" / (PACKAGE + ".zip")
    if not checkout or not archive.exists():
        pytest.skip("requires local archive and pinned V5 checkout")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(
        ("third_party", os.environ.get("PYTHONPATH", ""), checkout)))
    out = tmp_path / "open"
    subprocess.run([sys.executable, "-B", "-m", "scripts.replay_619_open_bowl", "--zip", archive,
                    "--checkout", checkout, "--out", out], cwd=root, env=env, timeout=60, check=True)
    report = json.loads((out / "review.json").read_bytes())
    assert len(report["inventory"]) == 93 and len(report["policy_descriptions"]) == 14
    assert "271" not in report["policy_descriptions"] and report["new_selection"] is None
    assert report["initial_context"]["parent_review_only"]["part_ids"] == [169, 170, 242, 324]
    assert "324" not in report["policy_descriptions"]
    assert report["inventory"][46]["reason"] == "incomplete_or_part"
    assert report["historical_reopen"]["next_observation"]["reason"] == "observed_region_missing"
    assert report["historical_reopen"]["visits_remaining"] == 4
