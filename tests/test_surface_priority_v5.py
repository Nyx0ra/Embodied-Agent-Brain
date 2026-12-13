"""Native open search and V5 inventory callbacks share a single synthetic task."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch
from test_open_arrival import arrival_fixture, bind_observation
from test_open_search import GOAL, read, review


def _host(tmp_path, budget=5, *, priority=True):
    scope, _ = arrival_fixture()
    region = scope["region"]
    # Interleaved host order, deliberately different from ID and priority order.
    nodes = [dict(id=i, object_tag=tag, bbox_center=[x, 0, z], bbox_extent=[.5, .5, .08])
             for x, (i, tag, z) in enumerate([(9, "floor", .04), (22, "table", .7), (18, "sofa", .4),
                                             (10, "table", .8), (2, "table leg", .3), (8, "floor", .04)])]
    meta = dict(scene_id="test", coordinate_frame=scope["coordinate_frame"], unit="metre", up_axis="z")
    raw = [json.dumps(item).encode() for item in (nodes, [], meta)]
    scene = TableScene.from_json(*raw, floor_z_m=0, min_table_height_m=.3)
    hashes = dict(zip(("graph_hash", "edges_hash", "metadata_hash"), (sha256(b).hexdigest() for b in raw)))
    index = [dict(object_id=n["id"], region_id=region, status="assigned") for n in nodes]
    overlay = dict(scene_id=scene.scene_id, coordinate_frame=scene.coordinate_frame, length_unit="metre",
                   object_region_index=index)
    source = dict(nodes=nodes, edges=[], hashes=hashes, overlay=overlay)
    digest = sha256(json.dumps(source, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    anchors = [SimpleNamespace(id=n["id"], label=n["object_tag"], region=region) for n in nodes]
    inventory = dict(scene_sha256=digest, anchors=[dict(anchor_id=a.id, label=a.label, region=region)
                                                  for a in anchors])
    agent = build_task_service(None, tmp_path).agent
    tool = TableSearch(agent, scene, map_version=scope["map_version"], open_inventory=inventory,
                       max_visits=budget, control_session=lambda _: "control", surface_priority=priority)
    route = dict(route="bowl_open", target="bowl", original_instruction=GOAL, scene_identity=hashes)
    args = dict(source=source, route=route, map_version=scope["map_version"],
                inventory=lambda *_: ({a.id: region for a in anchors}, anchors, []))
    return tool, agent.create_session(GOAL, "fixture-g1", "fixture"), args, digest


def _receipt(number, anchor, graph_hash, digest):
    scope, evidence = arrival_fixture()
    request, session = f"req-{number}", f"v4-{number}"
    command = session + ":node_001"
    scope.update(anchor_id=anchor, graph_hash=graph_hash, scene_sha256=digest, session_id="v5",
                 hypothesis_id=f"round-{number}", request_id=request, command_id=command, v4_session=session)
    evidence["task"]["request_id"] = request
    evidence["task"]["data"].update(target_element_id=anchor, source_action_id=command)
    for key in ("sent", "terminal", "observation"):
        evidence[key].update(request_id=request, command_id=command, task_id=session, scene_sha256=digest)
    terminal = evidence["terminal"]
    terminal["g1_classification"]["request_id"] = request
    terminal["transport_feedback"]["request_id"] = request
    t = 100 + 10 * number
    terminal["transport_feedback"]["data"]["result"]["final_pose"]["header"]["stamp"]["sec"] = t + 2
    evidence["dispatch"].update(command_id=command, feedback=[deepcopy(terminal)],
                                action_started_at=t, action_finished_at=t + 3)
    evidence["observation"].update(graph_hash=graph_hash, observation_id=f"obs-{number}",
                                   near_object_ids=[anchor], observed_at=t + 4)
    evidence["verdict"]["related_call_id"] = command
    evidence["verdict"]["evidence"][0]["metadata"]["command_id"] = command
    bind_observation(evidence)
    return scope, evidence


def test_agent_and_v5_issue_only_the_current_tier_and_retire_each_guard(tmp_path):
    tool, session, args, digest = _host(tmp_path)
    source, search = args["source"], tool.open_search
    rounds = [
        ([22, 10], "surface_complete_no_bowl", "absent"),
        ([10], "unknown", "unknown"),
        ([18], "surface_complete_no_bowl", "absent"),
        ([9, 8], "bowl_on_this_surface", "present"),
    ]
    for number, (expected, answer, verdict) in enumerate(rounds, 1):
        state = read(tool, session)
        assert state["eligible_ids"] == expected
        descriptions, guard = search.v5_inputs(session, **args)
        assert descriptions == search.proposal_inputs(session) and list(descriptions) == expected
        assert [a.id for a in guard(source, None)[1]] == expected
        scope, evidence = _receipt(number, expected[0], source["hashes"]["graph_hash"], digest)
        if 9 not in expected:
            with pytest.raises(ValueError, match="no eligible open visit"):
                search.begin_visit(session, dict(scope, anchor_id=9))
        visit = search.begin_visit(session, scope)
        with pytest.raises(ValueError, match="stale"):
            guard(source, None)
        assert search.record_arrival(session, visit, evidence)["status"] == "confirmed"
        assert not search.proposal_inputs(session)
        feedback = review(tool, session, scope, observation=answer,
                          reviewed_at=evidence["observation"]["observed_at"] + 1)
        assert search.resolve(session, visit, feedback) == verdict
        with pytest.raises(ValueError, match="stale"):
            guard(source, None)
        # Copying the next round's descriptions cannot revive a retired callback.
        descriptions.clear()
        descriptions.update(search.proposal_inputs(session))
        with pytest.raises(ValueError, match="stale"):
            guard(source, None)
    final = read(tool, session)
    assert [r["verdict"] for r in final["outcomes"]] == [r[2] for r in rounds]
    assert final["search_status"] == "found_at_visit" and final["visits_remaining"] == 1
    assert not final["eligible_ids"] and not search.proposal_inputs(session)
    with pytest.raises(ValueError, match="blocked"):
        search.v5_inputs(session, **args)


def test_deferred_anchor_remains_bound_to_original_v5_inventory(tmp_path):
    tool, session, args, _ = _host(tmp_path)
    _, guard = tool.open_search.v5_inputs(session, **args)
    _, anchors, _ = args["inventory"]()
    # The host can enumerate its restricted candidates in a different order.
    anchors.reverse()
    assert [a.id for a in guard(args["source"], None)[1]] == [22, 10]
    assert anchors[-1].label == "floor"
    anchors[-1].label = "table"
    with pytest.raises(ValueError, match="inventory changed"):
        guard(args["source"], None)


def test_budget_exhaustion_keeps_deferred_surfaces_unchecked(tmp_path):
    tool, session, args, digest = _host(tmp_path, budget=1)
    opening = tool.open_search
    scope, evidence = _receipt(1, 22, args["source"]["hashes"]["graph_hash"], digest)
    visit = opening.begin_visit(session, scope)
    opening.record_arrival(session, visit, evidence)
    result = review(tool, session, scope, observation="unknown", reviewed_at=115.)
    assert opening.resolve(session, visit, result) == "unknown"
    view = read(tool, session)
    assert view["surface_plan"]["tiers"]["floor"] == [9, 8]
    assert view["surface_plan"]["active_tier"] is None and not view["eligible_ids"]
    assert view["next_observation"]["action"] == "budget_exhausted"
    assert [r["anchor_id"] for r in view["outcomes"]] == [22]
    with pytest.raises(ValueError, match="blocked"):
        opening.v5_inputs(session, **args)


@pytest.mark.parametrize("mutation", ["text", "order"])
def test_caller_cannot_rewrite_or_reorder_the_guard_snapshot(tmp_path, mutation):
    tool, session, args, _ = _host(tmp_path)
    descriptions, guard = tool.open_search.v5_inputs(session, **args)
    assert list(descriptions) == [22, 10]
    if mutation == "order":
        descriptions[22] = descriptions.pop(22)
        assert list(descriptions) == [10, 22]
    else:
        descriptions[22] = "changed by caller"
    with pytest.raises(ValueError, match="stale"):
        guard(args["source"], None)
