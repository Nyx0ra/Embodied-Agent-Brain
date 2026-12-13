"""Offline adapter contracts. No external FieldSearch, navigation or vision imports."""
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch, TableStation
from scene_memory.v5_table_search import replay_table_search
from scripts.v5_table_fixtures import observation
from test_household_grounding import BOWL, ON, QUERY, TABLE


def callbacks(out, data, start, basis, policy, describe, v5, navigate, *, inspection, inventory, **options):
    """Expose the callbacks for one controlled round, without implementing a search loop."""
    inspection.target = "bowl"
    _, anchors, _ = inventory(data, v5["search"])
    return SimpleNamespace(run=lambda: SimpleNamespace(navigate=navigate, inspect=inspection.attempt,
                                                       anchors=anchors, **options))


def case(tmp_path, *, reopen=None, ambiguous=False, budget=3):
    # Table 8 is locally eligible but omitted by the field inventory. 5 is too low.
    nodes = [dict(TABLE), dict(TABLE, id=9), dict(TABLE, id=5, bbox_center=[0, 0, -.3])]
    edges = []
    if ambiguous:
        nodes.extend([BOWL, dict(BOWL, id=1, bbox_center=[.2, 0, .85])])
        edges = [ON, dict(ON, source=1)]
    meta = dict(scene_id="test", coordinate_frame="map", unit="metre", up_axis="z")
    raw = [json.dumps(v).encode() for v in (nodes, edges, meta)]
    scene = TableScene.from_json(*raw, floor_z_m=0, min_table_height_m=.3)
    agent = build_task_service(None, tmp_path / "host").agent
    session = agent.load_session(reopen) if reopen else agent.create_session(QUERY, "g1", "fixture")
    stations = [TableStation(i, (1, 2, 0), .05, .1, f"site/{i}", scene.digest, "v1", "map", "full")
                for i in (8, 9)]
    search = TableSearch(agent, scene, stations=stations, map_version="v1", control_session=lambda _: "c",
                         max_visits=budget)
    hashes = dict(zip(("graph_hash", "edges_hash", "metadata_hash"), (sha256(b).hexdigest() for b in raw)))
    index = [dict(object_id=i, region_id="room", status="assigned") for i in (5, 8, 9)]
    overlay = dict(scene_id="test", coordinate_frame="map", length_unit="metre", object_region_index=index)
    data = dict(hashes=hashes, nodes=nodes, edges=edges, overlay=overlay)
    route = dict(route="bowl_tabletop", target="bowl", original_instruction=QUERY, scene_identity=hashes.copy())
    anchors = [SimpleNamespace(id=i, label="table", region="room") for i in (5, 9)]
    return dict(search=search, session=session, field_search=callbacks, out=tmp_path / "field", data=data,
                start="room", basis=None, policy=None, describe={}, route=route, v5={"search": None},
                camera_session="camera", inventory=lambda *_: ({i: "room" for i in (5, 8, 9)}, anchors, []),
                read_navigation=Mock(), read_observation=Mock())


def arrival(args, *, status="completed", **overrides):
    keys = dict(session_id="field", hypothesis_id="hypothesis-01", anchor_id=9, command_id="cmd",
                request_id="req", robot_id="g1", map_version="v1", viewpoint_id="site/9")
    receipt = dict(keys, expected_pose_xy_yaw=[1, 2, 0], final_pose_xy_yaw=[1, 2, 0],
                   pose_tolerance_xy_yaw=[.05, .05, .1], received_settled_mono_s=1.,
                   scene_sha256=args["data"]["hashes"]["graph_hash"])
    receipt.update(overrides)
    nav = dict(status=status, v4_task_status="completed", v4_session="v4", v4_conclusion="success",
               capture_trigger="settled", arrival_basis="site_settled_pose", command_id="cmd", request_id="req",
               current_room="room", inspection_context=receipt, settled_evidence=receipt.copy())
    args["read_navigation"].return_value = nav
    return args["out"] / "hypothesis-01", dict(keys, v4_session="v4"), receipt


@pytest.mark.parametrize("fault", [
    lambda a: a["data"]["hashes"].update(metadata_hash="other"),
    lambda a: a["data"]["nodes"][0].update(active=False),
    lambda a: a["data"]["edges"].append(ON),
    lambda a: a["data"]["overlay"].update(coordinate_frame="another"),
    lambda a: a["route"].update(route="bowl_open"),
    lambda a: a["route"].update(target="white bowl"),
    lambda a: a["route"].update(max_rounds=True),
    lambda a: a["route"].update(max_rounds=6),
    lambda a: a["route"].update(original_instruction="find another bowl"),
    lambda a: a["route"]["scene_identity"].update(edges_hash="other"),
    lambda a: a["data"]["overlay"]["object_region_index"][-1].update(region_id="elsewhere"),
    lambda a: a["data"]["overlay"]["object_region_index"].insert(
        0, dict(object_id=9, region_id="other", status="assigned")),
    lambda a: a["inventory"]()[1].clear(),
    lambda a: a["inventory"]()[1].append(a["inventory"]()[1][-1]),
    None,  # Multiple verified pairs already require clarification.
])
def test_reject_before_field_loop(tmp_path, fault):
    args = case(tmp_path, ambiguous=fault is None)
    args["field_search"] = Mock(side_effect=AssertionError("unexpected field loop"))
    if fault:
        fault(args)
    with pytest.raises(ValueError):
        replay_table_search(**args)
    args["read_navigation"].assert_not_called()


def test_intersection_cannot_offer_or_navigate_an_omitted_station(tmp_path):
    args = case(tmp_path, budget=8)
    host = replay_table_search(**args)
    assert [a.id for a in host.anchors] == [9] and host.limit == 5
    assert host.task_instruction == QUERY and host.scope == "tabletop"
    args["route"]["max_rounds"] = 2
    assert replay_table_search(**args).limit == 2
    directory, _, _ = arrival(args)
    for region in ("room", None):
        with pytest.raises(ValueError):
            host.navigate(directory, SimpleNamespace(id=8, region=region, label="table"), "room")
    args["read_navigation"].assert_not_called()


@pytest.mark.parametrize("changes", [
    dict(hypothesis_id="hypothesis-02"), dict(anchor_id=8), dict(viewpoint_id="other"),
    dict(scene_sha256="foreign"), dict(command_id="other"), dict(request_id="other"),
    dict(final_pose_xy_yaw=[1.1, 2, 0]), dict(pose_tolerance_xy_yaw=[1, 1, 1]),
])
def test_foreign_settle_never_consumes_a_visit(tmp_path, changes):
    args = case(tmp_path)
    host = replay_table_search(**args)
    directory, _, _ = arrival(args, **changes)
    with pytest.raises(ValueError):
        host.navigate(directory, host.anchors[0], "room")
    assert args["search"].progress(args["session"])["visits_remaining"] == 3
    args["read_observation"].assert_not_called()


@pytest.mark.parametrize("status", ["completed", "stopped"])
def test_no_prejudged_arrival_even_if_navigation_stopped(tmp_path, status):
    args = case(tmp_path)
    host = replay_table_search(**args)
    directory, _, _ = arrival(args, status=status)
    args["read_navigation"].return_value.update(arrived_capture={"verdict": "present"})
    with pytest.raises(ValueError, match="prejudged"):
        host.navigate(directory, host.anchors[0], "room")
    assert not args["search"].progress(args["session"])["pending"]


@pytest.mark.parametrize("conflict", [dict(v4_conclusion="failure"), dict(v4_stop="interrupted"), None])
def test_outer_completion_cannot_override_conflicting_v4_receipt(tmp_path, conflict):
    args = case(tmp_path)
    host = replay_table_search(**args)
    directory, _, _ = arrival(args)
    if conflict is None:
        del args["read_navigation"].return_value["v4_conclusion"]
    else:
        args["read_navigation"].return_value.update(conflict)
    with pytest.raises(ValueError):
        host.navigate(directory, host.anchors[0], "room")
    assert args["search"].progress(args["session"])["visits_remaining"] == 3


def test_pending_reopen_and_exactly_one_verdict(tmp_path):
    args = case(tmp_path)
    search, session = args["search"], args["session"]
    host = replay_table_search(**args)
    root, pending, receipt = arrival(args)
    host.navigate(root, host.anchors[0], "room")
    directory = root / "inspection-01"
    directory.mkdir(parents=True)
    with pytest.raises(ValueError):
        host.inspect(directory, dict(pending, v4_session="wrong"), receipt)
    with pytest.raises(ValueError):
        host.inspect(directory, pending, dict(receipt, final_pose_xy_yaw=[1, 2, .01]))
    args["read_observation"].assert_not_called()
    resumed = case(tmp_path, reopen=session.id)
    with pytest.raises(ValueError, match="awaiting_evidence"):
        replay_table_search(**resumed)
    resumed["read_navigation"].assert_not_called()
    args["read_observation"].side_effect = lambda scope, station: observation(scope, station, seen=False)
    result = host.inspect(directory, pending, receipt)
    assert result["verdict"] == result["hume_status"] == "uncertain"
    assert result["observation_id"] != result["hypothesis_id"] == "hypothesis-01"
    assert json.loads((directory / "verdict.json").read_bytes()) == result
    with pytest.raises(ValueError):
        host.inspect(directory, pending, receipt)
    args["read_observation"].assert_called_once()
    assert search.progress(session)["visits_remaining"] == 2
    assert replay_table_search(**resumed).limit == 2


def test_stop_during_review_does_not_publish_a_positive(tmp_path):
    args = case(tmp_path)
    host = replay_table_search(**args)
    root, pending, receipt = arrival(args)
    host.navigate(root, host.anchors[0], "room")
    directory = root / "inspection-01"
    directory.mkdir(parents=True)

    def stopped(scope, station):
        (args["out"] / "hume_stop.json").write_text("{}", encoding="utf-8")
        return observation(scope, station, seen=True)

    args["read_observation"].side_effect = stopped
    with pytest.raises(ValueError, match="stopped"):
        host.inspect(directory, pending, receipt)
    assert not (directory / "verdict.json").exists()
    progress = args["search"].progress(args["session"])
    assert progress["pending"] and progress["latest_review"] is None


@pytest.mark.parametrize("source", ["navigation", "stop", "capture", "judgment"])
def test_foreign_receipt_cannot_confirm_or_exclude(tmp_path, source):
    args = case(tmp_path)
    search, session = args["search"], args["session"]
    call = dict(session_id="field", hypothesis_id="round", command_id="cmd", v4_session="v4")
    scope = search.begin_visit(session, 9, nav_request_id="req", camera_session="cam", field_call=call)
    evidence = observation(scope, search.stations[9], seen=False, coverage="full")
    evidence[source]["command_id"] = "foreign"
    result = search.record_visit(session, scope["hypothesis_id"], **evidence)
    assert result["verdict"] == "uncertain"
    assert search.record_visit(session, scope["hypothesis_id"], **evidence) == result
    assert search.progress(session)["visits_remaining"] == 2


def test_field_call_and_request_cannot_be_reused_across_tasks(tmp_path):
    args = case(tmp_path)
    search, session = args["search"], args["session"]
    call = dict(session_id="field", hypothesis_id="round", command_id="cmd", v4_session="v4")
    scope = search.begin_visit(session, 9, nav_request_id="req", camera_session="cam", field_call=call)
    other = search.agent.create_session(QUERY, session.robot_id, "fixture")
    fresh = dict(call, session_id="new", v4_session="new")
    for request, binding in [("req", fresh), ("new", dict(call, session_id="new")),
                             ("new", dict(call, v4_session="new")), ("new", dict(call, command_id=""))]:
        with pytest.raises(ValueError):
            search.begin_visit(other, 9, nav_request_id=request, camera_session="cam", field_call=binding)
    assert search.progress(other)["visits_remaining"] == 3
    assert search.progress(session)["pending"] == [scope["hypothesis_id"]]
    legacy = search.begin_visit(other, 9, nav_request_id="new", camera_session="cam")
    assert "field_call" not in legacy


@pytest.mark.parametrize("approval, foreign_call, expected", [
    (False, False, "uncertain"), (True, True, "uncertain"), (True, False, "absent")])
def test_exclusion_requires_both_station_approval_and_this_capture(tmp_path, approval, foreign_call, expected):
    args = case(tmp_path)
    host = replay_table_search(**args)
    root, pending, receipt = arrival(args, full_coverage_preverified=approval)
    host.navigate(root, host.anchors[0], "room")
    directory = root / "inspection-01"
    directory.mkdir(parents=True)

    def packet(scope, station):
        evidence = observation(scope, station, seen=False, coverage="full")
        if foreign_call:
            evidence["capture"]["coverage_check"]["observe_call_id"] = "different"
        return evidence

    args["read_observation"].side_effect = packet
    result = host.inspect(directory, pending, receipt)
    assert result["verdict"] == expected
    assert args["search"].progress(args["session"])["latest_review"]["verdict"] == expected
