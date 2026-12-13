"""Native host, controlled inputs. These tests make no field or vision claims."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
import pytest
from primitive_vla.contracts import Domain, Record, ToolError
from primitive_vla.planning import Decision

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TOOL, TableSearch, TableStation

QUERY = "帮我找一个在桌子上的碗"
POSE = {"x": 1.01, "y": 2.03, "yaw": 0.01}


def assemble(agent, *, budget=3, control=lambda _: "robot-epoch", profile="coverage/1", scene_id="graph-v1"):
    table = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
    floor = dict(table, id=5, bbox_center=[1, 2, .04], bbox_extent=[1, 1, .06])
    meta = dict(scene_id=scene_id, coordinate_frame="map", up_axis="z", unit="metre")
    graph = TableScene.from_json(json.dumps([table, floor]).encode(), b"[]", json.dumps(meta).encode(),
                                 floor_z_m=0, min_table_height_m=.3)
    station = TableStation(9, (1, 2, 0), .05, .1, "station/1", graph.digest, "grid-v1", "map", profile)
    return TableSearch(agent, graph, stations=[station], map_version="grid-v1",
                       control_session=control, max_visits=budget)


def setup_search(directory, **kwargs):
    agent = build_task_service(None, directory).agent
    search = assemble(agent, **kwargs)
    session = agent.create_session(QUERY, "g1", "fixture")
    return search, session


def visit(search, session, seq=1, *, seen=False, coverage="partial", table_id=9):
    scope = search.begin_visit(session, table_id, nav_request_id="nav", camera_session="cam")
    buf = BytesIO()
    Image.new("RGB", (32, 32), (seq * 40, 70, 30)).save(buf, format="JPEG")
    rgb = buf.getvalue()
    digest = sha256(rgb).hexdigest()
    stop_id = f"stop-{seq}"
    observe_id = f"observe-{seq}"
    exposure = dict(source_ref="clock-log", session="cam", frame_id=seq, stop_record_id=stop_id,
                    clock_id="common", stop_clock_id="common", exposure_start_ms=200, settled_by_ms=175,
                    buffer_refreshed=True, image_sha256=digest)
    nav = dict(scope=scope, source_ref="nav-log", status="arrived", final_pose=POSE)
    stop = dict(scope=scope, source_ref="stop-log", standstill=True, stop_record_id=stop_id, received_ns=1)
    capture = dict(scope=scope, source_ref="camera-log", stop_record_id=stop_id, requested_ns=2, call_id=observe_id,
                   meta=dict(session="cam", frame_id=seq, device_timestamp_ms=198, producer_age_s=.05),
                   image_sha256=digest, exposure=exposure,
                   coverage_check=dict(profile="coverage/1", source_ref="coverage-log",
                                       all_regions_clear=True, image_sha256=digest))
    judgment = dict(scope=scope, source_ref="visual-review", image_sha256=digest, observe_call_id=observe_id,
                    target_label="bowl", table_correspondence_verified=True, method="fixture", reviewer="fixture/1",
                    reviewed_at=12, coverage=coverage, recognition_reliable=True, visible_on_table=seen)
    return dict(hypothesis_id=scope["hypothesis_id"], navigation=nav, stop=stop, capture=capture,
                rgb=rgb, judgment=judgment)


@pytest.mark.parametrize(("seen", "coverage", "verdict", "hume"), [
    (True, "partial", "present", "success"), (False, "partial", "uncertain", "uncertain"),
    (False, "full", "absent", "failure"), (None, "full", "uncertain", "uncertain")])
def test_table_proposition_not_an_execution_result(tmp_path, seen, coverage, verdict, hume):
    search, session = setup_search(tmp_path)
    assert search.progress(session)["grounding"] == "needs_observation"
    with pytest.raises(ValueError):
        search.begin_visit(session, 5, nav_request_id="nav", camera_session="cam")
    args = visit(search, session, seen=seen, coverage=coverage)
    report = search.record_visit(session, **args)
    assert report["verdict"] == verdict and report["hume_status"] == hume
    assert report["proposition_only"] and not report["allows_3d_object_binding"]
    assert search.record_visit(session, **args) == report
    view = search.progress(session)
    assert view["candidates"][0]["can_review"] == (verdict == "uncertain")
    assert view["visits_remaining"] == 2
    assert view["search_status"] == {"present": "found_at_visit", "absent": "unresolved",
                                      "uncertain": "observation_required"}[verdict]
    assert not search.agent.ledgers and not search.agent.router.calls
    with pytest.raises(ToolError):
        asyncio.run(search.agent._dispatch(session, Decision("finish", {"outcome": "success", "message": "done"}), 0, 5))


@pytest.mark.parametrize("fault", ["wrong_robot", "old_map", "other_table", "missing_region", "no_stop",
    "same_source", "timed_out", "no_pose", "bad_yaw", "no_exposure", "no_image", "mismatched_image",
    "unconfirmed_view", "unreliable", "no_reviewer", "no_precheck", "occluded", "no_profile", "reconnected"])
def test_disputed_or_incomplete_confirmation_preserves_hypothesis(tmp_path, fault):
    control = ["epoch1"]
    search, session = setup_search(tmp_path, profile=None if fault == "no_profile" else "coverage/1",
                                   control=lambda _: control[0])
    args = visit(search, session, coverage="full")
    nav, stop, frame, review = (args[k] for k in ("navigation", "stop", "capture", "judgment"))
    if fault == "wrong_robot":
        stop["scope"] = dict(stop["scope"], robot_id="g2")
    elif fault == "old_map":
        nav["scope"] = dict(nav["scope"], map_version="grid-v0")
    elif fault == "other_table":
        review["scope"] = dict(review["scope"], table_id=1)
    elif fault == "missing_region":
        args["judgment"] = None
    elif fault == "no_stop":
        stop["standstill"] = False
    elif fault == "same_source":
        stop["source_ref"] = nav["source_ref"]
    elif fault == "timed_out":
        nav["status"] = "timeout"
    elif fault == "no_pose":
        nav.pop("final_pose")
    elif fault == "bad_yaw":
        nav["final_pose"] = dict(POSE, yaw=.24)
    elif fault == "no_exposure":
        frame.pop("exposure")
    elif fault == "no_image":
        args.pop("rgb")
    elif fault == "mismatched_image":
        review["image_sha256"] = "0" * 64
    elif fault == "unconfirmed_view":
        review["table_correspondence_verified"] = False
    elif fault == "unreliable":
        review["recognition_reliable"] = 1
    elif fault == "no_reviewer":
        review.pop("reviewer")
    elif fault == "no_precheck":
        frame.pop("coverage_check")
    elif fault == "occluded":
        frame["coverage_check"]["all_regions_clear"] = False
    elif fault == "reconnected":
        control[0] = "epoch2"
    report = search.record_visit(session, **args)
    assert report["verdict"] == report["hume_status"] == "uncertain"
    assert search.progress(session)["candidates"][0]["can_review"]


@pytest.mark.parametrize("seq", [1, 2])
def test_same_task_restart_one_recheck_with_new_evidence_only(tmp_path, seq):
    search, session = setup_search(tmp_path)
    first = visit(search, session)
    assert search.record_visit(session, **first)["verdict"] == "uncertain"
    agent = build_task_service(None, tmp_path).agent
    session = agent.load_session(session.id)
    search = assemble(agent)
    assert search.progress(session)["visits_remaining"] == 2
    result = search.record_visit(session, **visit(search, session, seq, seen=True))
    assert result["verdict"] == ("present" if seq == 2 else "uncertain")
    assert search.progress(session)["visits_remaining"] == 1
    with pytest.raises(ValueError, match="eligible"):
        visit(search, session, 3)


def test_pending_restart_does_not_authorize_stale_evidence_or_a_new_budget(tmp_path):
    search, session = setup_search(tmp_path, budget=1)
    first = visit(search, session, seen=True)
    assert search.progress(session)["pending"] == [first["hypothesis_id"]]
    with pytest.raises(ValueError, match="eligible"):
        visit(search, session, 2)
    for kwargs in (dict(budget=2), dict(scene_id="another", budget=1)):
        agent = build_task_service(None, tmp_path).agent
        with pytest.raises(ValueError, match="binding"):
            assemble(agent, **kwargs).progress(agent.load_session(session.id))
    agent = build_task_service(None, tmp_path).agent
    search = assemble(agent, budget=1)
    current = agent.load_session(session.id)
    assert search.record_visit(current, **first)["verdict"] == "uncertain"
    assert search.progress(current)["search_status"] == "unresolved"
    with pytest.raises(ValueError, match="conflicting"):
        search.record_visit(current, **dict(first, rgb=b"swapped"))


def test_review_evidence_cannot_be_lost_or_exchanged_between_tasks(tmp_path):
    search, session = setup_search(tmp_path)
    first = visit(search, session, seen=True)
    other = search.agent.create_session(QUERY, "g1", "fixture")
    with pytest.raises(ValueError):
        search.record_visit(other, **first)
    search.record_visit(session, **first)
    digest = sha256(first["rgb"]).hexdigest()
    (search.memory.blobs / digest).write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        search.progress(session)


def test_native_tool_only_reads_the_original_goal_and_review(tmp_path):
    search, session = setup_search(tmp_path)
    search.record_visit(session, **visit(search, session))
    entry = search.agent.registry.get(TOOL)
    assert entry.spec.domain == Domain.STATE and not entry.input_validator.is_valid({"verdict": "present"})
    call = Decision("call_tool", {"name": TOOL, "arguments": {}})
    output = asyncio.run(search.agent._dispatch(session, call, 0, 5))
    assert output["status"] == "completed"
    assert output["result"]["payload"]["latest_review"]["verdict"] == "uncertain"
    assert len(output["result"]["resource_refs"]) == 1
    session.goal = "find the bowl on the table"
    with pytest.raises(ValueError, match="goal changed"):
        search.progress(session)


def test_same_image_rewrapped_as_another_task_is_not_fresh(tmp_path):
    search, session = setup_search(tmp_path)
    assert search.record_visit(session, **visit(search, session))["verdict"] == "uncertain"
    other = search.agent.create_session(QUERY, "g1", "fixture")
    report = search.record_visit(other, **visit(search, other, seen=True))
    assert report["reason"] == "replayed observation" and report["verdict"] == "uncertain"


@pytest.mark.parametrize("field", ["scene_digest", "map_version", "coordinate_frame"])
def test_stations_cannot_follow_recycled_table_ids_across_maps(tmp_path, field):
    from dataclasses import replace
    search, _ = setup_search(tmp_path)
    changed = replace(search.stations[9], **{field: "another"})
    agent = build_task_service(None, tmp_path).agent
    with pytest.raises(ValueError, match="common frame"):
        TableSearch(agent, search.scene, max_visits=1, stations=[changed], map_version="grid-v1",
                    control_session=lambda _: "current")


def test_reopen_reports_prior_visit_without_reattaching_historical_image(tmp_path):
    search, session = setup_search(tmp_path)
    search.record_visit(session, **visit(search, session, seen=True))
    agent = build_task_service(None, tmp_path).agent
    assemble(agent)
    call = Decision("call_tool", {"name": TOOL, "arguments": {}})
    result = asyncio.run(agent._dispatch(agent.load_session(session.id), call, 0, 5))["result"]
    assert result["payload"]["search_status"] == "found_at_visit"
    assert not result["payload"]["station_still_current"] and not result["resource_refs"]


def test_intervening_motion_invalidates_the_old_view_even_in_another_task(tmp_path):
    search, session = setup_search(tmp_path)
    args = visit(search, session, seen=True)
    search.memory.write(Record("other", "moving", "park", Domain.EXECUTION, "tool_started", "running",
                               {"robot_id": "g1"}, call_id="new-call"))
    result = search.record_visit(session, **args)
    assert result["verdict"] == "uncertain" and "motion" in result["reason"]
    assert not search.progress(session)["station_still_current"]
