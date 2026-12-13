"""Synthetic table sightings, native host/restart and separate placement outcomes."""
from dataclasses import replace
import json
import time

import pytest

from scene_memory.household_grounding import TableScene
from scene_memory.search_handoff import attach_sighting, identity_request, identity_status, record_identity, sighting_scope
from scene_memory.table_search import TableSearch, TableStation
from test_household_first_chain import run_first_chain, run_handoff_recovery
from test_shelf_placement import setup_review
from test_table_search import QUERY, visit


def table_fixture(agent, destination, chain, *, seen=True):
    table = dict(id=chain.v4_target_id, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
    meta = dict(scene_id="fixture", coordinate_frame=chain.coordinate_frame, up_axis="z", unit="metre")
    graph = TableScene.from_json(json.dumps([table]).encode(), b"[]", json.dumps(meta).encode(),
                                 floor_z_m=0, min_table_height_m=.3)
    station = TableStation(table["id"], (1, 2, 0), .05, .1, "view", graph.digest,
                           chain.scene_version, chain.coordinate_frame)
    search = TableSearch(agent, graph, stations=[station], max_visits=2, map_version=chain.scene_version,
                         control_session=lambda _: "fixture-search-control")
    origin = agent.create_session(QUERY, destination.robot_id, "fixture")
    report = search.record_visit(origin, **visit(search, origin, table_id=table["id"], seen=seen))
    assert report["verdict"] == ("present" if seen else "uncertain")
    assert not report["allows_3d_object_binding"]
    return search, origin


def linked(verdict):
    def factory(agent, destination, chain):
        search, origin = table_fixture(agent, destination, chain)
        scope = sighting_scope(search, origin, destination, chain)
        assert scope["route"] == "tabletop" and scope["image_sha256"]
        assert agent.memory.evidence(scope["review_id"]).resource_refs[1].uri == "blob:" + scope["image_sha256"]
        mapping = dict(scope=scope, station_verified=True, source_ref="fixture-station-survey")
        link = attach_sighting(search, origin, destination, chain, mapping)
        assert attach_sighting(search, origin, destination, chain, mapping).id == link.id
        assert origin.id not in agent.ledgers and not agent.ledgers[destination.id].complete()
        with pytest.raises(ValueError, match="change the sighting"):
            replace(chain, skill_version="other").bind(agent, destination, agent.scenes[destination.id])

        def review(current, session, handoff):
            assert handoff["sighting_record_id"] == link.id
            key = handoff["handoff_record_id"]
            status = identity_status(current, session, chain, key)
            assert status["allows_motion"] is False
            if verdict == "reused_search_frame":
                assert status["next_action"] == "reconcile_evidence"
                with pytest.raises(ValueError, match="reused"):
                    identity_request(current, session, chain, key)
                return
            assert status["next_action"] == "request_identity_review"
            request = identity_request(current, session, chain, key)
            assert request["visit_id"] == scope["visit_id"] and request["review_id"] == scope["review_id"]
            assert request["image_sha256"] != scope["image_sha256"]
            if verdict == "missing":
                return
            evidence = dict(scope=request, reviewed_at=time.time(), source_ref="fixture-review",
                            independent_of_executor=True, reviewer="fixture-reviewer",
                            verdict="same" if verdict == "disputed" else verdict)
            for change in (dict(item_id="other"), dict(sighting_id="other"), dict(review_id="other"),
                           dict(frame_record_id="stale"), dict(image_sha256=scope["image_sha256"])):
                with pytest.raises(ValueError):
                    record_identity(current, session, chain, key, dict(evidence, scope=dict(request, **change)))
            for change in (dict(reviewed_at=0.), dict(reviewed_at=float("inf")), dict(reviewer=""),
                           dict(independent_of_executor=False)):
                with pytest.raises(ValueError):
                    record_identity(current, session, chain, key, dict(evidence, **change))
            original = record_identity(current, session, chain, key, evidence)
            assert record_identity(current, session, chain, key, evidence).id == original.id
            with pytest.raises(ValueError, match="conflicting"):
                record_identity(current, session, chain, key, dict(evidence, reviewer="changed"))
            if verdict == "disputed":
                with pytest.raises(ValueError, match="conflicting"):
                    record_identity(current, session, chain, key, dict(evidence, verdict="different"))
            expected = {"same": "check_execution_gates", "unknown": "request_new_view",
                        "different": "clarify_target", "disputed": "reconcile_evidence"}
            assert identity_status(current, session, chain, key)["next_action"] == expected[verdict]

        return review
    return factory


@pytest.mark.parametrize("outcome,expected", [
    (None, "success"), ("wrong_level", "failure"), ("held", "failure"), ("occlusion_then_clear", "effect_unknown"),
])
def test_search_to_verified_shelf_placement(tmp_path, outcome, expected):
    run_first_chain(tmp_path, "none", expected, link_factory=linked("same"),
                    shelf_factory=lambda c, m: setup_review(c, m, outcome))


@pytest.mark.parametrize("verdict", ["missing", "unknown", "different", "disputed", "reused_search_frame"])
def test_no_operation_when_station_is_ready_but_identity_is_not(tmp_path, verdict):
    fault = verdict if verdict == "reused_search_frame" else "none"
    run_first_chain(tmp_path, fault, "uncertain", link_factory=linked(verdict))


@pytest.mark.parametrize("transition", ["restart", "device_reconnect"])
def test_resume_keeps_search_history_but_requires_new_identity_and_replays_receipt(tmp_path, transition):
    run_handoff_recovery(tmp_path, transition, link_factory=linked("same"))
