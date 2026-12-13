"""Synthetic open search receipts. A reported sighting does not authorize a placement."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from scene_memory import SceneMemory
from scene_memory.household_first_chain import HouseholdChain
from scene_memory.search_handoff import attach_sighting, sighting_scope
from test_open_search import review
from test_surface_priority_v5 import _host, _receipt


def _setup(path, *, anchor=22, observation="bowl_on_this_surface", priority=True):
    search, origin, args, digest = _host(path, priority=priority)
    call, reply = _receipt(1, anchor, args["source"]["hashes"]["graph_hash"], digest)
    opened = search.open_search
    visit = opened.begin_visit(origin, call)
    if observation != "pending_arrival":
        assert opened.record_arrival(origin, visit, reply)["status"] == "confirmed"
        if observation != "pending_review":
            opened.resolve(origin, visit, review(search, origin, call, observation=observation, reviewed_at=115.))
    destination = search.agent.create_session("把找到的碗放到第二层", origin.robot_id, "fixture")
    chain = HouseholdChain("station", "bowl", "shelf", args["map_version"], call["coordinate_frame"],
                           (1., 2., 0.), .05, .17, (.55, .75), "fixture-skill", digest, anchor)
    return search, origin, destination, chain


def _bind(agent, destination, chain):
    objects = [SimpleNamespace(object_id=k, label=label, bbox_center=(i, 0., .5),
                               bbox_extent=(.2, .2, .1), evidence_refs=("fixture:" + k,))
               for i, (k, label) in enumerate(((chain.table_id, "table"), (chain.item_id, "bowl"),
                                               (chain.zone_id, "shelf")))]
    snapshot = SimpleNamespace(schema_version="fixture", observation_id="fixture-observation",
                               map_version=chain.scene_version, coordinate_frame=chain.coordinate_frame,
                               source_kind="fixture", length_unit="m", identity_scope="fixture", objects=objects)
    chain.register(agent.registry, agent.memory, navigation=object(), standstill=object(), camera=object(),
                   whole_body=object(), effect=object(), control_session=lambda _: "control")
    scene = SceneMemory(snapshot, (), ())
    chain.bind(agent, destination, scene)
    return scene


def test_table_sighting_is_linked_to_the_original_resolution_and_new_operation_only(tmp_path):
    search, origin, destination, chain = _setup(tmp_path)
    view = search.progress(origin)
    assert view["search_status"] == "found_at_visit" and not view["allows_3d_object_binding"]
    scope = sighting_scope(search, origin, destination, chain)
    assert scope["location_id"] == 22 and scope["visit_id"] == view["outcomes"][-1]["visit_id"]
    assert scope["route"] == "open" and scope["image_sha256"] is None
    record = search.memory.evidence(scope["review_id"])
    assert record.event_type == "open_resolution" and record.payload["verdict"] == "present"
    assert record.payload["visit_id"] == scope["visit_id"]
    assert set(scope["evidence"]) == {view["binding_record_id"], scope["visit_id"],
                                      view["arrival_record_id"], scope["review_id"]}
    mapping = dict(scope=scope, source_ref="trusted-map", station_verified=True)
    with pytest.raises(ValueError):
        attach_sighting(search, origin, destination, chain, mapping)
    _bind(search.agent, destination, chain)
    for invalid in (dict(mapping, station_verified=False), dict(mapping, source_ref=""),
                    dict(mapping, scope=dict(scope, review_id=view["arrival_record_id"])),
                    dict(mapping, scope=dict(scope, location_id=10))):
        with pytest.raises(ValueError):
            attach_sighting(search, origin, destination, chain, invalid)
    link = attach_sighting(search, origin, destination, chain, mapping)
    assert (link.session_id, link.task_id) == (destination.id, destination.task_id)
    assert attach_sighting(search, origin, destination, chain, mapping).id == link.id
    with pytest.raises(ValueError):
        attach_sighting(search, origin, destination, chain, dict(mapping, source_ref="changed"))
    assert search.progress(origin) == view
    assert not search.agent.ledgers[destination.id].complete()


@pytest.mark.parametrize("observation", ["pending_arrival", "pending_review", "unknown", "surface_complete_no_bowl"])
def test_pending_unknown_or_negative_report_cannot_start_placement(tmp_path, observation):
    setup = _setup(tmp_path, observation=observation)
    with pytest.raises(ValueError):
        sighting_scope(*setup)


@pytest.mark.parametrize("anchor", [9, 18])
def test_open_sighting_off_the_table_stays_valid_for_search_only(tmp_path, anchor):
    search, origin, destination, chain = _setup(tmp_path, anchor=anchor, priority=False)
    assert search.progress(origin)["search_status"] == "found_at_visit"
    with pytest.raises(ValueError):
        sighting_scope(search, origin, destination, chain)


@pytest.mark.parametrize("change", [dict(v4_target_id=10), dict(v4_scene_sha256="e" * 64),
                                     dict(scene_version="other-map"), dict(coordinate_frame="other-frame")])
def test_same_named_table_cannot_bridge_another_location_or_scene(tmp_path, change):
    search, origin, destination, chain = _setup(tmp_path)
    with pytest.raises(ValueError):
        sighting_scope(search, origin, destination, replace(chain, **change))


def test_open_report_does_not_supply_operation_intent_or_transfer_to_another_robot(tmp_path):
    search, origin, destination, chain = _setup(tmp_path)
    other = search.agent.create_session(destination.goal, "other-g1", "fixture")
    duplicate = search.agent.create_session(origin.goal, origin.robot_id, "fixture")
    for invalid in (origin, other, duplicate):
        with pytest.raises(ValueError):
            sighting_scope(search, origin, invalid, chain)


def test_second_operation_task_cannot_claim_the_same_open_visit(tmp_path):
    search, origin, destination, chain = _setup(tmp_path)
    scene = _bind(search.agent, destination, chain)
    other = search.agent.create_session(destination.goal, origin.robot_id, "fixture")
    chain.bind(search.agent, other, scene)
    scope = sighting_scope(search, origin, destination, chain)
    mapping = dict(scope=scope, source_ref="trusted-map", station_verified=True)
    attach_sighting(search, origin, destination, chain, mapping)
    fresh = sighting_scope(search, origin, other, chain)
    assert fresh["visit_id"] == scope["visit_id"] and fresh["task_id"] != scope["task_id"]
    with pytest.raises(ValueError, match="already claimed"):
        attach_sighting(search, origin, other, chain, dict(mapping, scope=fresh))
