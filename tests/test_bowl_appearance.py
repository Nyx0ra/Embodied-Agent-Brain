"""Fixed-colour prop, graph and host tests. No live device or model inference."""
import asyncio
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest
from primitive_vla.contracts import Domain, Record
from primitive_vla.planning import Decision

from scene_memory.bowl_appearance import BowlAppearance, projected_match
from scene_memory.brain_skills import SELECT_IMAGES_TOOL, register_brain_skills
from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TOOL, TableSearch, TableStation
from test_table_search import QUERY, visit


def picture(centers=(80,), *, flat=False, shade=0, color=(204, 136, 166), texture=False):
    yy, xx = np.indices((180, 240))
    pixels = np.full((180, 240, 3), 55, dtype=np.uint8)
    if texture:
        pixels[:] = np.random.default_rng(19).integers(35, 165, (180, 240, 1), dtype=np.uint8)
    for x in centers:
        mask = ((xx - x) / 31) ** 2 + ((yy - 85) / 24) ** 2 <= 1
        pixels[mask] = np.array(color) + (0 if flat else (yy[mask, None] - 85)) + shade
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=97)
    return buf.getvalue()


def exemplar():
    return BowlAppearance.from_reference(picture(flat=True), (70, 75, 90, 95))


def test_reference_patch_and_images_are_bound_to_the_original():
    model = exemplar()
    result = model(picture())
    assert result["status"] == "unique" and result["image_sha256"] == sha256(picture()).hexdigest()
    assert result["profile_id"] == model.profile_id and result["scope"] == "appearance_only"
    assert model(picture(shade=-20))["status"] == "unique"
    assert model(picture(flat=True))["status"] == "poor_quality"
    assert model(picture(centers=()))["status"] == "not_detected"
    assert model(picture(color=(100, 180, 180)))["status"] == "not_detected"
    assert model(picture(centers=(65, 180)))["status"] == "ambiguous"
    assert model(picture(centers=(4,)))["status"] != "unique"
    assert model(picture(centers=(130,), flat=True))["status"] != "unique"
    with pytest.raises(ValueError):
        model(b"not_an_image")


@pytest.mark.parametrize("patch", [[1, 1, 20, 20], [70, 75, 500, 90], [73, 74, 75, 76], [True, 45, 65, 89]])
def test_bad_reference_cannot_establish_appearance(patch):
    with pytest.raises(ValueError):
        BowlAppearance.from_reference(picture(), patch)


def test_projection_requires_a_unique_overlap_and_no_missing_competitors():
    result = exemplar()(picture())
    item = dict(item_id=1, bbox_xyxy=[49, 61, 112, 110])
    other = dict(item_id=2, bbox_xyxy=[143, 65, 190, 109])
    assert projected_match(result, [item, other], [1, 2])["item_id"] == 1
    for rows in ([item], [other], [other, dict(item, item_id=True)], [item, item, other],
                 [item, dict(item, item_id=2)], [other, dict(item, bbox_xyxy=[-1, 0, 1, 1])]):
        assert projected_match(result, rows, [1, 2]) is None


def setup(agent, appearance, with_edge=True, **options):
    table = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
    bowl = dict(id=11, object_tag="bowl", bbox_center=[1, 2, .85], bbox_extent=[.1, .1, .1])
    meta = dict(scene_id="house", coordinate_frame="map", up_axis="z", unit="metre")
    edges = [dict(source=11, target=9, relation="on", verified=True)] if with_edge else []
    graph = TableScene.from_json(*(json.dumps(x).encode() for x in ([table, bowl], edges, meta)),
                                 floor_z_m=0, min_table_height_m=.3)
    station = TableStation(9, (1, 2, 0), .05, .1, "station/1", graph.digest, "grid-v1", "map", "coverage/1")
    return TableSearch(agent, graph, max_visits=3, stations=[station], map_version="grid-v1",
                       control_session=lambda _: "device", appearance=appearance, **options)


def visual_visit(search, session, seq=1, centers=(80,)):
    args = visit(search, session, seq=seq, coverage="full")
    frame = args["capture"]
    args["rgb"] = picture(centers)
    digest = sha256(args["rgb"]).hexdigest()
    for packet in (frame, frame["exposure"], frame["coverage_check"], args["judgment"]):
        packet["image_sha256"] = digest
    args["judgment"] = None
    frame["table_projection"] = dict(scope=frame["scope"], source_ref="projected-objects", calibration_ref="K/1",
        image_sha256=digest, observe_call_id=frame["call_id"], table_correspondence_verified=True,
        items=[dict(item_id=11, bbox_xyxy=[49, 61, 112, 110], supported_on_table=True, support_source_ref="depth/1")])
    return args


@pytest.mark.parametrize(("fault", "action"), [
    ("ok", "report_sighting"), ("no_edge", "request_review"), ("wrong_id", "request_review"),
    ("no_contact", "request_review"), ("bad_scope", "verify_table"), ("wrong_image", "verify_table"),
    ("no_projection", "verify_table"), ("ambiguous", "clarify_target"), ("missing", "request_full_coverage"),
    ("old_frame", "request_fresh_frame"), ("off_target", "request_review"), ("conflict", "request_review")])
def test_appearance_corroboration_and_observation_request(tmp_path, fault, action):
    agent = build_task_service(None, tmp_path).agent
    search = setup(agent, exemplar(), with_edge=fault != "no_edge")
    session = agent.create_session(QUERY, "g1", "fixture")
    centers = {"ambiguous": (70, 180), "missing": (), "off_target": (170,)}.get(fault, (80,))
    args = visual_visit(search, session, centers=centers)
    capture = args["capture"]
    view = capture["table_projection"]
    if fault == "wrong_id":
        view["items"][0]["item_id"] = 12
    if fault == "no_contact":
        view["items"][0].pop("support_source_ref")
    if fault == "bad_scope":
        view["scope"] = dict(capture["scope"], map_version="wrong")
    if fault == "wrong_image":
        view["image_sha256"] = "a" * 64
    if fault == "no_projection":
        capture.pop("table_projection")
    if fault == "old_frame":
        capture.pop("exposure")
    if fault == "conflict":
        args["judgment"] = dict(scope=capture["scope"], source_ref="human", method="manual", reviewer="reader",
            reviewed_at=15, target_label="bowl", image_sha256=capture["image_sha256"], table_correspondence_verified=True,
            observe_call_id=capture["call_id"], recognition_reliable=True, coverage="full", visible_on_table=False)
    result = search.record_visit(session, **args)
    assert result["verdict"] == ("present" if fault == "ok" else "uncertain")
    assert result["allows_3d_object_binding"] is False and result["proposition_only"]
    if fault == "old_frame":
        assert "visual" not in result
    if fault == "ok":
        assert result["visual"]["association"]["item_id"] == 11 and result["review_method"] == "automatic"
    progress = search.progress(session)
    assert progress["next_observation"]["action"] == action
    assert progress["visits_remaining"] == 2 and not agent.ledgers
    step = Decision("call_tool", {"name": TOOL, "arguments": {}})
    feedback = asyncio.run(agent._dispatch(session, step, 0, 5))
    assert feedback["result"]["payload"] == progress


def test_restart_pins_profile_and_keeps_evidence_without_reusing_authority(tmp_path):
    agent = build_task_service(None, tmp_path).agent
    search = setup(agent, exemplar())
    session = agent.create_session(QUERY, "g1", "fixture")
    args = visual_visit(search, session)
    args["capture"].pop("table_projection")
    search.record_visit(session, **args)
    newer = build_task_service(None, tmp_path).agent
    restored = setup(newer, exemplar())
    view = restored.progress(newer.load_session(session.id))
    assert view["next_observation"]["action"] == "verify_arrival"
    assert view["latest_review"]["visual"]["status"] == "unique" and not view["station_still_current"]
    assert view["visits_remaining"] == 2
    assert view["candidates"][0]["last_appearance"]["scope"] == "history_only"
    wrong = build_task_service(None, tmp_path).agent
    changed = BowlAppearance.from_reference(picture(shade=3), (70, 75, 90, 95))
    with pytest.raises(ValueError, match="binding"):
        setup(wrong, changed).progress(wrong.load_session(session.id))


def test_inconclusive_new_frame_leaves_the_old_candidate_historical(tmp_path):
    agent = build_task_service(None, tmp_path).agent
    search = setup(agent, exemplar())
    session = agent.create_session(QUERY, "g1", "fixture")
    original = visual_visit(search, session)
    original["capture"].pop("table_projection")
    search.record_visit(session, **original)
    hint = search.progress(session)["candidates"][0]["last_appearance"]
    assert hint["scope"] == "latest_frame"
    search.record_visit(session, **visual_visit(search, session, seq=2, centers=()))
    progress = search.progress(session)
    assert progress["candidates"][0]["last_appearance"] == dict(hint, scope="history_only")
    assert progress["latest_review"]["verdict"] == "uncertain"
    assert progress["latest_review"]["evidence_refs"]["resource_id"] != hint["resource_id"]
    assert progress["next_observation"]["reason"] == "rechecks_exhausted"


def test_host_only_adds_position_review_to_bound_image_tool(tmp_path):
    agent = build_task_service(None, tmp_path).agent
    aliases = {}
    skill = "execution.unitree.pick_bowl"
    register_brain_skills(agent, image_references_provider=lambda _: aliases, appearance_by_tool={skill: exemplar()})
    session = agent.create_session("把碗放到中间", "g1", "fixture")
    refs = []
    for x, role in ((55, "before"), (170, "after")):
        image = agent.memory.put_resource(picture((x,), texture=True), "image/jpeg")
        ref = replace(image, metadata=dict(role=role, camera="head", width=240, height=180))
        agent.memory.register_resource(ref)
        refs.append(ref)
    # A Windows clock tick can cover both writes. Give the two simulated
    # events an explicit order after the task's creation.
    start = max(agent.memory.evidence(path.stem).timestamp for path in agent.memory.journal.glob("*.json"))
    for offset, action, status, resources in ((.000001, "tool_started", "running", ()),
                                              (.000002, "tool_finished", "completed", tuple(refs))):
        event = agent.memory.write(Record(session.id, session.task_id, skill, Domain.EXECUTION, action, status,
                                         {"robot_id": "g1"}, resource_refs=resources, call_id="pick",
                                         timestamp=start + offset))
    for alias, ref in enumerate(refs):
        aliases[f"image_{alias}"] = {"record_id": event.id, "resource_id": ref.id}
    decision = Decision("call_tool", {"name": SELECT_IMAGES_TOOL, "arguments": {"call_id": "pick"}})
    output = asyncio.run(agent._dispatch(session, decision, 0, 5))["result"]
    assert output["payload"]["status"] == "paired", output
    change = output["payload"]["visual_change"]
    assert change["status"] == "changed" and change["inside_region"] is None
    assert change["scope"] == "image_plane_only" and not output.get("verification")
    assert not agent.ledgers and "effect" not in output["payload"]
