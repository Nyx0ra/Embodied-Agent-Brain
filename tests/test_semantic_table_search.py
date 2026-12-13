"""Host integration with controlled COCO tensors. No model or hardware calls."""
import json

import numpy as np
import pytest

from scene_memory.bowl_appearance import BowlAppearance
from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch, TableStation
from scene_memory.tabletop_semantics import TabletopDetector
from test_bowl_appearance import exemplar, visual_visit
from test_table_search import QUERY


GOALS = {"bowl": QUERY, "cup": "帮我找桌上的马克杯", "bottle": "find a bottle on the table"}
COCO = {"bowl": 45, "cup": 41, "bottle": 39}


class ControlledOutputs:
    """Each entry supplies category, centre x, original and reflected logits."""

    def __init__(self, proposals):
        self.proposals = proposals
        self.calls = 0

    def run(self, names, feeds):
        assert names == ["logits", "pred_boxes"]
        assert set(feeds) == {"pixel_values"}
        logits = np.full((1, 300, 80), -8, np.float32)
        boxes = np.zeros((1, 300, 4), np.float32)
        reflected = self.calls % 2
        self.calls += 1
        for i, (category, x, first, second) in enumerate(self.proposals):
            logits[0, i, COCO[category]] = second if reflected else first
            boxes[0, i] = ((240-x if reflected else x) / 240, 85.5/180, 63/240, 49/180)
        return logits, boxes


def detector(*proposals):
    model = TabletopDetector.__new__(TabletopDetector)
    model.session = ControlledOutputs(proposals)
    return model


def setup(tmp_path, target, appearance, *, graph_label=None):
    agent = build_task_service(None, tmp_path).agent
    table = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
    item = dict(id=11, object_tag=graph_label or target, bbox_center=[1, 2, .85], bbox_extent=[.1, .1, .1])
    edge = dict(source=11, target=9, relation="on", verified=True)
    meta = dict(scene_id="house", coordinate_frame="map", up_axis="z", unit="metre")
    scene = TableScene.from_json(*(json.dumps(x).encode() for x in ([table, item], [edge], meta)),
                                 floor_z_m=0, min_table_height_m=.3)
    station = TableStation(9, (1, 2, 0), .05, .1, "station/1", scene.digest, "grid-v1", "map", "coverage/1")
    search = TableSearch(agent, scene, max_visits=3, stations=[station], map_version="grid-v1",
                         control_session=lambda _: "device", appearance=appearance)
    session = agent.create_session(GOALS[target], "g1", "fixture")
    return search, session, visual_visit(search, session)


@pytest.mark.parametrize("target", GOALS)
def test_agreement_with_same_class_projection_and_support_reports_sighting_only(tmp_path, target):
    model = detector((target, 80.5, 5, 4))
    search, session, args = setup(tmp_path, target, model)
    result = search.record_visit(session, **args)
    assert result["verdict"] == "present" and result["review_method"] == "automatic"
    assert result["proposition_only"] and not result["allows_3d_object_binding"]
    visual = result["visual"]
    assert visual["target_label"] == target and visual["profile_id"] == model.for_target(target).profile_id
    assert visual["association"]["item_id"] == 11
    progress = search.progress(session)
    assert progress["target_label"] == target and progress["next_observation"]["action"] == "report_sighting"
    assert search.record_visit(session, **args) == result and model.session.calls == 2
    assert not search.agent.ledgers and not search.agent.router.calls


@pytest.mark.parametrize("fault", ["no_projection", "no_support", "wrong_graph_class", "missing_exposure"])
def test_strong_detector_output_alone_cannot_prove_table_presence(tmp_path, fault):
    model = detector(("cup", 80.5, 6, 6))
    graph_label = "bowl" if fault == "wrong_graph_class" else "cup"
    search, session, args = setup(tmp_path, "cup", model, graph_label=graph_label)
    frame = args["capture"]
    if fault == "no_projection":
        frame.pop("table_projection")
    elif fault == "no_support":
        frame["table_projection"]["items"][0].pop("support_source_ref")
    elif fault == "missing_exposure":
        frame.pop("exposure")
    result = search.record_visit(session, **args)
    assert result["verdict"] == "uncertain"
    assert model.session.calls == (0 if fault == "missing_exposure" else 2)
    assert search.progress(session)["candidates"][0]["can_review"] is True


@pytest.mark.parametrize("proposals, status, action", [
    ([("cup", 80.5, 7, 7)], "not_detected", "request_full_coverage"),
    ([("bottle", 80.5, 0, 0)], "poor_quality", "request_clear_view"),
    ([("bottle", 80.5, 7, -8)], "poor_quality", "request_clear_view"),
    ([("bottle", 80.5, 6, 6), ("cup", 80.5, 4, 4)], "poor_quality", "request_clear_view"),
    ([("bottle", 80.5, 6, 6), ("bottle", 180, 5, 5)], "ambiguous", "clarify_target"),
])
def test_uncertain_candidates_only_prompt_an_observation_or_clarification(tmp_path, proposals, status, action):
    search, session, args = setup(tmp_path, "bottle", detector(*proposals))
    result = search.record_visit(session, **args)
    assert result["verdict"] == "uncertain" and result["visual"]["status"] == status
    assert result["visual"]["association"] is None
    progress = search.progress(session)
    assert progress["next_observation"]["action"] == action
    assert progress["candidates"][0]["last_appearance"] is None


@pytest.mark.parametrize("target", ["cup", "bottle"])
@pytest.mark.parametrize("judged", [None, "bowl", "same"])
def test_bowl_exemplar_cannot_cross_classes_and_manual_review_must_match(tmp_path, monkeypatch, target, judged):
    def forbidden(*args):
        pytest.fail("bowl colour matcher should be skipped for non-bowl goals")

    monkeypatch.setattr(BowlAppearance, "__call__", forbidden)
    search, session, args = setup(tmp_path, target, exemplar())
    if judged:
        frame = args["capture"]
        args["judgment"] = dict(scope=frame["scope"], source_ref="human", method="manual", reviewer="reader",
                                reviewed_at=15, target_label=target if judged == "same" else judged,
                                image_sha256=frame["image_sha256"], observe_call_id=frame["call_id"],
                                table_correspondence_verified=True, recognition_reliable=True,
                                coverage="full", visible_on_table=True)
    result = search.record_visit(session, **args)
    assert result["verdict"] == ("present" if judged == "same" else "uncertain")
    assert search.progress(session)["target_label"] == target
