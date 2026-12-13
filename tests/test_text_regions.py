"""Synthetic text-provider contracts. No learned inference or real annotations."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image, ImageDraw
from primitive_vla.planning import Decision
import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.table_search import TOOL
from scene_memory.tabletop_semantics import MODEL_SHA
from scene_memory.text_regions import TextRegionQuery
from test_bowl_appearance import setup
from test_semantic_table_search import detector
from test_table_search import visit


FIXTURE = sha256(b"synthetic-text-provider-v1").hexdigest()
DIE = {"bbox_xyxy": [40, 60, 90, 110], "score": .85}
BLOCK = {"bbox_xyxy": [145, 60, 195, 110], "score": .82}


def picture(only_block=False):
    image = Image.new("RGB", (240, 180), "#485261")
    draw = ImageDraw.Draw(image)
    draw.rectangle((145, 60, 194, 109), fill="yellow")
    if not only_block:
        draw.rectangle((40, 60, 89, 109), fill="yellow")
        for x in (50, 65, 80):
            draw.ellipse((x-3, x+17, x+3, x+23), fill="black")
    stream = BytesIO()
    image.save(stream, format="JPEG")
    return stream.getvalue()


def read(agent, session):
    decision = Decision("call_tool", {"name": TOOL, "arguments": {}})
    reply = asyncio.run(agent._dispatch(session, decision, 0, 5))
    assert reply["status"] == "completed"
    return reply["result"]["payload"]


def response(data, phrase, boxes):
    return dict(image_sha256=sha256(data).hexdigest(), query=phrase, model_sha256=FIXTURE, candidates=boxes)


def run(path, rgb, proposals, *, query="yellow die", goal=None, review=None, enabled=True, stale=False,
        coverage_fault=None):
    seen = []

    def detect(data, phrase):
        seen.append((data, phrase))
        if isinstance(proposals, Exception):
            raise proposals
        return response(data, phrase, proposals)

    agent = build_task_service(None, path).agent
    model = detector(("bowl", 80.5, 6, 6))
    options = {"text_query": TextRegionQuery(query, FIXTURE, .6, detect)} if enabled else {}
    search = setup(agent, model, **options)
    session = agent.create_session(goal or f"find a {query} on the table", "g1", "fixture")
    initial = read(agent, session)
    if initial["grounding"] == "unsupported":
        assert not seen and not initial["candidates"] and model.session.calls == 0
        return initial
    args = visit(search, session, coverage="full")
    args["rgb"] = rgb
    camera = args["capture"]
    sha = sha256(rgb).hexdigest()
    for packet in (camera, camera["exposure"], camera["coverage_check"], args["judgment"]):
        packet["image_sha256"] = sha
    camera["coverage_check"].update(scope=camera["scope"], observe_call_id=camera["call_id"])
    if coverage_fault:
        camera["coverage_check"].update(coverage_fault)
    if stale:
        camera.pop("exposure")
    # A projected fixed bowl overlapping the die may not lend it an ID.
    camera["table_projection"] = dict(scope=camera["scope"], source_ref="projection", calibration_ref="K",
        image_sha256=sha, observe_call_id=camera["call_id"], table_correspondence_verified=True,
        items=[dict(item_id=11, bbox_xyxy=DIE["bbox_xyxy"], supported_on_table=True, support_source_ref="depth")])
    if review is None:
        args["judgment"] = None
    else:
        args["judgment"].update({"method": "manual", "target_label": query, **review})
    result = search.record_visit(session, **args)
    assert search.record_visit(session, **args) == result
    state = read(agent, session)
    assert state["latest_review"] == result and not state["allows_3d_object_binding"]
    assert not agent.ledgers and {c.name for c in agent.router.calls.values()} == {TOOL}
    if state["target_label"] == "bowl":
        assert not seen and model.session.calls == 2
    else:
        assert model.session.calls == 0 and seen == ([] if stale else [(rgb, query)])
        assert state["candidates"][0]["item_ids"] == []
        if not stale:
            proposal = result["visual"]
            assert proposal["association"] is None and proposal["query"] == query
            assert proposal["image_sha256"] == sha and proposal["scope"] == "text_conditioned_2d_only"
    return state


def test_literal_phrase_and_same_input_fixed_control(tmp_path):
    rgb = picture()
    fixed = run(tmp_path / "fixed", rgb, [], enabled=False)
    assert fixed["grounding"] == "unsupported" and fixed["next_observation"]["action"] == "clarify_target"
    # The fixed host rejects the instruction before capture. Exercise its
    # three-label image API separately on the same JPEG, with canned logits.
    labels = detector(("bowl", 80.5, 6, 6)).inspect(rgb)
    assert set(labels) == {"bowl", "bottle", "cup"}
    assert all(r["image_sha256"] == sha256(rgb).hexdigest() for r in labels.values())
    for phrase, expected in (("yellow die", DIE), ("yellow block", BLOCK)):
        state = run(tmp_path / phrase, rgb, [expected], query=phrase)
        result = state["latest_review"]
        assert result["visual"]["candidates"] == [expected] and result["visual"]["status"] == "unique"
        assert result["verdict"] == "uncertain" and state["next_observation"]["action"] == "verify_table"
    alias = run(tmp_path / "alias", rgb, [], goal="帮我找桌上的碗")
    assert alias["target_label"] == "bowl" and alias["latest_review"]["visual"]["scope"] == "semantic_2d_only"
    chinese = run(tmp_path / "zh", rgb, [DIE], query="黄色骰子", goal="帮我找桌上的黄色骰子")
    assert chinese["target_label"] == "黄色骰子"


@pytest.mark.parametrize("goal", ["find a yellow die on the table and move it", "find a block on the table",
                                  "do not find a yellow die on the table"])
def test_never_rewrite_goal_to_operator_phrase(tmp_path, goal):
    assert run(tmp_path, picture(), [DIE], goal=goal)["grounding"] == "unsupported"


@pytest.mark.parametrize("boxes,absent,review,status,verdict", [
    ([DIE, BLOCK], False, None, "ambiguous", "uncertain"),
    ([dict(DIE, score=.2)], False, None, "poor_quality", "uncertain"),
    ([], False, None, "not_detected", "uncertain"),  # simulated miss
    ([], True, None, "not_detected", "uncertain"),   # same output without independent review
    ([], True, {}, "not_detected", "absent"),
    ([], True, {"coverage": "partial"}, "not_detected", "uncertain"),
    ([], True, {"method": "automatic"}, "not_detected", "uncertain"),
    ([], True, {"target_label": "bowl"}, "not_detected", "uncertain"),
    ([DIE], True, {}, "unique", "uncertain"),  # false positive vs. negative review
])
def test_distractor_miss_and_independent_negative(tmp_path, boxes, absent, review, status, verdict):
    result = run(tmp_path, picture(only_block=absent), boxes, review=review)["latest_review"]
    assert result["visual"]["status"] == status and result["verdict"] == verdict
    assert result["hume_status"] == ("failure" if verdict == "absent" else "uncertain")
    assert result["checks"]["target_visible_on_table"] == (False if verdict == "absent" else "unknown")


def test_not_run_before_exposure_verification(tmp_path):
    result = run(tmp_path, picture(), [DIE], stale=True)["latest_review"]
    assert "visual" not in result and result["verdict"] == "uncertain"


@pytest.mark.parametrize("fault", [{"scope": {"table_id": 42}}, {"table_id": 42},
                                   {"observe_call_id": "other"}, {"source_ref": "camera-log"}])
def test_foreign_coverage_never_establishes_absence(tmp_path, fault):
    result = run(tmp_path, picture(True), [], review={}, coverage_fault=fault)["latest_review"]
    assert result["verdict"] == "uncertain" and result["checks"]["target_visible_on_table"] == "unknown"


@pytest.mark.parametrize("error", [KeyError("missing"), IndexError("no output")])
def test_failed_provider_still_records_original_frame(tmp_path, error):
    state = run(tmp_path, picture(), error, review={})
    review = state["latest_review"]
    assert state["pending"] == [] and review["evidence_refs"]["resource_id"]
    assert review["verdict"] == "uncertain" and review["visual"]["reason"] == "provider_failed"
    assert review["visual"]["candidate_count"] is None


@pytest.mark.parametrize("changes", [
    {"image_sha256": "0"*64}, {"model_sha256": MODEL_SHA}, {"query": "bowl"},
    {"verdict": "absent"}, {"candidates": [dict(DIE, bbox_xyxy=[40, 60, 241, 110])]},
    {"candidates": [dict(DIE, score=True)]}, {"candidates": [dict(DIE, score=float("nan"))]},
    {"candidates": [dict(DIE, item_id=11)]},
])
def test_malformed_or_substituted_regions_do_not_decide(changes):
    def detect(data, phrase):
        return {**response(data, phrase, [DIE]), **changes}

    output = TextRegionQuery("yellow die", FIXTURE, .6, detect)(picture())
    assert output["status"] == "poor_quality" and output["candidate_count"] is None
    json.dumps(output, allow_nan=False)


def test_backend_failure_and_known_closed_model():
    def failed(data, phrase):
        raise RuntimeError("offline")

    with pytest.raises(ValueError):
        TextRegionQuery("yellow die", MODEL_SHA, .6, failed)
    output = TextRegionQuery("yellow die", FIXTURE, .6, failed)(picture())
    assert output["status"] == "poor_quality" and output["reason"] == "provider_failed"


def test_query_cannot_be_swapped_after_visit_reservation(tmp_path):
    def detect(*_):
        pytest.fail("mismatched provider should never run")

    agent = build_task_service(None, tmp_path).agent
    search = setup(agent, detector(), text_query=TextRegionQuery("yellow die", FIXTURE, .6, detect))
    session = agent.create_session("find a yellow die on the table", "g1", "fixture")
    args = visit(search, session)
    search._text_query = TextRegionQuery("yellow die", FIXTURE, .3, detect)
    with pytest.raises(ValueError, match="binding changed"):
        search.record_visit(session, **args)


def test_inventory_distinguishes_config_index_and_bytes(tmp_path):
    from scripts.inventory_619_text_detection import _scan

    (tmp_path / "tokenizer_config.json").write_text("{}")
    index = {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "a.safetensors").write_bytes(b"unverified")
    fixed = tmp_path / "model.onnx"
    fixed.write_bytes(b"not-the-approved-model")
    result = _scan(tmp_path, fixed, {"MODEL_SHA": MODEL_SHA})
    assert result["indexes"][0]["missing"] == ["b.safetensors"]
    assert result["indexes"][0]["tokenizer_files"] == []
    assert [item["scope"] for item in result["candidates"]] == ["unverified", "unverified"]
