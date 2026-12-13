"""Deterministic detector contract tests. No model, network or ORT dependency."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from scene_memory.tabletop_semantics import TabletopDetector, _decode, _select
from scene_memory.visual_change import review_visual_change
from test_bowl_appearance import picture
from test_semantic_table_search import detector
from test_visual_change import fixture


BOX = [40, 50, 120, 110]
OTHER = [145, 50, 230, 100]


def select(first, last=None):
    return _select([first, first if last is None else last], "bowl", (240, 180))


def test_low_scoring_second_label_is_diagnostic_and_cannot_turn_a_cup_into_a_bowl():
    result = select([(.93, 45, BOX), (.30, 41, BOX), (.27, 45, OTHER)])
    assert result["status"] == "unique" and result["candidate_count"] == 1
    assert result["weak_count"] == 1 and result["weak_proposals"][0]["bbox_xyxy"] == OTHER
    assert select([(.92, 41, BOX), (.41, 45, BOX)])["reason"] == "weak_only"
    close = select([(.90, 45, BOX)], [(.75, 45, BOX), (.68, 41, BOX)])
    assert close["reason"] == "conflicting_category" and close["status"] == "poor_quality"


def test_duplicate_queries_may_merge_but_two_views_must_agree_and_not_clip():
    strong = (.93, 45, BOX)
    near = (.65, 45, [41, 50, 119, 110])
    assert select([strong, near])["status"] == "unique"
    assert select([strong], [(.75, 45, OTHER)])["status"] == "ambiguous"
    assert select([strong, (.48, 45, OTHER)])["status"] == "ambiguous"
    assert select([strong], [])["status"] == "poor_quality"
    assert select([strong], [(.59, 45, BOX)])["status"] == "poor_quality"
    assert select([(.91, 45, [4, 50, 80, 110])], [(.91, 45, [0, 50, 80, 110])])["reason"] == "edge_or_small"
    assert select([(.94, 45, [110, 80, 118, 90])])["status"] == "poor_quality"


def test_large_object_or_support_needs_more_context_even_with_stable_class_scores():
    result = select([(.97, 45, [20, 20, 205, 160])])
    assert result["status"] == "poor_quality" and result["reason"] == "insufficient_context"
    assert result["candidates"][0]["needs_context"]
    # Even if just one orientation crosses the limit, do not confer a sighting.
    result = select([(.98, 45, [10, 10, 129, 100])], [(.97, 45, [10, 10, 130, 100])])
    assert result["reason"] == "insufficient_context"


@pytest.mark.parametrize("fault", ["nan", "shape", "width", "infinite"])
def test_reject_corrupt_model_outputs(fault):
    logits = np.zeros((1, 300, 80), np.float32)
    boxes = np.zeros((1, 300, 4), np.float32)
    if fault == "nan":
        logits[0, 14, 3] = np.nan
    elif fault == "shape":
        logits = logits[:, :, :79]
    elif fault == "width":
        boxes[0, 14, 2] = -1
    else:
        boxes[0, 14, 0] = np.inf
    with pytest.raises(ValueError):
        _decode(logits, boxes, (640, 480), False)


def test_rgb_and_horizontal_reflection_produce_original_pixel_boxes_and_replayable_logits(tmp_path):
    model = detector(("bowl", 80.5, 6, 5))
    data = picture()
    feeds = []
    run = model.session.run

    def capture(names, inputs):
        pixels = inputs["pixel_values"]
        assert pixels.shape == (1, 3, 640, 640) and pixels.dtype == np.float32
        assert pixels.flags.c_contiguous and 0 <= pixels.min() < pixels.max() <= 1
        feeds.append(pixels)
        return run(names, inputs)

    model.session.run = capture
    out = tmp_path / "raw"
    results = model.inspect(data, raw_dir=out)
    assert json.loads(json.dumps(results, allow_nan=False)) == results
    assert np.array_equal(feeds[0][:, :, :, ::-1], feeds[1])
    assert len(set(r["profile_id"] for r in results.values())) == 3
    row = results["bowl"]
    assert row["image_sha256"] == sha256(data).hexdigest()
    assert row["candidates"][0]["bbox_xyxy"] == [49, 61, 112, 110]
    assert row["candidates"][0]["reflected_box"] == [49, 61, 112, 110]
    for idx, view in enumerate(("original", "reflected")):
        with np.load(out / (view + ".npz"), allow_pickle=False) as raw:
            assert sha256(raw["logits"].tobytes() + raw["pred_boxes"].tobytes()).hexdigest() == row["output_sha256"][idx]
    with pytest.raises(FileExistsError):
        model.inspect(data, raw_dir=out)


def test_bad_input_or_weight_does_not_run_inference(tmp_path):
    file = tmp_path / "model.onnx"
    file.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="file size"):
        TabletopDetector(file)
    model = detector()
    with pytest.raises(ValueError):
        model.for_target("chair")
    with pytest.raises(ValueError):
        model.inspect(b"not a jpeg")
    assert model.session.calls == 0


def test_rim_hints_cannot_override_a_missing_class(monkeypatch):
    monkeypatch.setattr("scene_memory.tabletop_semantics.rim_candidates",
                        lambda _: [{"score": 1., "bbox_xyxy": BOX}])
    row = detector().for_target("bowl")(picture())
    assert row["rim_hints"] and not row["candidates"] and row["status"] == "not_detected"


def test_pick_bowl_cannot_report_the_displacement_of_a_cup():
    pair, blobs, reports = fixture()
    pair = replace(pair, before=replace(pair.before, source="execution.unitree.pick_bowl"),
                   terminal=replace(pair.terminal, source="execution.unitree.pick_bowl"))
    for result in reports.values():
        result["target_label"] = "cup"
    change = review_visual_change(pair, blobs.__getitem__, reports.__getitem__)
    assert change["status"] == "uncertain" and "semantic target" in change["reason"]
    for result in reports.values():
        result["target_label"] = "bowl"
    assert review_visual_change(pair, blobs.__getitem__, reports.__getitem__)["status"] == "changed"
