"""Offline checks of the boundary between image proposals and shelf facts."""
from hashlib import sha256

import pytest

from scene_memory.tabletop_semantics import MODEL_SHA
from scene_memory.topagent_shelf import PINK_PROFILE_ID, semantic_inventory


IMAGE = b"fixture-image"
DIGEST = sha256(IMAGE).hexdigest()
BOX = [9, 10, 39, 43]


def detection(label="bowl", box=BOX):
    return dict(scope="semantic_2d_only", target_label=label, model_sha256=MODEL_SHA,
                image_sha256=DIGEST, status="unique",
                candidates=[dict(bbox_xyxy=box, reflected_box=box, scores=[.93, .95])])


def cues(box=BOX):
    return dict(scope="appearance_only", image_sha256=DIGEST, appearance_status="unique", profile_id=PINK_PROFILE_ID,
                regions={"appearance_0": dict(bbox_xyxy=box, image_sha256=DIGEST)})


def test_color_requires_colocated_semantics():
    assert not semantic_inventory(IMAGE, {}, cues())["objects"]
    results = {"bowl": detection(), "table": detection("table", [1, 5, 60, 55])}
    colored = semantic_inventory(IMAGE, results, cues())
    bowl, table = colored["objects"].values()
    assert bowl["color"] == "pink" and bowl["noun"] == "bowl"
    assert table["noun"] == "table" and "on" not in bowl and "free_layers" not in table
    for prior in (None, cues([105, 111, 130, 140]), dict(cues(), appearance_status="ambiguous"),
                  dict(cues(), profile_id="blue")):
        candidate = next(iter(semantic_inventory(IMAGE, results, prior)["objects"].values()))
        assert "color" not in candidate
    results["bowl"]["status"] = "ambiguous"
    assert [x["noun"] for x in semantic_inventory(IMAGE, results, cues())["objects"].values()] == ["table"]


def test_display_conflict_excludes_candidate_without_claiming_an_empty_room():
    results = {"bowl": detection(), "screen": detection("screen", [0, 0, 45, 45])}
    row = semantic_inventory(IMAGE, results, cues())
    assert {x["noun"] for x in row["objects"].values()} == {"screen"}
    assert set(row["screen_conflicts"]) == {"appearance_0", "bowl_1"}


def test_no_reference_transfer_across_frames_or_models():
    with pytest.raises(ValueError):
        semantic_inventory(IMAGE, {}, dict(cues(), image_sha256="unrelated"))
    for fields in (dict(image_sha256="other"), dict(target_label="screen"), dict(model_sha256="other")):
        with pytest.raises(ValueError):
            semantic_inventory(IMAGE, {"bowl": dict(detection(), **fields)})
    first = semantic_inventory(IMAGE, {"bowl": detection()})
    second = semantic_inventory(b"second", {"bowl": dict(detection(), image_sha256=sha256(b"second").hexdigest())})
    assert first["objects"].keys().isdisjoint(second["objects"])
