"""Checks on synthetic image planes, with controlled detector outputs."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest
from primitive_vla.contracts import ResourceRef

from scene_memory.attempt_images import AttemptPair, JournalImage, UnknownPair
from scene_memory.visual_change import review_visual_change


REGION = dict(session_id="s", task_id="t", execution_call_id="pick", camera="head",
              width=240, height=180, source_ref="fixture-v1", bbox_xyxy=[125, 60, 185, 140])


def fixture(*, x=140, background="fixed", observe=False):
    rng = np.random.default_rng(0)
    surface = rng.integers(30, 170, (180, 240, 3), dtype=np.uint8)
    if background == "blank":
        surface.fill(60)
    blobs, reports = {}, {}
    frames = []
    for i, left in enumerate((20, x)):
        array = surface.copy()
        if i and background == "camera_shift":
            array = np.roll(array, x-20, axis=1)
        array[80:120, left:left+30] = [230, 100, 180]
        if i:
            array[170:, :20] = 255
        buf = BytesIO()
        Image.fromarray(array).save(buf, format="JPEG")
        raw = buf.getvalue()
        digest = sha256(raw).hexdigest()
        key = f"image-{i}"
        blobs[key] = raw
        reports[raw] = dict(status="unique", profile_id="fixture/1", image_sha256=digest,
                            width=240, height=180, candidates=[dict(bbox_xyxy=[left, 80, left+30, 120])])
        later = observe and i
        ref = ResourceRef("blob:" + digest, "image/jpeg", id=key,
                          metadata=dict(camera="head", width=240, height=180))
        frames.append(JournalImage("s", "t", key, ref, "observation" if later else "end",
                                   "cam" if later else "pick", "observe" if later else "move", 2 if later else 1))
    return AttemptPair(*frames), blobs, reports


def review(pair, blobs, reports, region=None):
    result = review_visual_change(pair, blobs.__getitem__, reports.__getitem__, target_region=region)
    assert result["scope"] == "image_plane_only"
    assert result["reason"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    if result["status"] == "uncertain":
        assert result["inside_region"] is None
    return result


@pytest.mark.parametrize("observe", [False, True])
def test_stationary_background_and_same_attempt_support_only_an_image_change(observe):
    pair, blobs, reports = fixture(observe=observe)
    result = review(pair, blobs, reports, REGION)
    assert result["status"] == "changed" and result["inside_region"] is True
    assert result["evidence"]["delta_xy_px"] == [120, 0]
    assert result["evidence"]["terminal"]["call_id"] == pair.terminal.call_id
    assert result["evidence"]["before"]["image_sha256"] == sha256(blobs["image-0"]).hexdigest()
    assert not {"lifted", "released_upright", "inside_mark", "effect", "success"}.intersection(result)


@pytest.mark.parametrize(("x", "status", "inside"), [
    (20, "unchanged", False), (24, "uncertain", None), (100, "changed", None), (60, "changed", False),
])
def test_position_and_region_are_separate_2d_checks(x, status, inside):
    result = review(*fixture(x=x), REGION)
    assert result["status"] == status and result["inside_region"] is inside


@pytest.mark.parametrize("region", [None, dict(REGION, execution_call_id="prior"),
    dict(REGION, camera="wrist"), dict(REGION, source_ref=" "), dict(REGION, width=240.0),
    dict(REGION, bbox_xyxy=[125, 60, 241, 140])])
def test_no_unbound_or_invalid_mark_can_decide_the_region(region):
    result = review(*fixture(), region)
    assert result["status"] == "changed" and result["inside_region"] is None


@pytest.mark.parametrize("background", ["camera_shift", "blank"])
def test_inadequate_or_shifted_background_is_unknown(background):
    result = review(*fixture(background=background), REGION)
    assert result["status"] == "uncertain"
    assert result["evidence"]["background"]["stable_tiles"] == 0


@pytest.mark.parametrize("update", [
    dict(status="ambiguous"), dict(status="not_detected"), dict(status="poor_quality"),
    dict(candidate_count=2), dict(candidates=[dict(clipped=True, bbox_xyxy=[140, 80, 170, 120])]),
    dict(profile_id="other"), dict(width=240.0), dict(height=181), dict(image_sha256="0"*64),
    dict(candidates=[]), dict(candidates=[{}, {}]), dict(candidates=[dict(bbox_xyxy=[-1, 2, 3, 4])]),
    dict(candidates=[dict(bbox_xyxy=[False, 2, 3, 4])]), dict(candidates=[dict(bbox_xyxy=[4, 2, 3, 4])]),
])
def test_detector_result_must_match_original_bytes_and_profile(update):
    pair, blobs, reports = fixture()
    reports[blobs["image-1"]].update(update)
    assert review(pair, blobs, reports, REGION)["status"] == "uncertain"


def test_detector_box_shift_without_local_image_change_is_not_motion():
    pair, blobs, reports = fixture(x=20)
    reports[blobs["image-1"]]["candidates"][0]["bbox_xyxy"] = [140, 80, 170, 120]
    result = review(pair, blobs, reports, REGION)
    assert result["status"] == "uncertain" and "pixel change" in result["reason"]


@pytest.mark.parametrize("failure", ["task", "missing", "changed", "digest", "record", "camera",
                                     "wrong_dimensions", "time", "roles", "unknown"])
def test_identity_and_resource_mismatch_prevent_comparison(failure):
    pair, blobs, reports = fixture()
    last = pair.terminal
    if failure == "task":
        last = replace(last, task_id="other")
    elif failure == "missing":
        blobs.pop("image-0")
    elif failure == "changed":
        blobs["image-1"] = b"corrupt"
    elif failure == "digest":
        blobs["image-1"] = blobs["image-0"]
        last = replace(last, resource=replace(last.resource, uri=pair.before.resource.uri))
    elif failure == "record":
        last = replace(last, record_id="foreign")
    elif failure == "camera":
        last.resource.metadata["camera"] = "wrist"
    elif failure == "wrong_dimensions":
        pair.before.resource.metadata["height"] = last.resource.metadata["height"] = 320
    elif failure == "time":
        last = replace(last, recorded_at=float("nan"))
    elif failure == "roles":
        last.resource.metadata["role"] = "before"
    pair = UnknownPair("no source") if failure == "unknown" else replace(pair, terminal=last)
    assert review(pair, blobs, reports, REGION)["status"] == "uncertain"
