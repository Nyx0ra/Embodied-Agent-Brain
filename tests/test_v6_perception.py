"""Synthetic cached outputs only. No field fixture, model inference or V6 import."""
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA, LABELS, _decode, _select
from scene_memory.v6_perception import adapt_m3, adapt_household


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sample(tmp_path):
    root, results = tmp_path / "fixture", tmp_path / "model"
    slot = results / "frames/01"
    for directory in (root / "results", root / "quality/source", slot / "raw"):
        directory.mkdir(parents=True)
    record = dict(index=0, record_id="run/000000", group="station", stamp_color_s=1.0)
    export = dict(dataset=root.name, variant="test", frame_count=1, manual_left_frames=0,
                  autonomous_frames=1, frames=[record], alignment=dict(trajectory_epoch="epoch", camera_frame="rgb"),
                  files=dict(rgb="results/frame%06d.jpg", depth="results/depth%06d.png",
                             depth_source="quality/source/%06d.png", body_mask="results/mask%06d.png",
                             poses_tum="traj_tum.txt"),
                  depth=dict(type="uint16", distance_model="optical_axis_z", invalid_value=0, png_depth_scale=1000,
                             range_mm=[350, 4500], source_labels={"1": "retained ToF measurement"}))
    _write(root / "manifest.json", export)
    (root / "traj_tum.txt").write_text("1.0 0 0 0 0 0 0 1\n")
    _write(root / "quality/transient_regions_320x240.json", {})
    size = (64, 64)
    Image.new("RGB", size).save(slot / "input.jpg")
    rgb = root / "results/frame000000.jpg"
    rgb.write_bytes((slot / "input.jpg").read_bytes())
    depth = np.zeros(size, dtype=np.uint16)
    depth[24, 24:30] = [500, 1500, 4100, 2000, 2000, 2000]
    source = np.zeros(size, dtype=np.uint8)
    source[24, 24:30] = [1, 1, 1, 2, 3, 4]
    Image.fromarray(depth).save(root / "results/depth000000.png")
    Image.fromarray(source).save(root / "quality/source/000000.png")
    Image.new("L", size).save(root / "results/mask000000.png")

    logits = np.full((1, 300, 80), -20, dtype=np.float32)
    logits[0, 0, LABELS["cup"]] = 2.0
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    boxes[0, 0] = [.5, .5, .25, .25]
    raw, rows = {}, []
    for name in ("original", "reflected"):
        file = slot / "raw" / (name + ".npz")
        np.savez(file, logits=logits, pred_boxes=boxes)
        rows.append(_decode(logits, boxes, size, name == "reflected"))
        raw[file.relative_to(results).as_posix()] = _digest(file)
    outputs = [sha256(logits.tobytes() + boxes.tobytes()).hexdigest()] * 2
    common = dict(width=64, height=64, image_sha256=_digest(rgb))
    predictions = {k: dict(**common, scope="semantic_2d_only", model_sha256=MODEL_SHA, output_sha256=outputs,
                           profile_id=sha256(f"{TabletopDetector.profile_id}/{k}".encode()).hexdigest(),
                           **_select(rows, k, size)) for k in LABELS}
    row = dict(**common, source="M3/frame000000.jpg", source_sha256=_digest(rgb), image="frames/01/input.jpg",
               gif_frame=None, raw_sha256=raw, results=predictions)
    report = results / "report.json"
    _write(report, dict(scope="unlabelled_m3_screen", model_sha256=MODEL_SHA, frames=[row]))
    return root, report


def test_measured_depth_only_and_no_identity(sample):
    result = adapt_m3(*sample)
    assert not result["facts"] and not result["execution_authorized"] and not result["physical_result_verified"]
    assert result["summary"]["by_label"]["cup"]["unique_frames"] == 1
    frame, = result["frames"]
    assert frame["frame_id"] == "run/000000" and frame["stamp_color_s"] == 1 and frame["depth_stamp_s"] is None
    cup, = frame["candidates"]
    assert cup["label"] == "cup" and cup["bbox_xyxy"] == [24, 24, 40, 40]
    assert cup["candidate_fields"]["05"] == ["cups"] and "physical_identity" in cup["gaps"]
    assert cup["depth"]["source_counts"] == [250, 3, 1, 1, 1]
    assert cup["depth"]["retained_px"] == 2
    assert cup["depth"]["z_m_p05_median_p95"] == pytest.approx([.55, 1., 1.45])


def test_moving_or_masked_pixels_do_not_supply_depth(sample):
    root, report = sample
    for i, member in enumerate(("results/mask000000.png", "quality/excluded/000000.png")):
        path = root / member
        path.parent.mkdir(exist_ok=True)
        mask = Image.new("L", (64, 64))
        mask.putpixel((24+i, 24), 255)
        mask.save(path)
    _write(root / "quality/transient_regions_320x240.json", {"0": []})
    box = adapt_m3(root, report)["frames"][0]["candidates"][0]
    assert box["depth"]["excluded_px"] == 2 and box["depth"]["z_m_p05_median_p95"] is None
    assert "no_retained_depth_in_range" in box["gaps"]


@pytest.mark.parametrize("fault", ["stamp", "identity", "unit", "source", "scope", "count", "label",
                                     "box", "pixels", "profile", "tensor", "depth", "invalid", "hash"])
def test_bad_binding_fails(sample, fault):
    root, report = sample
    manifest = root / "manifest.json"
    release = json.loads(manifest.read_text())
    doc = json.loads(report.read_text())
    row = doc["frames"][0]
    observation = row["results"]["cup"]
    if fault == "stamp":
        release["frames"][0]["stamp_color_s"] = 2
    elif fault == "identity":
        release["frames"][0]["record_id"] = "run/000001"
    elif fault == "unit":
        release["depth"]["png_depth_scale"] = 1
    elif fault == "source":
        row["source"] = "M3/frame000001.jpg"
    elif fault == "scope":
        doc["scope"] = "synthetic"
    elif fault == "count":
        release["frame_count"] = 2
    elif fault == "label":
        observation["target_label"] = "white"
    elif fault == "box":
        observation["candidates"][0]["bbox_xyxy"][0] += 1
    elif fault == "pixels":
        (root / "results/frame000000.jpg").write_bytes(b"modified")
    elif fault == "profile":
        observation["profile_id"] = "older"
    elif fault == "tensor":
        row["raw_sha256"]["frames/01/raw/original.npz"] = "wrong"
    elif fault == "depth":
        Image.new("L", (64, 64)).save(root / "quality/source/000000.png")
    elif fault == "invalid":
        observation["candidates"][0]["score"] = float("nan")
    _write(manifest, release)
    _write(report, doc)
    with pytest.raises(ValueError):
        adapt_m3(root, report, report_sha256="wrong" if fault == "hash" else None)


def test_archive_and_unpacked_grid_must_match(sample):
    root, report = sample
    archive = root.parent / "capture.zip"
    with ZipFile(archive, "w") as z:
        for path in root.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(root.parent).as_posix())
    pin = dict(archive=archive, archive_sha256=_digest(archive), report_sha256=_digest(report))
    assert adapt_m3(*sample, **pin)["archive_sha256"] == pin["archive_sha256"]
    (root / "results/mask000000.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="member changed"):
        adapt_m3(*sample, **pin)


def test_mixed_media_no_pose_time_or_task_claims(sample):
    _, path = sample
    doc = json.loads(path.read_text())
    doc.update(scope="unlabelled_development_replay", attempts=[dict(success=True)])
    doc["frames"][0].update(source="video.gif", gif_frame=4, reference_label="white", cup_empty=True)
    _write(path, doc)
    data = adapt_household(path)
    frame, = data["frames"]
    cup, = frame["candidates"]
    assert frame["stamp_color_s"] is frame["frame_seq"] is cup["depth"] is None
    assert not data["facts"] and "cup_empty" not in frame and "reference_label" not in cup
