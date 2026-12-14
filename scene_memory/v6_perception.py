"""Read archived 2-D detections as *leads* for V6 evidence collection.

No model calls. Re-evaluate the saved detector outputs, not the task labels or
prior decisions. A proposal index identifies a region in one image only. A
rectangle depth distribution is not an instance pose, support or identity.
Neither output is a synthetic host reply.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .action_evidence import _id
from .tabletop_semantics import LABELS, MODEL_SHA, TabletopDetector, _decode, _select


# Fields that could benefit from *additional* observations of this class.
# No value is assigned, including no inferred count when a class is absent.
_TARGETS = {
    "bottle": {"01": ["water_available"]},
    "cup": {"02": ["long_ids", "demo_ids"], "04": ["home_ids", "small_ids"], "05": ["cups"]},
    "bowl": {"03": ["bowl_bound"], "04": ["bowl_ready"], "05": ["bowl_bound"]},
}
_MISSING = {
    "bottle": ["water_contents", "availability"],
    "cup": ["cup_color", "table_binding", "empty_state"],
    "bowl": ["task_bowl_identity", "support_relation"],
}
_PLANES = dict(rgb="results/frame%06d.jpg", depth="results/depth%06d.png",
               body_mask="results/mask%06d.png", depth_source="quality/source/%06d.png")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(data):
    return sha256(data).hexdigest()


def _read(data):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), "duplicate json key")
        return result

    doc = json.loads(data, object_pairs_hook=unique)
    json.dumps(doc, allow_nan=False)
    return doc


def _report(path, scope, pinned):
    raw = Path(path).read_bytes()
    key = _sha(raw)
    _require(pinned is None or key == pinned, "report digest mismatch")
    report = _read(raw)
    _require(report["scope"] == scope and report["model_sha256"] == MODEL_SHA
             and isinstance(report["frames"], list) and report["frames"], "unexpected detection report")
    return report["frames"], key


def _decode_frame(folder, index, row, rgb=None):
    """Recompute only from the two cached tensors, with every class competing."""
    slot = Path("frames") / f"{index+1:02d}"
    image = row["image"]
    _require(image in ((slot / "input.jpg").as_posix(), (slot / "input.png").as_posix()),
             "unexpected cached image path")
    data = (folder / image).read_bytes()
    image_key = _sha(data)
    _require(image_key == row["image_sha256"] and (rgb is None or data == rgb),
             "mismatched RGB observation")
    with Image.open(BytesIO(data)) as im:
        size = im.size
        _require(size == (row["width"], row["height"]), "wrong RGB grid")
        im.verify()
    rows, hashes = [], []
    for view in ("original", "reflected"):
        member = slot / "raw" / (view + ".npz")
        raw = (folder / member).read_bytes()
        _require(_sha(raw) == row["raw_sha256"][member.as_posix()], "tensor archive mismatch")
        with np.load(BytesIO(raw), allow_pickle=False) as outputs:
            logits, boxes = outputs["logits"], outputs["pred_boxes"]
        hashes.append(_sha(logits.tobytes() + boxes.tobytes()))
        rows.append(_decode(logits, boxes, size, view == "reflected"))

    results, candidates = {}, []
    for label in LABELS:
        result = row["results"][label]
        profile = _sha(f"{TabletopDetector.profile_id}/{label}".encode())
        selected = _select(rows, label, size)
        _require(result["scope"] == "semantic_2d_only" and result["profile_id"] == profile
                 and result["model_sha256"] == MODEL_SHA and result["image_sha256"] == image_key
                 and result["output_sha256"] == hashes and (result["width"], result["height"]) == size
                 and all(result[k] == v for k, v in selected.items()), "inconsistent cached detection")
        results[label] = dict(profile_id=profile, **{k: selected[k] for k in (
            "status", "reason", "candidate_count", "weak_count")})
        for i, box in enumerate(selected["candidates"]):
            gaps = ["current_task_frame", "physical_identity", *_MISSING[label]]
            if selected["status"] != "unique":
                gaps.append(selected["reason"])
            candidates.append(dict(**box, label=label, status=selected["status"], reason=selected["reason"],
                                   proposal_index=i, candidate_fields=deepcopy(_TARGETS[label]),
                                   gaps=gaps, depth=None))
    return dict(source=row["source"], source_sha256=row["source_sha256"], image_sha256=image_key,
                output_sha256=hashes, width=size[0], height=size[1], results=results, candidates=candidates)


def _summary(scope, frames, **metadata):
    labels = {}
    for label in LABELS:
        items = [f["results"][label] for f in frames]
        statuses = Counter(item["status"] for item in items)
        labels[label] = dict(candidates=sum(c["label"] == label for f in frames for c in f["candidates"]),
                             candidate_frames=sum(item["candidate_count"] > 0 for item in items),
                             unique_frames=statuses["unique"], status_counts=dict(statuses))
    candidates = [c for f in frames for c in f["candidates"]]
    summary = dict(frames=len(frames), candidate_frames=sum(bool(f["candidates"]) for f in frames),
                   candidates=len(candidates), by_label=labels,
                   boxes_with_retained_depth=sum(c["depth"] is not None and c["depth"]["retained_px"] > 0
                                                 for c in candidates))
    return dict(scope=scope, execution_authorized=False, physical_result_verified=False,
                facts={}, model_sha256=MODEL_SHA, frames=frames, summary=summary, **metadata)


def adapt_household(report_path, *, report_sha256=None):
    """Separate development media. No claim that these are one capture or from M3."""
    rows, key = _report(report_path, "unlabelled_development_replay", report_sha256)
    frames = []
    for index, row in enumerate(rows):
        frame = _decode_frame(Path(report_path).parent, index, row)
        frame.update(frame_id=frame["image_sha256"], frame_seq=None, group=None,
                     stamp_color_s=None, gif_frame=row["gif_frame"])
        for candidate in frame["candidates"]:
            candidate["gaps"].extend(["capture_time", "depth"])
        frames.append(frame)
    return _summary("archived_household_candidates", frames, report_sha256=key,
                    original_media_verified=False, dataset=None, variant=None)


def _plane(data, frame, dtype):
    with Image.open(BytesIO(data)) as im:
        pixels = np.asarray(im)
        _require(im.format == "PNG" and pixels.shape == (frame["height"], frame["width"])
                 and pixels.dtype == dtype, "mismatched depth grid or encoding")
        return pixels


def _depth(frame, members):
    depth = _plane(members["depth"], frame, np.uint16)
    source = _plane(members["depth_source"], frame, np.uint8)
    mask = _plane(members["body_mask"], frame, np.uint8)
    dynamic = (_plane(members["dynamic"], frame, np.uint8) if "dynamic" in members
               else np.zeros_like(mask))
    _require(np.isin(mask, [0, 255]).all() and np.isin(dynamic, [0, 255]).all()
             and (source <= 4).all() and np.array_equal(source == 0, depth == 0)
             and ((depth == 0) | ((depth >= 350) & (depth <= 4500))).all(),
             "invalid source, mask or depth")
    excluded = (mask != 0) | (dynamic != 0)
    for candidate in frame["candidates"]:
        x, y, right, bottom = candidate["bbox_xyxy"]
        box = np.s_[y:bottom, x:right]
        z, provenance = depth[box], source[box]
        # Only retained ToF in the common range. TSDF and local fills are counted separately.
        valid = (provenance == 1) & ~excluded[box] & (z >= 350) & (z <= 3000)
        quantiles = (np.percentile(z[valid], [5, 50, 95]) / 1000).tolist() if valid.any() else None
        candidate["depth"] = dict(scope="bbox_optical_axis_z", retained_px=int(valid.sum()),
                                  excluded_px=int(excluded[box].sum()), z_m_p05_median_p95=quantiles,
                                  source_counts=np.bincount(provenance.ravel(), minlength=5).tolist())
        candidate["gaps"].extend(["depth_exposure_time", "registered_instance_mask"])
        if not valid.any():
            candidate["gaps"].append("no_retained_depth_in_range")


def adapt_m3(dataset_root, report_path, *, archive=None, archive_sha256=None, report_sha256=None):
    """Join a Replica export to cached semantic results. Optional release pinning checks bytes."""
    root = Path(dataset_root)
    rows, report_key = _report(report_path, "unlabelled_m3_screen", report_sha256)
    _require((archive is None) == (archive_sha256 is None), "pass archive and digest together")
    if archive is None:
        return _join(root, report_path, rows, report_key, lambda name: (root / name).read_bytes(), None)
    data = Path(archive).read_bytes()
    _require(_sha(data) == archive_sha256, "wrong archive digest")
    with ZipFile(BytesIO(data)) as package:
        def read(name):
            raw = (root / name).read_bytes()
            _require(package.read(root.name + "/" + name) == raw, "archive member changed")
            return raw
        return _join(root, report_path, rows, report_key, read, archive_sha256)


def _join(root, report_path, rows, report_key, read, archive_key):
    raw = read("manifest.json")
    m = _read(raw)
    n = len(rows)
    _require(m["dataset"] == root.name and _id(m["variant"]) and type(m["frame_count"]) is int
             and m["frame_count"] == len(m["frames"]) == m["autonomous_frames"] == n
             and m["manual_left_frames"] == 0 and all(m["files"][k] == v for k, v in _PLANES.items())
             and _id(m["alignment"]["camera_frame"]) and _id(m["alignment"]["trajectory_epoch"])
             and m["files"]["poses_tum"] == "traj_tum.txt",
             "unexpected sequence or frame membership")
    stamps = np.loadtxt(BytesIO(read("traj_tum.txt")), usecols=(0,), ndmin=1)
    _require(stamps.shape == (n,) and np.isfinite(stamps).all(), "invalid trajectory timestamps")
    spec = m["depth"]
    _require(spec["type"] == "uint16" and spec["range_mm"] == [350, 4500] and spec["invalid_value"] == 0
             and spec["distance_model"] == "optical_axis_z" and spec["png_depth_scale"] == 1000
             and spec["source_labels"]["1"] == "retained ToF measurement", "unexpected depth contract")
    transient = _read(read("quality/transient_regions_320x240.json"))
    _require(isinstance(transient, dict) and transient.keys() <= {str(i) for i in range(n)},
             "unlinked transient mask")
    frames, last_stamp, ids = [], 0, set()
    for i, (observation, row) in enumerate(zip(m["frames"], rows)):
        frame_id, stamp = observation["record_id"], observation["stamp_color_s"]
        _require(type(observation["index"]) is int and observation["index"] == i and _id(frame_id)
                 and frame_id.endswith(f"/{i:06d}") and frame_id not in ids and _id(observation["group"])
                 and type(stamp) in (int, float) and math.isfinite(stamp) and stamp > last_stamp
                 and abs(stamp - stamps[i]) <= 1e-6,
                 "invalid record, group or observation order")
        last_stamp = stamp
        ids.add(frame_id)
        rgb = read(_PLANES["rgb"] % i)
        _require(row["source"] == f"M3/frame{i:06d}.jpg" and row["gif_frame"] is None
                 and row["source_sha256"] == _sha(rgb), "mismatched source frame")
        frame = _decode_frame(Path(report_path).parent, i, row, rgb)
        frame.update(frame_id=frame_id, frame_seq=i, group=observation["group"], stamp_color_s=stamp,
                     depth_stamp_s=None)
        if frame["candidates"]:
            members = {k: read(v % i) for k, v in _PLANES.items() if k != "rgb"}
            if str(i) in transient:
                members["dynamic"] = read(f"quality/excluded/{i:06d}.png")
            frame["plane_sha256"] = {k: _sha(v) for k, v in members.items()}
            _depth(frame, members)
        frames.append(frame)
    return _summary("archived_m3_candidates", frames, report_sha256=report_key, archive_sha256=archive_key,
                    manifest_sha256=_sha(raw), dataset=m["dataset"], variant=m["variant"],
                    camera_frame=m["alignment"]["camera_frame"], trajectory_epoch=m["alignment"]["trajectory_epoch"],
                    registered_depth_verified=False, retained_range_m=[0.35, 3.0])
