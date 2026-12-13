"""Offline TUM single-frame replay with manual polygons and explicit limitations."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from core.stage_contracts import StageObject
from core.stage2_contracts import Stage2Manifest, Stage2Snapshot
from perception_io.stage1 import _image, atomic_save_snapshot


def _json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON value: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def replay_tum_sample_with_diagnostics(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    spec = Stage2Manifest.model_validate(_json(manifest_path))
    base = manifest_path.parent
    paths = {key: (base / getattr(spec, key)).resolve() for key in
             ("rgb_path", "depth_path", "mask_path", "annotations_path")}
    rgb = _image(paths["rgb_path"], "rgb")
    depth = _image(paths["depth_path"], "depth")
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be the 640x480 uint8 TUM color image")
    if depth.shape != (480, 640) or depth.dtype != np.uint16:
        raise ValueError("depth must be 640x480 uint16 TUM PNG")
    annotation = _json(paths["annotations_path"])
    if (annotation.get("annotation_source") != "human_polygon" or
            annotation.get("review_status") != "ai_authored_not_human_verified"):
        raise ValueError("annotation provenance/review status must identify AI-authored polygons")
    annotation_rgb = Path(annotation.get("rgb_path", ""))
    if not annotation_rgb.is_absolute():
        annotation_rgb = paths["annotations_path"].parent / annotation_rgb
    if annotation_rgb.resolve() != paths["rgb_path"]:
        raise ValueError("annotation rgb_path differs from manifest RGB")
    if not paths["mask_path"].is_file():
        raise FileNotFoundError(f"mask file missing: {paths['mask_path']}")
    try:
        with np.load(paths["mask_path"], allow_pickle=False) as cache:
            if set(cache.files) != {"masks", "class_ids"}:
                raise ValueError("manual mask cache must contain masks/class_ids only, no model scores")
            masks, classes = cache["masks"], cache["class_ids"]
    except (OSError, KeyError) as exc:
        raise ValueError(f"mask cache invalid: {exc}") from exc
    entries = annotation.get("objects")
    if not isinstance(entries, list):
        raise ValueError("annotation objects must be a list")
    count = len(entries)
    if masks.dtype != np.bool_ or masks.shape != (480, 640, count):
        raise ValueError("mask shape/dtype must be bool[480,640,N]")
    if classes.shape != (count,) or not np.issubdtype(classes.dtype, np.integer):
        raise ValueError("class_ids must be integer[N]")
    for i, entry in enumerate(entries):
        if entry.get("local_id") != i + 1 or entry.get("class_id") != int(classes[i]):
            raise ValueError("annotation local_id/class_id inconsistent with mask order")
        if not 1 <= int(classes[i]) <= 20:
            raise ValueError("manual class_id outside historical class mapping")
        polygon = np.asarray(entry.get("polygon_xy"), dtype=float)
        if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or
                not np.isfinite(polygon).all() or not np.equal(polygon, np.floor(polygon)).all() or
                np.any(polygon < 0) or np.any(polygon[:, 0] >= 640) or np.any(polygon[:, 1] >= 480)):
            raise ValueError("polygon must contain at least three finite integer image pixels")
        raster = Image.new("1", (640, 480))
        ImageDraw.Draw(raster).polygon([tuple(map(int, row)) for row in polygon], fill=1)
        if not np.array_equal(np.asarray(raster, dtype=bool), masks[:, :, i]):
            raise ValueError("polygon raster differs from cached mask")
        if not isinstance(entry.get("label"), str) or not entry["label"].strip():
            raise ValueError("manual label must be nonempty")
        for name in ("visible_scope", "uncertainty"):
            if not isinstance(entry.get(name), str) or not entry[name].strip():
                raise ValueError(f"annotation requires {name}")
    depth_m = depth.astype(np.float64) * spec.depth_scale_m
    valid = np.isfinite(depth_m) & (depth_m >= 0.3) & (depth_m <= 8.0)
    k = np.asarray(spec.K)
    evidence = [f"manifest:{manifest_path}", f"rgb:{paths['rgb_path']}",
                f"depth:{paths['depth_path']}", f"annotation:{paths['annotations_path']}",
                f"mask:{paths['mask_path']}", f"calibration:{spec.calibration_source}",
                "annotation-review:ai_authored_not_human_verified"]
    objects, diagnostics = [], []
    for i, entry in enumerate(entries):
        mask = masks[:, :, i]
        ys, xs = np.where(mask & valid)
        row = {"local_id": i + 1, "label": entry["label"], "mask_pixels": int(mask.sum()),
               "valid_depth_pixels": len(xs),
               "valid_depth_fraction": len(xs) / int(mask.sum()) if mask.any() else 0.0,
               "visible_scope": entry["visible_scope"], "uncertainty": entry["uncertainty"]}
        if len(xs):
            z = depth_m[ys, xs]
            points = np.column_stack(((xs - k[0, 2]) * z / k[0, 0],
                                      (ys - k[1, 2]) * z / k[1, 1], z))
            lo, hi = np.percentile(points, [1.0, 99.0], axis=0)
            obj = StageObject(object_id=f"{spec.session_id}/{spec.observation_id}/{i+1}",
                              label=entry["label"], bbox_center=((lo + hi) / 2).tolist(),
                              bbox_extent=(hi - lo).tolist(), evidence_refs=evidence)
            objects.append(obj)
            row.update(bbox_center=list(obj.bbox_center), bbox_extent=list(obj.bbox_extent),
                       depth_median_m=float(np.median(z)))
        diagnostics.append(row)
    status = "ok" if objects else ("no_valid_depth" if masks.any() else "empty")
    snapshot = Stage2Snapshot(
        schema_version="stage2.v1", dataset_id=spec.dataset_id, session_id=spec.session_id,
        map_version=spec.map_version, region_id=spec.region_id, observation_id=spec.observation_id,
        observed_at_ns=None, coordinate_frame="camera_optical", length_unit="m",
        source_kind="real_cached_mask", identity_scope="frame_local", status=status,
        calibration_id=spec.calibration_id, pose_source=None, objects=objects, time_basis="unknown",
        timestamp_source=spec.timestamp_source, calibration_status=spec.calibration_status,
        calibration_source=spec.calibration_source, annotation_source="human_polygon")
    return snapshot, diagnostics


def replay_tum_sample(manifest_path):
    return replay_tum_sample_with_diagnostics(manifest_path)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        snapshot = replay_tum_sample(args.manifest)
        atomic_save_snapshot(snapshot, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"TUM sample replay failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"TUM sample replay: {snapshot.status}; {len(snapshot.objects)} manual objects; unknown time; nominal K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
