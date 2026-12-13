"""Replay five public rendered RGB-D frames with AI-authored masks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from core.fusion_contracts import FusedSnapshot
from reconstruction.fusion import FusionEngine, Observation3D, backproject, validate_pose


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: str
    dataset_id: str
    session_id: str
    map_version: str
    region_id: str
    observation_id: str
    annotations_path: str
    camera_path: str
    trajectory_path: str
    depth_dir: str
    depth_scale_m: float
    camera_basis: str
    pose_convention: str
    rgb_depth_registered: bool
    registration_source: str
    calibration_id: str
    calibration_source: str
    pose_source: str
    timestamp_source: str
    source_kind: str
    annotation_source: str
    review_status: str
    frame_ids: list[str]

    @field_validator("dataset_id", "session_id", "map_version", "region_id", "observation_id",
                     "annotations_path", "camera_path", "trajectory_path", "depth_dir",
                     "registration_source", "calibration_id", "calibration_source", "pose_source", "timestamp_source")
    @classmethod
    def nonblank(cls, v):
        if not v.strip(): raise ValueError("manifest field is blank")
        return v

    @field_validator("schema_version")
    @classmethod
    def version(cls, v):
        if v != "fusion.input.v1": raise ValueError("wrong manifest version")
        return v


def _trajectory(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) % 5: raise ValueError("trajectory records incomplete")
    poses = {}
    for i in range(0, len(lines), 5):
        header = lines[i].split()
        if len(header) != 3 or int(header[0]) in poses: raise ValueError("trajectory header invalid")
        matrix = np.array([[float(v) for v in row.split()] for row in lines[i+1:i+5]])
        poses[int(header[0])] = validate_pose(matrix)
    return poses


def _histogram(rgb):
    bins = [np.histogram(rgb[:, channel], bins=8, range=(0,256))[0] for channel in range(3)]
    vec = np.concatenate(bins).astype(float)
    return vec / np.linalg.norm(vec)


def replay(manifest_path, mode, output_dir):
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    m = Manifest.model_validate(raw)
    if (m.camera_basis, m.pose_convention, m.depth_scale_m, m.rgb_depth_registered,
        m.source_kind, m.annotation_source, m.review_status) != (
        "OpenCV", "c2w", .001, True, "public_rendered_manual_mask", "ai_authored_polygon", "not_human_verified"):
        raise ValueError("source, coordinate or scale declaration invalid")
    if m.frame_ids != [f"{i:05d}" for i in range(5)]:
        raise ValueError("frame IDs must be fixed 00000..00004")
    ann = json.loads(Path(m.annotations_path).read_text(encoding="utf-8"))
    if ann.get("annotation_source") != m.annotation_source or ann.get("review_status") != m.review_status:
        raise ValueError("annotation provenance mismatch")
    frames = ann["frames"]
    if [f["frame_id"] for f in frames] != m.frame_ids: raise ValueError("annotation frame mismatch")
    cam = json.loads(Path(m.camera_path).read_text(encoding="utf-8"))
    intr = cam["intrinsic_matrix"]
    if len(intr) != 9: raise ValueError("invalid K")
    K = np.array([[intr[0], intr[3], intr[6]], [intr[1], intr[4], intr[7]], [intr[2], intr[5], intr[8]]], float)
    poses = _trajectory(m.trajectory_path)
    batches, refs = [], []
    valid_masks, valid_depth_objects = 0, 0
    for index, f in enumerate(frames):
        fid = f["frame_id"]
        rgb_path, mask_path = Path(f["rgb_path"]), Path(f["mask_path"])
        depth_path = Path(m.depth_dir) / f"{fid}.png"
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        depth = np.asarray(Image.open(depth_path))
        with np.load(mask_path, allow_pickle=False) as masks_file:
            if set(masks_file.files) != {"masks"}: raise ValueError("mask NPZ keys invalid")
            masks = masks_file["masks"]
        if rgb.shape != (cam["height"], cam["width"], 3) or depth.shape != rgb.shape[:2] or masks.shape != (*depth.shape, len(f["objects"])) or masks.dtype != bool:
            raise ValueError("RGB/depth/mask shape or binary encoding invalid")
        pose = poses.get(int(fid))
        if pose is None: raise ValueError("missing c2w pose")
        pose_ref = f"{Path(m.trajectory_path).resolve()}#frame={index}"
        refs.append(dict(observation_id=fid, frame_index=index, observed_at_ns=None,
                         rgb_ref=str(rgb_path.resolve()), depth_ref=str(depth_path.resolve()),
                         mask_ref=str(mask_path.resolve()), pose_ref=pose_ref))
        batch = []
        local_ids = set()
        for j, obj in enumerate(f["objects"]):
            lid = obj["local_id"]
            if lid in local_ids or type(lid) is not int: raise ValueError("duplicate/invalid local ID")
            local_ids.add(lid)
            if not masks[:,:,j].any(): raise ValueError("empty annotated mask")
            valid_masks += 1
            points = backproject(depth, masks[:,:,j], K, pose, m.depth_scale_m)
            if not len(points): continue
            valid_depth_objects += 1
            appearance = _histogram(rgb[masks[:,:,j]]) if mode == "geometry_rgb" else None
            batch.append(Observation3D(fid, lid, obj["label"], points, appearance,
                                       [str(rgb_path.resolve()), str(mask_path.resolve()), str(depth_path.resolve()), pose_ref], index))
        batches.append(batch)
    engine = FusionEngine(m.session_id, mode)
    tracks, assignments = engine.run(batches)
    objects, arrays = [], {}
    for track in tracks:
        points = np.stack(list(track.points.values()))
        lo, hi = np.quantile(points, [.01, .99], axis=0)
        objects.append(dict(object_id=track.object_id, label=track.label,
                            bbox_center=tuple((lo+hi)/2), bbox_extent=tuple(hi-lo),
                            evidence_refs=list(dict.fromkeys(track.evidence)),
                            support_observation_ids=track.support,
                            support_point_count=track.support_point_count,
                            voxel_count=len(track.points)))
        arrays[track.object_id.split("/")[-1]] = points
    status = "ok" if objects else "no_valid_depth" if valid_masks else "empty"
    snapshot = FusedSnapshot.model_validate(dict(schema_version="fusion.v1", dataset_id=m.dataset_id,
        session_id=m.session_id, map_version=m.map_version, region_id=m.region_id,
        observation_id=m.observation_id, observed_at_ns=None, time_basis="unknown",
        timestamp_source=m.timestamp_source, coordinate_frame="dataset_world", length_unit="m",
        source_kind=m.source_kind, identity_scope="session_local", status=status,
        calibration_id=m.calibration_id, calibration_source=m.calibration_source,
        pose_source=m.pose_source, calibration_status="dataset_reference",
        geometry_scope="observed_surface_only", feature_kind="rgb_histogram_v1" if mode == "geometry_rgb" else "none",
        association_mode=mode, voxel_size_m=engine.voxel_size, observations=refs, objects=objects))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/"fused_snapshot.json").write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
    (output/"assignments.json").write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    np.savez_compressed(output/"voxel_points.npz", **arrays)
    summary = dict(mode=mode, input_frames=len(frames), input_masks=valid_masks,
                   valid_depth_objects=valid_depth_objects, fused_objects=len(objects),
                   total_support_points=sum(o.support_point_count for o in snapshot.objects),
                   total_voxels=sum(o.voxel_count for o in snapshot.objects),
                   parameters=dict(voxel_size_m=.02, max_distance_m=.35, rgb_cosine_gate=.8,
                                   max_voxels_per_object=20000, max_objects=32, max_frames=128))
    (output/"replay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", required=True, choices=["none", "geometry", "geometry_rgb"])
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.manifest, args.mode, args.output_dir)))
    except (ValueError, ValidationError, OSError, KeyError, TypeError) as exc:
        print(f"replay input failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
