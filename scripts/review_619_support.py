"""Review old D3 geometry per view, independently of the Agent and its choices."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.structured_output import strict_json
from scene_memory.support_patch import CELL_M, INLIER_M, SEED, review_patch
from scripts.audit_619_hume_271 import UI, load
from scripts.replay_619_v5 import check


IDS = (297, 324, 169, 170, 174, 242, 271, 179)
SIGNS = np.array(list(product((-.5, .5), repeat=3)))
CALIBRATION = "e6a24b4d66e09f7e8a113974ba2eff24137cb20e694d9698f7993c15100325a6"
SOURCE = "cf4202c5fe5ad74d002b55486172010eae554889bb86400eec714d31929b110c"


def _crop(depth, mask, K, pose, center, size, limit_m, *, roi=None):
    # A projected box bounds the work, but only measured points within the 3D
    # box are reviewed. A return in the foreground is not evidence for the box.
    rot, origin = pose[:3, :3], pose[:3, 3]
    corners = (center + SIGNS * size - origin) @ rot @ K.T
    h, w = depth.shape
    x, y, r, b = 0, 0, w, h
    if roi is not None:
        x, y, r, b = roi
    elif corners[:, 2].min() > 0:
        uv = corners[:, :2] / corners[:, 2:3]
        x, y = np.maximum(0, np.floor(uv.min(0))).astype(int)
        r, b = np.minimum([w, h], np.ceil(uv.max(0)) + 1).astype(int)
    d = depth[y:b, x:r]
    v, u = np.where((mask[y:b, x:r] == 0) & (d > 0) & (d <= limit_m * 1000))
    rays = np.linalg.inv(K) @ np.vstack((u+x, v+y, np.ones(len(u))))
    world = (rot @ rays * (d[v, u] / 1000)).T + origin
    in_box = (abs(world - center) <= size / 2).all(axis=1)
    review = review_patch(world[in_box], floor_z_m=0.)
    for patch in review["patches"]:
        p = K @ rot.T @ (patch["centroid_m"] - origin)
        patch["projected_centroid_xy_px"] = (p[:2] / p[2]).tolist()
    return dict(roi_xyxy=[int(t) for t in (x, y, r, b)], valid_in_roi=len(v), **review)


def review(root, archive):
    files, audit = load(archive)
    meta = strict_json(files[UI + "scene/scene_metadata.json"])
    check(meta["scene_id"] == "D3-619_v1" and meta["unit"] == "metre" and meta["up_axis"] == "z"
          and meta["camera_frame"] == "OpenCV"
          and meta["coordinate_frame"] == "d3_619_slam_world_x_forward_y_left_z_up_m", "wrong D3 frame")
    nodes = {n["id"]: n for n in strict_json(files[UI + "scene/scene_graph.json"])}
    centers, sizes = [np.array([nodes[i][key] for i in IDS]) for key in ("bbox_center", "bbox_extent")]
    check(np.isfinite(centers).all() and np.isfinite(sizes).all() and (sizes > 0).all(), "invalid D3 boxes")
    hashes, combined = {}, sha256()

    def source(name):
        blob = (root / name).read_bytes()
        combined.update(blob)
        hashes[name] = sha256(blob).hexdigest()
        return blob

    manifest = strict_json(source("manifest.json"))
    poses = np.loadtxt(BytesIO(source("traj.txt"))).reshape(-1, 4, 4)
    config = source("replica_config.yaml")
    check(combined.hexdigest() == CALIBRATION and b"png_depth_scale: 1000.0" in config,
          "wrong D3 v1 manifest, calibration or trajectory")
    K = np.array(manifest["camera"]["K_undistorted"])
    check(len(poses) == len(manifest["frames"]) == 483 and np.isfinite(poses).all()
          and np.allclose(poses[:, 3], [0, 0, 0, 1])
          and np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3))
          and np.allclose(np.linalg.det(poses[:, :3, :3]), 1), "invalid OpenCV camera-to-world poses")
    cloud = source("../pointcloud/map.pcd")
    header, body = cloud.split(b"DATA binary\n", 1)
    check(b"FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F" in header
          and len(body) == 2613231 * 16, "unexpected D3 LiDAR map")
    xyz = np.frombuffer(body, dtype="<f4").reshape(-1, 4)[:, :3]
    results = {}
    for key, center, size in zip(IDS, centers, sizes):
        local = xyz[(abs(xyz - center) <= size / 2).all(axis=1)]
        results[key] = dict(center_m=center.tolist(), full_size_m=size.tolist(),
                            lidar_map=review_patch(local, floor_z_m=0.), views=[])
    by_frame, manual_control = {}, None
    limit = manifest["max_depth_m"]
    for f, pose in enumerate(poses):
        camera = (centers - pose[:3, 3]) @ pose[:3, :3]
        indices = []
        for j, (u, v, z) in enumerate(camera @ K.T):
            if 0 < z <= limit and 0 <= round(u/z) < 1280 and 0 <= round(v/z) < 960:
                indices.append(j)
        if not indices:
            continue
        record = manifest["frames"][f]
        check(record["index"] == f, "frame and pose index differ")
        with Image.open(BytesIO(source(f"results/frame{f:06}.jpg"))) as rgb:
            check(rgb.size == (1280, 960) and rgb.mode == "RGB", "wrong colour frame")
        d, mask = [np.asarray(Image.open(BytesIO(source(f"results/{k}{f:06}.png")))) for k in ("depth", "mask")]
        check(d.shape == mask.shape == (960, 1280) and d.dtype.kind in "ui"
              and ((mask == 0) | (mask == 255)).all(), "invalid depth or body mask")
        by_frame[f] = record
        for j in indices:
            row = _crop(d, mask, K, pose, centers[j], sizes[j], limit)
            results[IDS[j]]["views"].append(dict(frame=f, **row))
            if f == 225 and IDS[j] == 169:
                # The old hand-selected strip from check_619_anchor_views, kept
                # separate from automatic searches and from all frame counts.
                manual_control = dict(frame=f, box_id=169, **_crop(
                    d, mask, K, pose, centers[j], sizes[j], limit, roi=(640, 325, 721, 356)))
    check(combined.hexdigest() == SOURCE, "source set differs from original D3 v1")
    for row in results.values():
        views = row["views"]
        kinds = sorted({p["kind"] for v in views for p in v["patches"]})
        row["frames_by_kind"] = {k: [v["frame"] for v in views if any(
            p["kind"] == k for p in v["patches"])] for k in kinds}
        row["unknown_frames"] = [v["frame"] for v in views if not v["patches"]]
    return dict(scope="historical_box_local_geometry_only", audit=audit, source_sha256=SOURCE,
                files_sha256=hashes, frame_records=by_frame, objects=results, manual_control=manual_control,
                method=dict(seed=SEED, cell_m=CELL_M, inlier_m=INLIER_M, floor_z_m=0,
                            frame_selection="rounded projected box centre in image, 0 < camera Z <= 5.46 m",
                            coordinate_frame=meta["coordinate_frame"], roi="half-open xyxy"),
                limits=["Independent per-view measurements, separate accumulated LiDAR map. No gap filling.",
                        "Occupied grid footprints and angles are heuristic. Surface identity, load capacity, "
                        "clearance and present-day registration or bowl position are unverified.",
                        "Overlapping boxes can reuse the same pixels. No patch does not mean no surface."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = review(args.root, args.zip)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "report.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
