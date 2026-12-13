"""Retrospective RGB-D spot checks of the October map. No field target or station labels."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image

from core.structured_output import strict_json
from scripts.audit_619_hume_271 import UI
from scripts.replay_619_v5 import check

FRAMES = (225, 279, 379, 381)
# In order: manifest, c2w, Replica camera specification, then each frame's RGB, depth and mask.
SOURCE = "434edbfed88768334b11a14f7fb1b493a145368643a512c020fec56c48a29ab0"


def inspect_views(root, files, inventory):
    meta = strict_json(files[UI + "scene/scene_metadata.json"])
    check(meta["scene_id"] == "D3-619_v1" and meta["unit"] == "metre" and meta["up_axis"] == "z"
          and meta["camera_frame"] == "OpenCV"
          and meta["coordinate_frame"] == "d3_619_slam_world_x_forward_y_left_z_up_m", "wrong D3 frame")
    nodes = {r["id"]: r for r in strict_json(files[UI + "scene/scene_graph.json"])}
    ids = [r["anchor_id"] for r in inventory]
    centers = np.array([nodes[k]["bbox_center"] for k in ids])
    sizes = np.array([nodes[k]["bbox_extent"] for k in ids])
    check(np.isfinite(centers).all() and np.isfinite(sizes).all() and (sizes > 0).all(), "invalid box")
    names = ["manifest.json", "traj.txt", "replica_config.yaml"]
    names += [f"results/{key}{i:06d}.{ext}" for i in FRAMES
              for key, ext in (("frame", "jpg"), ("depth", "png"), ("mask", "png"))]
    blobs = {name: (root / name).read_bytes() for name in names}
    check(sha256(b"".join(blobs.values())).hexdigest() == SOURCE, "unmatched D3 pose, calibration or frame")
    manifest = strict_json(blobs["manifest.json"])
    poses = np.loadtxt(BytesIO(blobs["traj.txt"])).reshape(-1, 4, 4)
    K = np.array(manifest["camera"]["K_undistorted"])
    check(len(poses) == len(manifest["frames"]) and np.isfinite(poses).all()
          and b"png_depth_scale: 1000.0" in blobs["replica_config.yaml"], "wrong pose count or scale")
    results = []
    for f in FRAMES:
        pose = poses[f]
        check(manifest["frames"][f]["index"] == f and np.allclose(pose[3], [0, 0, 0, 1]), "mismatched pose")
        depth, mask = [np.asarray(Image.open(BytesIO(blobs[f"results/{key}{f:06d}.png"]))) for key in ("depth", "mask")]
        check(depth.shape == mask.shape == (960, 1280) and depth.dtype.kind in "ui", "invalid depth or mask")
        camera = (centers - pose[:3, 3]) @ np.linalg.inv(pose[:3, :3]).T
        pixels = camera @ K.T
        # An explicitly hand-selected strip on the visible seat, separate from the box-center probes.
        windows = [(None, (640, 325, 720, 355), None)] if f == 225 else []
        for k, (u, v, z) in zip(ids, pixels):
            if z > 0:
                x, y = round(u / z), round(v / z)
                if 0 <= x < 1280 and 0 <= y < 960:
                    windows.append((k, (max(0, x-10), max(0, y-10), min(1279, x+10), min(959, y+10)), float(z)))
        for k, (x0, y0, x1, y1), z in windows:
            region = np.s_[y0:y1+1, x0:x1+1]
            d = depth[region]
            y, x = np.where((mask[region] == 0) & (d > 0) & (d <= 1000 * manifest["max_depth_m"]))
            row = dict(frame=f, projected_center_id=k, expected_center_z_m=z, inclusive_roi=[x0, y0, x1, y1],
                       pixel_count=d.size, valid=len(x), in_boxes={}, world_z_quantiles_m=None)
            if len(x):
                values = d[y, x] / 1000
                rays = np.linalg.inv(K) @ np.vstack((x+x0, y+y0, np.ones(len(x))))
                world = (pose[:3, :3] @ rays * values + pose[:3, 3:]).T
                inside = (np.abs(world - centers[:, None]) <= sizes[:, None] / 2).all(axis=2).sum(axis=1)
                row.update(in_boxes={str(key): int(n) for key, n in zip(ids, inside) if n},
                           median_depth_m=float(np.median(values)), valid_y=[int(y.min()+y0), int(y.max()+y0)],
                           world_z_quantiles_m=np.quantile(world[:, 2], [.1, .5, .9]).tolist())
            results.append(row)
    return dict(source_sha256=SOURCE, names=names, scope="mapping_views_only", probes=results)
