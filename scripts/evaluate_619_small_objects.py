"""Check two extra COCO channels offline. Never extend the Agent vocabulary."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA, _decode
from scene_memory.target_visibility import overlap, project
from scripts.audit_619_chen_views import digest
from scripts.audit_619_full_scene import read_package
from scripts.evaluate_619_target_visibility import inputs
from scripts.replay_619_v5 import check, offline


# Approximate visible rectangles from direct inspection before looking at logits.
# No assertion of identity between frames or association with a map node.
REFERENCE = {
    24: {"keyboard": [550, 334, 774, 373]},
    80: {"keyboard": [630, 332, 854, 374], "mouse": [40, 178, 105, 197]},
    87: {"mouse": [692, 173, 754, 192]},
    94: {"mouse": [1177, 176, 1267, 204]},
    409: {"mouse": [745, 172, 785, 191]},
    416: {"mouse": [355, 175, 404, 197]},
}


def score(rows, category, box, depth, k):
    x, y, r, b = box
    u, v = (r-x)//4, (b-y)//4
    patch = depth[y+v:b-v, x+u:r-u]
    yy, xx = np.nonzero(np.isfinite(patch) & (patch > 0))
    ranges = patch[yy, xx] * np.sqrt(1 + ((xx+x+u-k["cx"])/k["fx"])**2
                                        + ((yy+y+v-k["cy"])/k["fy"])**2)
    hits = [[dict(box=rect, score=prob, iou=overlap(rect, box)) for prob, label, rect in row
             if label == category] for row in rows]
    return dict(roi=box, input_size=[(r-x)/2, (b-y)*2/3], valid_fraction=len(ranges)/patch.size,
                centre_patch_range_m=np.percentile(ranges, [10, 50, 90]).tolist() if len(ranges) else None,
                proposals=hits, both=all(any(p["iou"] >= .5 and p["score"] >= .45 for p in view)
                                        for view in hits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(
        "artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(offline)
    config = args.model.with_name("config.json").read_bytes()
    check(digest(config) == "2146837ddc24e4ab5e7c39d96ffe986d1d9048fdd4d02b37a0af5b59b17821c1", "labels")
    labels = json.loads(config)["label2id"]
    detector = TabletopDetector(args.model)
    members = read_package(args.package)
    _, _, k, d3 = inputs(args.rgbd, members)
    poses = np.loadtxt(args.rgbd/"traj.txt").reshape(-1, 4, 4)
    graph = {n["id"]: n for n in json.loads(members["results/scene_graph.json"])}
    centre = np.array(graph[48]["bbox_center"])
    frames = {}
    args.out.mkdir(parents=True, exist_ok=False)
    for frame in json.loads(members["results/frames.json"])["frames"]:
        i = frame["frame"]
        if frame["role"] != "holdout":
            continue
        p = project((centre[None, :]-poses[i, :3, 3]) @ poses[i, :3, :3], k)
        if not p.in_frame[0] and i not in REFERENCE:
            continue
        def read(name, ext):
            file = f"results/{name}{i:06}.{ext}"
            raw = (args.rgbd/file).read_bytes()
            check(digest(raw) == d3["files"][file], "frame changed")
            return raw

        depth = np.asarray(Image.open(BytesIO(read("depth", "png"))))/1000
        mask = np.asarray(Image.open(BytesIO(read("mask", "png")))) != 0
        depth[(depth > 5.46) | mask] = np.nan
        raw = read("frame", "jpg")
        folder = args.out/f"{i:06}"
        detector.inspect(raw, raw_dir=folder)
        rows = []
        for view in ("original", "reflected"):
            with np.load(folder/(view+".npz"), allow_pickle=False) as a:
                rows.append(_decode(a["logits"], a["pred_boxes"], (1280, 960), view == "reflected"))
        frames[i] = dict(image_sha256=digest(raw), keyboard_centre=p.uv[0].tolist() if p.in_frame[0] else None,
                         keyboard_range_m=float(p.distance[0]), depth_state=p.depth_states(depth, mask, .055)[0],
                         references={name: score(rows, labels[name], box, depth, k)
                                     for name, box in REFERENCE.get(i, {}).items()})
    with (args.out/"objects.json").open("x", encoding="utf8") as out:
        json.dump(dict(frames=frames, model=MODEL_SHA, config=digest(config), scope="raw channels only"),
                  out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
