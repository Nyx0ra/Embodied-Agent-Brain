"""Offline adaptive next-look comparisons. No navigation or online services."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scene_memory.active_reinspection import Option, Reading, feedback, recommend
from scene_memory.local_recheck import tile
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.occlusion_review import review_neighbours
from scene_memory.recognition_utility import View, WIDTHS_MM
from scene_memory.tabletop_semantics import TabletopDetector, _decode, _select_class, MODEL_SHA
from scene_memory.target_visibility import project
from scene_memory.window_consensus import observation, shifted
from scripts.audit_619_full_scene import read_package
from scripts.evaluate_619_recognition_history import save
from scripts.replay_619_v5 import offline, check
from scripts.review_619_occlusion import depth, weighted_support


BOWL = "2329031e831c4268aff5eab1a55d833a46e953e1065c6c147cc8d3516127c03a"


def read_scene(root, package):
    members = read_package(package)
    meta = json.loads(members["results/frames.json"])
    files = {}
    for name, digest in [
            ("traj.txt", "a496cc60e7d563fae7579fb742aa255d13163c5ffe31dad6642ada503673b6ce"),
            ("manifest.json", "540e9588f6e98b19da21eeda7ad78918e80fe59fb3d8b15a79ae45bb53ed7e22")]:
        files[name] = sha256((root/name).read_bytes()).hexdigest()
        check(files[name] == digest, "D3 version mismatch")
    poses = np.loadtxt(root/"traj.txt").reshape(-1, 4, 4)
    k = meta["intrinsics"]
    manifest = json.loads((root/"manifest.json").read_bytes())
    intr = np.array(manifest["camera"]["K_undistorted"])
    frames = meta["frames"]
    check(np.array_equal(intr, [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
          and (k["image_width"], k["image_height"], k["png_depth_scale"]) == (1280, 960, 1000)
          and len(poses) == len(frames) == 483
          and all(f["frame"] == i for i, f in enumerate(frames))
          and np.array_equal(poses[:, :3, 3], [f["center_m"] for f in frames]), "camera mismatch")
    fusion, held = [{f["frame"] for f in frames if f["role"] == role} for role in ("fusion", "holdout")]
    check(len(fusion) == 414 and len(held) == 69 and not fusion & held, "invalid split")
    cloud = members["results/semantic_cloud.ply"]
    points = np.frombuffer(cloud.split(b"end_header\n", 1)[1], dtype=[
        ("xyz", "<f8", 3), ("rgb", "u1", 3), ("id", "<u2"), ("class", "<u2"),
        ("source", "u1"), ("quality", "u1")])
    graph = json.loads(members["results/scene_graph.json"])
    chairs = [g["id"] for g in graph if g["object_tag"] in ("chair", "office chair")]
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as evidence:
        check(np.array_equal(points["id"], evidence["object_id"]) and
              np.array_equal(points["source"], evidence["source"]), "point order")
        uvf = evidence["uv_frame"].astype(int)
    ids = np.flatnonzero(np.isin(points["id"], chairs) & (points["source"] == 4)
                         & ((points["quality"] & 7) == 1))
    check((uvf[ids] >= 0).all() and (uvf[ids] < [1280, 960, 483]).all()
          and set(uvf[ids, 2]) <= fusion, "source leak")
    for f in sorted(set(uvf[ids, 2])):
        ix = ids[uvf[ids, 2] == f]
        u, v = uvf[ix, :2].T
        z, mask = depth(root, f, files)
        with Image.open(BytesIO(rgb(root, f, files))) as image:
            check(np.array_equal(np.asarray(image)[v, u], points["rgb"][ix]), "source RGB")
        rays = np.linalg.inv(intr) @ np.vstack((u, v, np.ones(len(ix))))
        world = (poses[f, :3, :3] @ rays * z[v, u]).T + poses[f, :3, 3]
        check((z[v, u] > 0).all() and not mask[v, u].any()
              and np.max(np.abs(world-points["xyz"][ix])) < 1e-8, "source depth")
    for target in sorted(set(points["id"][ids].tolist())):
        ix = ids[points["id"][ids] == target]
        index = ProjectedCoverage("chair-review", sha256(cloud).hexdigest(), target,
                                  "fusion-source4", frozenset(ix.tolist()))
        yield index, points["xyz"][ix], uvf[ix, 2], poses, k, fusion, held, files


def rgb(root, f, files):
    name = f"results/frame{f:06}.jpg"
    raw = (root/name).read_bytes()
    digest = sha256(raw).hexdigest()
    check(files.setdefault(name, digest) == digest, "changed image")
    return raw


def forecast(root, index, xyz, sources, poses, k, fusion, held, files):
    """Forecast without opening any held frame pixels."""
    projections = {i: project((xyz-p[:3, 3]) @ p[:3, :3], k) for i, p in enumerate(poses)}
    cache = {}
    options = []
    for i in sorted(held):
        p = projections[i]
        visible = p.in_frame & (p.distance >= .4) & (p.distance <= 4.)
        if visible.sum() < 3:
            continue
        distances = np.linalg.norm(poses[:, :3, 3]-poses[i, :3, 3], axis=1)
        refs = sorted(f for f in fusion if distances[f] <= .5 and projections[f].in_frame.any())
        for f in refs:
            if f not in cache:
                cache[f] = projections[f].depth_states(*depth(root, f, files), .055)
        states = np.asarray([cache[f] for f in refs], dtype=str).reshape(-1, len(xyz))
        review = review_neighbours(states, refs, sources, i, fusion)
        support = review.supported
        # Require repeated nearer returns. Missing returns do not vote for blockage.
        total = review.nearer + review.matches + review.farther
        risk = np.divide(review.nearer, total, out=np.zeros(len(xyz)),
                         where=visible & (review.nearer >= 3))
        measurements = [(f, projections[f], cache[f], distances[f]) for f in refs]
        prior = weighted_support(p, visible & support, measurements, sources, .12)
        pixels = np.zeros((len(xyz), len(WIDTHS_MM)))
        for j, mm in enumerate(WIDTHS_MM):
            hit = visible & p.sampled(mm/1000, 1e-6)
            pixels[hit, j] = p.fx * (mm/1000) / p.z[hit] * .5
        context = visible & (p.uv >= [128, 96]).all(1) & (p.uv < [1152, 864]).all(1)
        bearing = poses[i, :3, 3] - xyz.mean(0)
        yaw = float(np.degrees(np.arctan2(poses[i, 1, 2], poses[i, 0, 2])))
        options.append(Option(i, View(index, yaw, visible, pixels), prior,
                              bearing/np.linalg.norm(bearing), float(context.mean()), risk))
    return options, projections


def detect(detector, patch, dest, local_uv):
    digest = sha256(patch).hexdigest()
    path = dest/digest
    with Image.open(BytesIO(patch)) as im:
        size = im.size
    if not path.exists():
        detector.inspect(patch, raw_dir=path)
    rows = []
    for name in ("original", "reflected"):
        with np.load(path/(name+".npz"), allow_pickle=False) as result:
            rows.append(_decode(result["logits"], result["pred_boxes"], size, name == "reflected"))
    # Keep competing classes and all chairs covering half of the task samples.
    # Neither current depth nor comparison labels enter this filter.
    def relevant(row):
        _, category, (x, y, r, d) = row
        inside = ((local_uv >= [x, y]) & (local_uv < [r, d])).all(1)
        return category != 56 or 2 * inside.sum() >= len(local_uv)

    scoped = [[row for row in direction if relevant(row)] for direction in rows]
    return [dict(_select_class(pool, "chair", size, 56), image_sha256=digest,
                 width=size[0], height=size[1]) for pool in (rows, scoped)]


def windows(uv):
    """Projected task region independent of the held image, with room around sparse points."""
    left, top = uv.min(0)
    right, bottom = uv.max(0)
    cx, cy = (left+right)/2, (top+bottom)/2

    def centred(w, h):
        w, h = min(1280, round(w)), min(960, round(h))
        x, y = min(1280-w, max(0, round(cx-w/2))), min(960-h, max(0, round(cy-h/2)))
        return x, y, x+w, y+h

    w, h = max(right-left, (bottom-top)*.6, 24), max(bottom-top, 24)
    region = centred(w, h)
    rect = centred(max(480, 2.4*w), max(360, 2.4*h))
    return region, list(dict.fromkeys([rect, shifted(rect, (1280, 960), scale=1.1)]))


def expose(root, option, p, files, detector, dest, *, wide_context=False):
    data = rgb(root, option.frame, files)
    region, crops = windows(p.uv[option.view.visible])
    votes = []
    for rect in crops:
        if wide_context and votes and votes[0]["reason"] == "insufficient_context":
            rect = shifted(crops[0], (1280, 960), scale=1.5)
        full, visual = detect(detector, tile(data, rect), dest, p.uv[option.view.visible]-rect[:2])
        vote = observation(rect, visual, region)
        vote["ungated"] = observation(rect, full, region)
        if any(v["digest"] == vote["digest"] for v in votes):
            continue
        votes.append(vote)
        if feedback(votes) in ("verify_identity", "clarify_target"):
            break
    states = p.depth_states(*depth(root, option.frame, files), .055)
    states[~option.view.visible] = "outside"
    return Reading(option, tuple(votes), tuple(states.tolist()))


def replay(options, read, start, policy, budget):
    """Only read() knows held depth and detections, and only returns the chosen frame."""
    path, decisions = [], []
    frame = start
    while frame is not None:
        sample = read(frame)
        check(sample.option.frame == frame, "wrong observation")
        path.append(sample)
        advice = recommend(options, path, policy=policy, budget=budget)
        decisions.append(advice)
        frame = advice["frame"]
    matched = np.asarray([r.depth for r in path]) == "matched"
    return dict(path=[r.option.frame for r in path], decisions=decisions,
                crops=sum(len(r.votes) for r in path), matched=int(matched.any(0).sum()),
                lead=advice["next"] == "verify_identity", end=advice["next"])


def audit(reading, p):
    o = reading.option
    matched = np.asarray(reading.depth) == "matched"
    boxes = reading.votes[-1]["boxes"]
    supported = matched.copy()
    for x, y, r, d in boxes:
        supported &= ((p.uv >= [x, y]) & (p.uv < [r, d])).all(1)
    return dict(visible=o.view.visible.tolist(), pixels=o.view.pixels.tolist(), prior=o.support.tolist(),
                bearing=o.bearing.tolist(), foreground=o.foreground.tolist(), yaw=o.view.yaw,
                context=o.context, votes=reading.votes,
                projected=p.uv[o.view.visible].tolist(), depth=reading.depth,
                matched=int(matched.sum()), supported=int(supported.sum()) if boxes else None)


def compare(options, observations, projections):
    evidence = {f: audit(r, projections[f]) for f, r in observations.items()}
    trials = []
    for start in observations:
        for budget in (2, 3):
            for policy in ("detail", "fixed", "coverage", "adaptive", "context_only", "risk_only", "guarded"):
                row = replay(options, observations.__getitem__, start, policy, budget)
                final = evidence[row["path"][-1]]
                trials.append(dict(start=start, budget=budget, policy=policy, **row,
                                   supported=row["lead"] and final["supported"] >= 3))
    return dict(evidence=evidence, trials=trials)


def bowls(root, *, offset=0):
    # Same pre-existing, prefix-conditioned local windows. A different group is
    # never a next exposure, even if its timestamp is closer.
    raw = (root/"2026-12-13_619_window_consensus/comparison.json").read_bytes()
    check(sha256(raw).hexdigest() == BOWL, "wrong bowl replay")
    traces = []
    for group, rows in json.loads(raw)["groups"].items():
        last_failed = False
        for i, row in enumerate(rows):
            later = rows[i+1] if i+1 < len(rows) else None
            if later:
                check(later["seconds"] > row["seconds"], "time order")
            available = later is not None and later["seconds"]-row["seconds"] <= 1.
            recent = last_failed and row["seconds"]-rows[i-1]["seconds"] <= 1.
            if "readings" in row:
                first = row["readings"][offset][0]
                prefix = [dict(first, rect=tuple(first["rect"]))]
                nominal = feedback(prefix, extra_crop=True)
                guarded = feedback(prefix, extra_crop=True, recent_failure=recent)
            else:
                nominal = guarded = "verify_identity"
            last_failed = nominal not in ("verify_identity", "clarify_target")
            for policy in ("stop", "crop", "advance", "adaptive", "guarded"):
                need = guarded if policy == "guarded" else nominal
                action = "stop"
                if policy != "stop" and need not in ("verify_identity", "clarify_target"):
                    if policy == "crop" or (policy in ("adaptive", "guarded")
                                            and need == "inspect_same_image"):
                        action = "crop"
                    elif available:
                        action = "advance"
                    else:
                        action = "unavailable"
                # Only now read the frozen scores. One full image and up to three
                # crops, or two full images with one crop each. Same cap of four.
                chosen = later if action == "advance" else row
                method = "proposal" if action == "crop" else "one"
                result = chosen["perturbations"][offset][method] if "readings" in chosen else None
                outcome = result["outcome"] if result else chosen["retained"]
                calls = 1 + (result["calls"] if result else 0) + 2 * (action == "advance")
                check(calls <= 4, "inference budget")
                traces.append(dict(group=group, start=row["index"], end=chosen["index"],
                                   policy=policy, need=need, action=action, calls=calls,
                                   eligible=available, recent=recent, outcome=outcome))
    return traces


def bowl_stress(root):
    """Hold the same offset across the previous reading, start and next exposure."""
    return dict(bowl=bowls(root), shifts={
        key: bowls(root, offset=i) for i, key in enumerate(("right", "left", "down", "up"), 1)})


def collect(args):
    config = (args.model.parent/"config.json").read_bytes()
    check(json.loads(config)["id2label"]["56"] == "chair", "class map drift")
    detector = TabletopDetector(args.model)
    dest = args.out/"raw"
    dest.mkdir(exist_ok=False, parents=True)
    results = dict(wide_context=args.wide_context, model=MODEL_SHA, config=sha256(config).hexdigest(), targets={},
                   bowl_input=BOWL, **bowl_stress(Path("artifacts")))
    for scene in read_scene(args.rgbd, args.package):
        index, _, sources, *_, files = scene
        options, projections = forecast(args.rgbd, *scene)
        observations = {}
        for option in options:
            f = option.frame
            observations[f] = expose(args.rgbd, option, projections[f], files, detector, dest,
                                     wide_context=args.wide_context)
        results["targets"][index.surface] = dict(
            ids=sorted(index.universe), sources=sources.tolist(), graph=index.graph,
            **compare(options, observations, projections))
    save(args.out/"comparison.json", dict(results, files=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(
        "artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wide-context", action="store_true",
                        help="Use a 1.5x instead of 1.1x second window only for insufficient context")
    sys.addaudithook(offline)
    collect(parser.parse_args())
