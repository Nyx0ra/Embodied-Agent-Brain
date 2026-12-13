"""Pre-exposure ranking and conservative review on the frozen D3 chair replay."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scene_memory.active_reinspection import Reading, recommend
from scene_memory.local_recheck import tile
from scene_memory.recognition_review import framing, inspect_regions, compare_boxes
from scene_memory.tabletop_semantics import TabletopDetector, _decode, _iou
from scene_memory.window_consensus import shifted, observation
from scripts.evaluate_619_active_reinspection import (
    read_scene, forecast, expose, rgb, audit, detect, windows,
)
from scripts.evaluate_619_recognition_history import save
from scripts.replay_619_v5 import offline, check


INPUT = "93bf1518d1b2f4144ab64d285eafcf990c4156b2cffd72fafea3ba26e7d1f70b"
# Post hoc visual probes on grey chair backs, strictly for scoring the stress panel.
CENTRES = {45: ((422, 270), (666, 203)), 437: ((856, 200), (1120, 215)),
           444: ((930, 209), (1175, 215))}


def decode(dest, vote):
    x, y, right, bottom = vote["rect"]
    results = []
    for name in ("original", "reflected"):
        with np.load(dest/vote["digest"]/(name+".npz"), allow_pickle=False) as z:
            local = _decode(z["logits"], z["pred_boxes"], (right-x, bottom-y), name == "reflected")
        results.append([(score, label, [u+x, v+y, r+x, d+y])
                        for score, label, (u, v, r, d) in local])
    return results


def candidates(reading, p, dest):
    rows = decode(dest, reading.votes[-1])
    review, boxes = inspect_regions(reading, p.uv[reading.option.view.visible], rows, 56)
    return replace(reading, review=review), dict(kind=review.kind, shared=sorted(review.shared), boxes=boxes)


def run(options, read, start, policy, budget, recheck):
    frame = start
    history, decisions = [], []
    while frame is not None:
        r = read(frame)
        check(r.option.frame == frame, "wrong exposure")
        history.append(r)
        decision = recommend(options, history, policy=policy, budget=budget, recheck=recheck)
        decisions.append(decision)
        frame = decision["frame"]
    # Final scoring never feeds back to the ranker.
    overlap = sorted(history[0].review.shared & history[-1].review.shared) if len(history) > 1 else []
    continuity = "unknown"
    if len(history) == 1:
        continuity = "single_exposure"
    elif (decision["next"] == "verify_identity"
          and all(h.review.kind in ("consistent", "extent_change") for h in history)
          and len({h.review.digest for h in history}) == len(history)):
        common = set.intersection(*(set(h.review.shared) for h in history))
        if len(common) >= 3 and 2 * len(common) >= min(len(h.review.shared) for h in history):
            continuity = "shared_location"
    return dict(continuity=continuity, policy=policy, budget=budget, recheck=recheck, path=[r.option.frame for r in history],
                decisions=decisions, end=decision["next"], overlap=overlap,
                lead=decision["next"] == "verify_identity",
                supported=decision["next"] == "verify_identity" and history[-1].review.kind == "consistent",
                calls=sum(len(r.votes) for r in history))


def omit_each_view(options, observations):
    """Drop one archived exposure from the pool, never from an ongoing trial."""
    controls = {}
    for removed in options:
        pool = [o for o in options if o is not removed]
        controls[removed.frame] = [
            run(pool, observations.__getitem__, start.frame, policy, 2, True)
            for start in pool for policy in ("fixed", "adaptive", "guarded", "recognition")]
    return controls


def probe(boxes, centres):
    """Select evaluation pairs only after inference, never for identity or ranking."""
    def pick(direction, which):
        def contains(box, pt):
            x, y, r, d = box
            return x <= pt[0] < r and y <= pt[1] < d
        pool = [b for b in direction if contains(b["box"], centres[which])
                and not contains(b["box"], centres[1-which])]
        return max(pool, key=lambda b: b["score"], default=None)

    pairs = {}
    a = pick(boxes[0], 0)
    for name, index in (("same", 0), ("adjacent", 1)):
        b = pick(boxes[1], index)
        if not a or not b:
            pairs[name] = None
            continue
        ids_a, ids_b = set(a["ids"]), set(b["ids"])
        kind = compare_boxes(a["box"], b["box"], ids_a, ids_b)
        pairs[name] = dict(a=a, b=b, iou=_iou(a["box"], b["box"]),
                           shared=len(ids_a & ids_b), kind=kind)
    return pairs


def perturb(root, files, reading, p, nominal, detector, dest):
    f = reading.option.frame
    data = rgb(root, f, files)
    vote = reading.votes[-1]
    base = vote["rect"]
    rects = [base, shifted(base, (1280, 960), scale=.95)]
    rects.extend(shifted(base, (1280, 960), dx, 0, .90) for dx in (-32, 0, 32))
    out, alternatives = [], []
    points = p.uv[reading.option.view.visible]
    region, _ = windows(points)
    for rect in dict.fromkeys(rects):
        raw = tile(data, rect)
        digest = sha256(raw).hexdigest()
        if rect == base:
            check(digest == vote["digest"], "wrong base window")
            report = nominal
            sample = reading
        else:
            _, visual = detect(detector, raw, dest, points-rect[:2])
            current = observation(rect, visual, region)
            prefix = reading.votes[:-1] + (current,)
            test = Reading(reading.option, prefix, reading.depth)
            sample, report = candidates(test, p, dest)
        alternatives.append(sample)
        out.append(dict(rect=rect, digest=digest, **report, vote=sample.votes[-1],
                        probes=probe(report["boxes"], CENTRES[f])))
    return out, alternatives


def main(args):
    data = (args.cache/"comparison.json").read_bytes()
    check(sha256(data).hexdigest() == INPUT, "frozen replay mismatch")
    frozen = json.loads(data)
    check(sha256((args.model.parent/"config.json").read_bytes()).hexdigest() == frozen["config"],
          "different class map")
    detector = TabletopDetector(args.model)
    args.out.mkdir(exist_ok=False, parents=True)
    result = dict(source=INPUT, model=frozen["model"], targets={}, perturbations={})
    alternatives = {}
    for scene in read_scene(args.rgbd, args.package):
        index, *_, files = scene
        original = frozen["targets"][str(index.surface)]
        check(index.graph == original["graph"] and sorted(index.universe) == original["ids"],
              "different point order")
        views, projections = forecast(args.rgbd, *scene)
        options = [replace(o, framing=framing(projections[o.frame].uv[o.view.visible], (1280, 960)))
                   for o in views]
        observations, evidence = {}, {}
        for o in options:
            f = o.frame
            p = projections[f]
            reading = expose(args.rgbd, o, p, files, None, args.cache/"raw", wide_context=True)
            check(json.loads(json.dumps(audit(reading, p))) == original["evidence"][str(f)],
                  "baseline or input drift")
            observations[f], report = candidates(reading, p, args.cache/"raw")
            evidence[f] = dict(report, framing=o.framing, digest=reading.votes[-1]["digest"])
            if index.surface == 79 and f in CENTRES:
                panel, choices = perturb(args.rgbd, files, observations[f], p, report,
                                         detector, args.out/"raw")
                result["perturbations"][f] = panel
                alternatives[f] = choices
        trials = [run(options, observations.__getitem__, f, policy, budget, recheck)
                  for f in observations for budget in (2, 3)
                  for policy in ("fixed", "adaptive", "guarded", "recognition")
                  for recheck in (False, True)]
        baseline = {(t["start"], t["budget"], t["policy"]): t for t in original["trials"]}
        for t in trials:
            if not t["recheck"] and t["policy"] != "recognition":
                old = baseline[t["path"][0], t["budget"], t["policy"]]
                check((t["path"], t["lead"], t["calls"]) == (old["path"], old["lead"], old["crops"]),
                      "changed control")
        if index.surface == 79:
            check(set(alternatives) == set(CENTRES) and all(len(v) == 5 for v in alternatives.values()),
                  "different perturbation panel")
            # Counterfactual outputs stay behind the same read boundary.
            stress = []
            for i in range(1, 5):
                changed = dict(observations)
                changed.update({f: panel[i] for f, panel in alternatives.items()})
                stress.append([run(options, changed.__getitem__, t["path"][0], t["policy"],
                                   t["budget"], t["recheck"]) for t in trials])
            result["stress"] = stress
        result["targets"][index.surface] = dict(
            evidence=evidence, trials=trials, omitted=omit_each_view(options, observations))
    check(files == frozen["files"], "changed D3 footage")
    save(args.out/"review.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(
        "artifacts/2026-12-13_619_full_scene/received/D3619_full_scene_20261212.zip"))
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/2026-12-13_619_active_reinspection/wide"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    sys.addaudithook(offline)
    main(parser.parse_args())
