"""Frozen 619 inputs, repeated perturbations and one-image stopping comparisons."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import local

from PIL import Image

from scene_memory.local_recheck import Trace, Target, tile
from scene_memory.window_consensus import shifted, observation, decide, review_windows
from scripts.evaluate_619_local_recheck import Cache, retry_frames, SAMPLES, score, load_profile
from scripts.evaluate_619_recognition_history import REVIEW, frozen, verified, save
from scripts.replay_619_v5 import offline, check


PREVIOUS = "a934eda01df3fe12c380b7fd7c6b9f1d4984c935ce3f4d8f9262a66e9da7d06d"
CENTRES = [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]
SCALES = [1., 1.1, .9]
GROUPS = ("original", "additional", "retry")


def sources(root):
    prev = root/"2026-12-13_619_local_recheck"
    groups = frozen(prev/"recheck.json", PREVIOUS)["groups"]
    inputs = {("retry", n): b for n, _, b, _, _ in retry_frames(root)}
    for group, path, name, digest in [
            ("original", root/"2026-12-13_619_liu/review", "report.json", REVIEW),
            ("additional", prev/"samples", "samples.json", SAMPLES)]:
        rows = frozen(path/name, digest)
        for s in rows["samples"] if group == "original" else rows:
            inputs[group, s["index"]] = verified(path/s["file"], s["png_sha256"])
    for group in GROUPS:
        for row in groups[group]:
            data = inputs[group, row["index"]]
            check(sha256(data).hexdigest() == row["image"], "source mismatch")
            yield group, row, data


def grid(rect, size):
    return [[shifted(shifted(rect, size, dx, dy), size, scale=s) for s in SCALES]
            for dx, dy in CENTRES]


def collect(root, dest, model, workers):
    # No labels enter the crop selection. Keep the previous cache read-only.
    old = root/"2026-12-13_619_local_recheck/raw"
    state = local()

    def one(item):
        group, row, data = item
        if not hasattr(state, "infer"):
            state.infer = Cache(dest/"raw", model)
            state.prev = Cache(old, None)
        base = row["methods"]["adaptive"]["rect"]
        if not base:
            return None
        with Image.open(BytesIO(data)) as im:
            slots = grid(base, im.size)
        hashes = {}
        for rect in dict.fromkeys(r for triple in slots for r in triple):
            sample = tile(data, rect)
            key = sha256(sample).hexdigest()
            infer = state.prev if (old/key/"result.json").exists() else state.infer
            result = infer(sample)
            hashes[rect] = result["image_sha256"]
        check(hashes[tuple(base)] == row["methods"]["adaptive"]["crop_image_sha256"], "base crop drift")
        return dict(group=group, index=row["index"], count=len(hashes), hashes=list(hashes.values()))

    dest.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, sources(root)))
    save(dest/"grid.json", rows)


def stress(root, dest, model):
    """Conditional stress subset: the old class-only baseline chose a disjoint box."""
    cache = Cache(dest/"stress", model)
    old = Cache(root/"2026-12-13_619_local_recheck/raw", None)
    rows = []
    for group, row, rgb in sources(root):
        blind = row["methods"]["peak2"]
        if blind["outcome"] != "elsewhere":
            continue
        with Image.open(BytesIO(rgb)) as im:
            rects = grid(blind["rect"], im.size)[0]
        for i, rect in enumerate(rects):
            (old if not i else cache)(tile(rgb, rect))
        rows.append([group, row["index"]])
    check(len(rows) == 12, "wrong challenge count")
    save(dest/"stress.json", rows)


def policy(votes, mode="consensus"):
    seen = []
    for v in votes:
        if any(s["digest"] == v["digest"] or s["rect"] == v["rect"] for s in seen):
            continue
        seen.append(v)
        if mode == "first":
            if v["kind"] == "unique":
                return dict(status="candidate", boxes=v["boxes"], calls=len(seen), reason="first")
            continue
        result = decide(seen, budget=len(votes), strict=mode == "strict", stop_empty=mode != "no_stop",
                        proposal_only=mode == "proposal")
        if result["next"] != "inspect_same_image":
            return result
    if mode == "first":
        return dict(status="unknown", calls=len(seen), boxes=[], reason="miss")
    return decide(seen, budget=len(seen), strict=mode == "strict", stop_empty=mode != "no_stop",
                  proposal_only=mode == "proposal")


def grade(result, reference):
    # Score spatial accuracy of leads separately. Do not change their original status.
    scored = score(dict(result, status="candidate") if result["status"] == "proposal" else result, reference)
    return dict(scored, status=result["status"])


def compare(row, size, readings):
    # One independently centred scale triplet per starting position. No search
    # for the best perturbation. Shift-only alternatives are nominal controls.
    centre, right, left, down, up = readings
    methods = {"one": policy(centre[:1], "first"), "first": policy(centre, "first"),
               "two": policy(centre[:2], "proposal"),
               "proposal": policy(centre, "proposal"), "strict": policy(centre, "strict"), "consensus": policy(centre),
               "no_stop": policy(centre, "no_stop"),
               "horizontal": policy([centre[0], right[0], left[0]]),
               "vertical": policy([centre[0], down[0], up[0]]),
               "diagonal": policy([centre[0], right[1], left[2]]),
               "five": policy(centre+[right[0], left[0]])}
    label = row["reference"]
    results = {k: grade(v, label) for k, v in methods.items()}
    check(results["one"]["outcome"] == row["methods"]["adaptive"]["outcome"], "baseline disagreement")
    shifted_results = []
    for triple in readings:
        shifts = {k: grade(policy(triple[:limit], mode), label) for k, mode, limit in
                  [("one", "first", 1), ("first", "first", 3), ("two", "proposal", 2),
                   ("proposal", "proposal", 3), ("consensus", "consensus", 3)]}
        shifted_results.append(shifts)
    return dict(methods=results, perturbations=shifted_results, readings=readings, size=size)


def summarize(rows):
    records = [r for r in rows if "methods" in r]
    out = dict(frames=len(rows), retained=len(rows)-len(records), methods={})
    for key in records[0]["methods"]:
        stats = Counter()
        for row in rows:
            if "methods" not in row:
                stats[row["retained"]] += 1
                continue
            r = row["methods"][key]
            stats["calls"] += r["calls"]
            stats[r["outcome"]] += 1
            old = row["methods"]["one"]["outcome"]
            stats["gained"] += r["outcome"] == "hit" and old != "hit"
            stats["lost"] += r["outcome"] != "hit" and old == "hit"
            if key in row["perturbations"][0]:
                values = [t[key]["outcome"] for t in row["perturbations"]]
                stats["mixed"] += len(set(values)) > 1
                stats["all_hit"] += all(v == "hit" for v in values)
                stats["no_hit"] += "hit" not in values
                seen = set()
                for trial, value in zip(row["readings"], values):
                    origin = trial[0]["rect"]
                    if origin not in seen and seen:
                        stats["offsets"] += 1
                        stats["flips"] += value != values[0]
                    seen.add(origin)
        out["methods"][key] = stats
    out["decisions"] = Counter(t["methods"]["consensus"]["next"] for t in records)
    out["reasons"] = Counter(t["methods"]["consensus"]["reason"] for t in records)
    out["work"] = Counter(t["methods"]["consensus"]["calls"] for t in records)
    out["proposal_next"] = Counter(t["methods"]["proposal"]["next"] for t in records)
    out["proposal_calls"] = Counter(t["methods"]["proposal"]["calls"] for t in records)
    return out


def lookahead(rows, method="consensus"):
    """Descriptive only. Use at most the next archived sample, never for routing."""
    comparisons = []
    for row, later in zip(rows, rows[1:]):
        if "methods" not in row or row["methods"][method]["next"] != "request_new_view":
            continue
        gap = later["seconds"]-row["seconds"]
        if not 0 < gap <= 1.:
            continue
        now = row["perturbations"]
        # Compare single local proposals, not stability labels across exposures.
        fresh = later["methods"]["one"]["outcome"] if "methods" in later else later["retained"]
        comparisons.append(dict(index=row["index"], later=later["index"], gap=gap,
                                current_right=now[1]["one"]["outcome"], next_sample=fresh,
                                any_current_shift=any(s["one"]["outcome"] == "hit" for s in now[1:])))
    return comparisons


def analyze(root, dest):
    caches = [Cache(path, None) for path in (dest/"raw", dest/"stress", root/"2026-12-13_619_local_recheck/raw")]
    profile = load_profile(root)

    def inspect(patch):
        key = sha256(patch).hexdigest()
        for cache in caches:
            if (cache.dest/key/"result.json").exists():
                return cache(patch)
        raise ValueError("incomplete inference cache")

    source = root/"2026-12-13_619_liu/review"
    stamps = frozen(source/"report.json", REVIEW)
    groups = {name: [] for name in GROUPS}
    challenge = []
    manifest = json.loads((dest/"grid.json").read_bytes())
    for (group, row, data), frozen_set in zip(sources(root), manifest, strict=True):
        n = row["index"]
        seconds = n/600 if group == "retry" else stamps["pts_by_index"][n]*float(Fraction(stamps["time_base"]))
        item = dict(index=n, seconds=seconds, image=row["image"])
        groups[group].append(item)
        base = row["methods"]["adaptive"]
        if not base["rect"]:
            check(frozen_set is None and base["reason"] == "retain_full", "unexpected early return")
            item.update(retained=base["outcome"])
            continue
        with Image.open(BytesIO(data)) as im:
            size = im.size
        region = tuple(row["region"])
        rect = tuple(base["rect"])
        trace = Trace(Target("reference-bowl", group, profile), seconds, row["image"], size, region)
        slots = grid(rect, size)
        inputs = {b: inspect(tile(data, b)) for b in dict.fromkeys(b for triple in slots for b in triple)}
        check(frozen_set == dict(group=group, index=n, count=len(inputs),
                                 hashes=[v["image_sha256"] for v in inputs.values()]), "grid drift")
        readings = [[observation(b, inputs[b], region) for b in triple] for triple in slots]
        item.update(compare(row, size, readings))
        for method in ("consensus", "proposal", "two"):
            actual = review_windows(trace, data, rect, inspect, proposal_only=method != "consensus",
                                    budget=2 if method == "two" else 3)
            check(all(actual[k] == item["methods"][method][k] for k in
                      ("status", "calls", "reason", "next", "boxes")), "prefix implementation drift")
        blind = row["methods"]["peak2"]
        if blind["outcome"] == "elsewhere":
            tests = [(b, inspect(tile(data, b))) for b in grid(blind["rect"], size)[0]]
            challenge.append(dict(group=group, index=n, **{
                name: score(policy([observation(b, v, target) for b, v in tests]), row["reference"])
                for name, target in [("blind", None), ("bound", region)]}))
    check([[t["group"], t["index"]] for t in challenge] ==
          json.loads((dest/"stress.json").read_bytes()), "stress drift")
    all_rows = sum(groups.values(), [])
    return dict(groups=groups, challenge=challenge,
                summary={g: summarize(rows) for g, rows in dict(groups, total=all_rows).items()},
                later_proposal={name: lookahead(rows, "proposal") for name, rows in groups.items()},
                later={name: lookahead(rows) for name, rows in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="only for a new inference directory")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--out", default="report.json")
    args = parser.parse_args()
    sys.addaudithook(offline)
    if args.model:
        collect(args.root, args.dest, args.model, args.workers)
        stress(args.root, args.dest, args.model)
    save(args.dest/args.out, analyze(args.root, args.dest))
