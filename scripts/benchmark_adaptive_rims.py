"""Paired replay of fixed and adaptive anchors on the same shelf-relative crops."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_rim_runs import PRIOR_SHA, _compare, _runs, _repeat, _strict
from scripts.benchmark_smooth_rims import EXTRA
from scripts.benchmark_temporal_rims import _replay_inputs
from scripts.replay_619_moving_shelf import FIRST, TAIL, _checked

SMOOTH_SHA = "50e9365e524c1ff035967ed6ac9b509fb095f1edbb36bf9363e4c2ff3c2d86c2"
NEARBY = (1416, 1419, 1463, 1465, 1491, 1522)
METHODS = ("after", "nearest", "adaptive")


def _evaluate(images, rows, times, windows, original, offsets, *, smooth_reference, **details):
    result = _compare(images, rows, times, windows, original, offsets,
                      smooth_reference=smooth_reference, **details)
    for limit, name in enumerate(METHODS[1:], 1):
        result[name] = temporal_rims(rows, times, images, windows, partial_runs=True,
                                     smooth_reference=smooth_reference, anchor_limit=limit)
    # Only the scorer sees the injected path and unaltered positions.
    result["errors"] = {}
    for name in METHODS:
        errors = {}
        for a in result[name]["attempts"]:
            if a["reason"] == "recovered":
                i = a["index"]
                delta = np.subtract(a["offset_xy_px"], original[i]["offset_xy_px"])
                errors[str(i)] = (delta-offsets[i]).tolist()
        result["errors"][name] = errors
    return result


def _start(inputs):
    global _inputs
    _inputs = inputs


def _window(key):
    if isinstance(key, list):
        return list(_repeat(_inputs, key, smooth=True, compare=_evaluate))
    return list(_runs(_inputs, synthetic=key is None, smooth=True, centres=(key,), compare=_evaluate))


def _motion(r, method):
    return r[method]["status"] == "motion_2d"


def _stats(rows):
    def errors(method):
        return {(i, j): max(map(abs, xy)) for i, r in enumerate(rows)
                for j, xy in r["errors"][method].items()}

    out = dict(n=len(rows))
    base = errors("after")
    for method in METHODS:
        values = errors(method)
        common = base.keys() & values.keys()
        out[method] = dict(states=Counter(r[method]["status"] for r in rows),
                           measurements=len(values), over_one=sum(e > 1 for e in values.values()),
                           worst=max(values.values(), default=None),
                           common=len(common), new_over=sum(e > 1 and base.get(k, 0) <= 1
                                                            for k, e in values.items()),
                           common_p95=[float(np.percentile([v[k] for k in common], 95))
                                       for v in (base, values)] if common else None,
                           gained=sum(_motion(r, method) and not _motion(r, "after") for r in rows),
                           lost=sum(_motion(r, "after") and not _motion(r, method) for r in rows))
    out["anchor_gain"] = sum(_motion(r, "adaptive") and not _motion(r, "nearest") for r in rows)
    out["anchor_loss"] = sum(_motion(r, "nearest") and not _motion(r, "adaptive") for r in rows)
    out["switched"] = sum([m["anchor"] for m in a["matches"]] != [b[0] for b in a["banks"]]
                          for r in rows for a in r["adaptive"]["attempts"]
                          if a.get("banks") and a["reason"] == "recovered")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ffmpeg-dir", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    base = args.base
    prior = json.loads(_checked(base.with_name(base.name+"_smooth_guard")/"report.json", SMOOTH_SHA))
    frozen = json.loads(_checked(base.with_name(base.name+"_temporal_final")/"report.json", PRIOR_SHA))
    inputs = _replay_inputs(base, args.ffmpeg_dir)
    ref, crops, rows, times, windows = inputs
    replay = {}
    for name, s in (("withdrawal", slice(None, TAIL[0]-FIRST)), ("tail", slice(TAIL[0]-FIRST, None))):
        replay[name] = temporal_rims(rows[s], times[s], crops[s], windows, partial_runs=True,
                                     smooth_reference=ref, anchor_limit=2)
    groups = dict(extra=EXTRA, video_masks=(1417, 1478, 1538), synthetic=(None,),
                  repeat=(frozen["varying_neighbors"],), nearby=NEARBY)
    args.out.mkdir(exist_ok=False, parents=True)
    summary = {}
    alerts = Counter()
    with ProcessPoolExecutor(4, initializer=_start, initargs=(inputs,)) as pool:
        tasks = {g: [pool.submit(_window, k) for k in keys] for g, keys in groups.items()}
        for g, jobs in tasks.items():
            cases = [r for job in jobs for r in job.result()]
            if g in prior:
                for old, r in zip(prior[g], cases, strict=True):
                    aligned = json.loads(json.dumps({k: r[k] for k in old if k not in
                                                     ("previous", "previous_errors")}, allow_nan=False))
                    if any(v != old[k] for k, v in aligned.items()):
                        raise ValueError("changed input or previous measurement")
                    r["old_status"] = old["previous"]["status"]
            with (args.out/(g+".json")).open("x", encoding="utf-8") as f:
                json.dump(cases, f, allow_nan=False)
            strict = _strict(cases) if g != "repeat" else [r for r in cases if r["height"]
                                                           and r["group"] == "slide"]
            summary[g] = dict(strict=_stats(strict), all_cases=_stats(cases))
            print(g, summary[g]["strict"], flush=True)
            for r in cases:
                a = r["adaptive"]
                if a["status"] == "consistent_2d" and (r["group"] != "still" or a["recovered"]):
                    alerts["consistent"] += 1
                if r["group"] == "still" and _motion(r, "adaptive"):
                    alerts["motion"] += 1
    with (args.out/"report.json").open("x", encoding="utf-8") as f:
        json.dump(dict(prior=SMOOTH_SHA, replay=replay, summary=summary, alerts=alerts),
                  f, indent=2, allow_nan=False)
    if alerts:
        raise SystemExit(f"inspect unexpected consistency or motion: {alerts}")


if __name__ == "__main__":
    main()
