"""Separate common, newly measured and withdrawn positions for each window."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.benchmark_adaptive_rims import METHODS, SMOOTH_SHA, _motion, _stats, _strict


def _profile(values):
    if not values:
        return dict(n=0)
    errors = np.max(np.abs(values), axis=1)
    return dict(n=len(values), signed_mean_xy=np.mean(values, axis=0).tolist(),
                p95=float(np.percentile(errors, 95)), worst=float(errors.max()),
                over_one=int(sum(errors > 1)))


def _detail(rows):
    data = _stats(rows)
    focus = [r for r in rows if r.get("old_status") == "motion_2d" and not _motion(r, "after")]
    data["prior_regressions"] = dict(n=len(focus), **{
        m: sum(_motion(r, m) for r in focus) for m in METHODS[1:]})
    common_old, common_new, added, dropped = [], [], [], []
    for r in rows:
        old, new = r["errors"]["after"], r["errors"]["adaptive"]
        for j in sorted(old.keys() | new.keys()):
            if j in old and j in new:
                common_old.append(old[j])
                common_new.append(new[j])
            elif j in new:
                added.append(new[j])
            else:
                dropped.append(old[j])
    data.update(common_old=_profile(common_old), common_new=_profile(common_new),
                added=_profile(added), dropped=_profile(dropped))
    return data


def summarize(folder):
    report = json.loads((folder/"report.json").read_bytes())
    if report["prior"] != SMOOTH_SHA:
        raise ValueError("unexpected comparison")
    groups = {}
    controls = defaultdict(Counter)
    for group, summary in report["summary"].items():
        rows = json.loads((folder/(group+".json")).read_bytes())
        if _stats(rows) != summary["all_cases"]:
            raise ValueError(f"mismatched {group}")
        for r in rows:
            controls[r["group"]][r["adaptive"]["status"]] += 1
        subset = (_strict(rows) if group != "repeat" else
                  [r for r in rows if r["height"] and r["group"] == "slide"])
        by_source = defaultdict(list)
        for r in subset:
            key = r["source"] if "source" in r else r["indices"][2]
            by_source[str(key)].append(r)
        groups[group] = dict(total=_detail(subset),
                             windows={k: _detail(v) for k, v in by_source.items()})
    return dict(groups=groups, controls=controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    with (args.folder/"windows.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["controls"])
