"""Same-input comparison of the two optional upper-arc estimators."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.benchmark_rim_runs import PRIOR_SHA, _repeat, _runs, _strict
from scripts.benchmark_temporal_rims import _replay_inputs
from scripts.replay_619_moving_shelf import _checked

RUN_SHA = "b2f844bb6b494716a2f1883206cf0a335ff5c88b0c5e7bd225443d131adce292"
EXTRA = (1418, 1420, 1464, 1506, 1535)


def _pair(old, new):
    records = []
    for baseline, variant in zip(old, new, strict=True):
        # JSON arrays represent both the generated tuples and saved lists.
        baseline, variant = json.loads(json.dumps([baseline, variant], allow_nan=False))
        if any(baseline[k] != v for k, v in variant.items()
               if k not in ("after", "recovered_residuals_px")):
            raise ValueError("unmatched case or primary readings")
        records.append(dict(**variant, previous=baseline["after"],
                            previous_errors=baseline["recovered_residuals_px"]))
    return records


def _stats(rows):
    def counts(method, key):
        errors = [e for r in rows for e in r[key]]
        return dict(states=Counter(r[method]["status"] for r in rows), measured=len(errors),
                    over_one=sum(e > 1 for e in errors), worst=max(errors, default=None))
    return dict(n=len(rows), previous=counts("previous", "previous_errors"),
                smooth=counts("after", "recovered_residuals_px"),
                lost=sum(r["previous"]["status"] == "motion_2d" != r["after"]["status"] for r in rows),
                gained=sum(r["after"]["status"] == "motion_2d" != r["previous"]["status"] for r in rows))


def _summary(rows):
    groups = {}
    for r in rows:
        key = r["group"] if r["group"] in ("small", "still") else "slide"
        if not r["height"]:
            key += "_clear"
        groups.setdefault(key, []).append(r)
        if key == "slide":
            centre = r["indices"][len(r["indices"])//2] if r["indices"] else r["source"]
            groups.setdefault(str(centre), []).append(r)
            if r["length"] == 1:
                groups.setdefault("y"+str(r["centre"]), []).append(r)
    return {k: _stats(group) for k, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ffmpeg-dir", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    base = args.base
    old = json.loads(_checked(base.with_name(base.name+"_rim_runs_final")/"report.json", RUN_SHA))
    frozen = json.loads(_checked(base.with_name(base.name+"_temporal_final")/"report.json", PRIOR_SHA))
    inputs = _replay_inputs(base, args.ffmpeg_dir)
    cases = {"repeat": _pair(old["repeat"], _repeat(inputs, frozen["varying_neighbors"], smooth=True))}
    for name in ("video_masks", "synthetic"):
        cases[name] = _pair(old[name], _runs(inputs, synthetic=name == "synthetic", smooth=True))
    cases["extra"] = _pair(*(_runs(inputs, synthetic=False, smooth=mode, centres=EXTRA)
                             for mode in (False, True)))
    summary = {k: _summary(rows) for k, rows in cases.items()}
    for name in ("video_masks", "synthetic", "extra"):
        summary[name+"_strict"] = _summary(_strict(cases[name]))
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"report.json").open("x", encoding="utf-8") as f:
        json.dump(dict(prior=RUN_SHA, summary=summary, **cases), f, allow_nan=False, indent=2)
    for name, group in summary.items():
        print(name, group["slide"])
    if any((r["after"]["status"] == "consistent_2d" and
            (r["group"] != "still" or r["after"]["recovered"])) or
           (r["group"] == "still" and r["after"]["status"] == "motion_2d")
           for rows in cases.values() for r in rows):
        raise SystemExit("inspect unexpected consistency or motion")


if __name__ == "__main__":
    main()
