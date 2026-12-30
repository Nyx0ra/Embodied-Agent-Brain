"""Replay a retained side-grip timeout offline. No station access or action approval."""
from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path

from scene_memory.fixed_trial import _load
from scene_memory.v6_log import _require
from scripts.field619 import fixed_window as window


def _before_open(steps):
    """Lower bound for the reviewed executor, excluding the release segment itself."""
    def delta(a, b, count):
        _require(len(a) == len(b) == count and all(type(n) in (float, int) and isfinite(n)
                 for n in (*a, *b)), "invalid_place_vector")
        return max(abs(x - y) for x, y in zip(a, b))

    labels = [s[0] for s in steps]
    _require(labels.count("放置松手") == 1 and labels.index("放置松手") > 1, "unknown_open_step")
    total = 0.
    for i, ((_, q, h), (label, a, b)) in enumerate(zip(steps, steps[1:]), 1):
        if label == "放置松手":
            break
        # Actions.move substitutes a live start. The minimum alone is known for segment one.
        total += .32 if i == 1 else max(.32, delta(q, a, 7) * 1.55 / .48, delta(h, b, 6) * 1.55 / .7)
    return total


def review(folder, operator):
    row = window._interrupted_grasp_evidence(folder, operator, kind=window._PLACE_TIMEOUT)
    _require(window._incident_kind(row) == window._PLACE_TIMEOUT, "invalid_timeout_identity")
    files = _load(folder, "keeper.json")["driver_files"]
    # These hashes identify the interpolation and segment ordering used by this calculation.
    _require(files["grasp/skills/actions.py"] == "fba14ed9f32661bce1fb15d8f3f7c5f606a66fdbb5b61ae05c82e888ac82c0a9"
             and files["grasp/control/executor.py"] == "c3d909e981c1da595e4d0fee6b34f407e878a2c7316a4c50b9272f5268808bd1",
             "unreviewed_place_timing")
    trial = folder / row["query"]["call_id"].removesuffix(".place")
    plan = _load(trial, "place-plan.json")["plan"]
    lower = _before_open(plan["steps"])
    elapsed = _load(trial, "pause.json")["recorded_s"] - _load(trial, "place-dispatch.json")["at_write_s"]
    _require(0 < elapsed < float("inf") and window._archive_digest(folder) == row["records_sha256"],
             "invalid_timeout_interval_or_changed_archive")
    return dict(review=row, status="eligible_for_operator_review_only", execution_authorized=False,
                timing=dict(write_to_pause_s=elapsed, before_open_min_s=lower,
                            open_step_excluded_by_time=elapsed < lower, exact_step_known=False))


def run_review(replay, description):
    parser = ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("copy", type=Path, help="Independent retained window directory")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--out", type=Path, help="Optional new JSON beside the copy")
    args = parser.parse_args()
    root = args.copy.resolve(strict=True)
    result = replay(root, args.operator)
    data = json.dumps(result, ensure_ascii=False, allow_nan=False)
    if args.out:
        _require(args.out.parent.resolve(strict=True) == root.parent and args.out.suffix == ".json",
                 "independent_review_output_required")
        with args.out.open("x", encoding="utf-8") as file:
            file.write(data + "\n")
    print(data)


if __name__ == "__main__":
    run_review(review, __doc__)
