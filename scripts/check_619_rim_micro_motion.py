"""Sensitivity of fully observed windows to short, unmasked image excursions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scipy.ndimage import shift

from scene_memory.split_rim import compare_rims
from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_temporal_rims import DIRECTIONS, _replay_inputs
from scripts.replay_619_moving_shelf import FIRST, TAIL


def sweep(inputs):
    ref, crops, rows, times, windows = inputs
    skipped, cases = [], []
    for centre in range(TAIL[0]+30, FIRST+len(rows)-30):
        indices = list(range(centre-30, centre+31, 10))
        ids = [i-FIRST for i in indices]
        if any(rows[j]["reason"] != "paired" for j in ids):
            skipped.append(centre)
            continue
        clock = [times[j] for j in ids]
        for size in (0, .5, 1.5, 5):
            for x, y in (DIRECTIONS if size else [(0, 0)]):
                samples = [rows[j] for j in ids]
                images = [crops[j] for j in ids]
                if size:
                    images[3] = shift(images[3], (size*y, size*x, 0), order=1,
                                      mode="nearest", prefilter=False)
                    samples[3] = compare_rims(ref, images[3], windows)
                old, new = [temporal_rims(samples, clock, images, windows,
                                          partial_runs=True, smooth_reference=template)
                            for template in (None, ref)]
                cases.append(dict(indices=indices, peak=size, xy=[size*x, size*y],
                                  primary=samples[3]["reason"], previous=old["status"],
                                  smooth=new["status"], reason=new["reason"]))
    return dict(skipped=skipped, cases=cases,
                counts={size: {method: Counter(c[method] for c in cases if c["peak"] == size)
                               for method in ("previous", "smooth")}
                        for size in (0, .5, 1.5, 5)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ffmpeg-dir", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    report = sweep(_replay_inputs(args.base, args.ffmpeg_dir))
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(report["counts"], "excluded", len(report["skipped"]))
