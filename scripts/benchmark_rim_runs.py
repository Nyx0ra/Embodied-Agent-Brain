"""Controlled lower-mask and short-gap comparisons. No physical motion labels."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import shift

from scene_memory.split_rim import compare_rims
from scene_memory.temporal_rims import temporal_rims
from scripts.benchmark_rim_motion import _render, SHAPES, WINDOWS
from scripts.benchmark_temporal_rims import _injections, _replay_inputs, DIRECTIONS
from scripts.replay_619_moving_shelf import FIRST, TAIL, _checked

PRIOR_SHA = "4cf52c0f97cd44044dacbe98849b5e2343d0cf64e5ddaca6c84c0f3a1ac89b21"


def _compare(images, rows, times, windows, original, offsets, *, smooth_reference=None, **details):
    before = temporal_rims(rows, times, images, windows)
    after = temporal_rims(rows, times, images, windows, partial_runs=True,
                          smooth_reference=smooth_reference)
    # Only score after both algorithms have returned. For video, the reference
    # for this increment is an unmodified observation, not ground truth.
    residuals = []
    for a in after["attempts"]:
        if a["reason"] == "recovered":
            i = a["index"]
            change = np.subtract(a["offset_xy_px"], original[i]["offset_xy_px"])
            residuals.append(float(np.max(abs(change-offsets[i]))))
    return dict(**details, times_ns=times, expected_increments=offsets,
                reasons=[r["reason"] for r in rows], before=before, after=after,
                recovered_residuals_px=residuals)


def _window(indices, crops, rows, times):
    ids = [i-FIRST for i in indices]
    original = [rows[j] for j in ids]
    if any(row["reason"] != "paired" for row in original):
        raise ValueError(f"unexpected input window {indices}")
    return [crops[j] for j in ids], original, [times[j] for j in ids]


def _repeat(inputs, frozen, *, smooth=False, compare=_compare):
    ref, crops, rows, times, windows = inputs
    n = 0
    for first in (1380, 1441, 1502):
        indices = [first+15*i for i in range(5)]
        images, original, clock = _window(indices, crops, rows, times)
        for image, spec in _injections(images[2], (63, 78, 93)):
            old = frozen[n]
            n += 1
            samples = list(original)
            samples[2] = compare_rims(ref, image, windows)
            result = compare(images[:2]+[image]+images[3:], samples, clock, windows, original,
                              spec["shifts"], smooth_reference=ref if smooth else None,
                              indices=indices, group=spec["group"], length=1,
                              side=spec["side"], centre=spec["centre"], height=spec["height"])
            if (samples[2] != old["middle"] or clock != old["times_ns"] or indices != old["indices"]
                    or any(v != old[k] for k, v in result["before"].items())):
                raise ValueError(f"changed input or previous result at {n}")
            yield result
    if n != len(frozen):
        raise ValueError("incomplete comparison")


def _paths(length):
    yield "still", [(0, 0)]*length
    for x, y in DIRECTIONS:
        for name, factors in (("peak", [0, 5, 0][:length]),
                              ("step", [5]*length),
                              ("gradual", [5*(i+1)/length for i in range(length)])):
            yield name, [(f*x, f*y) for f in factors]
    for d in (.5, 1.5, 3):
        for x, y in ((1, 0), (0, -1)):
            yield "small", [(0, 0), (x*d, y*d), (0, 0)][:length]


def _mask(image, side, height, centre, x):
    start = x if side == "left" else image.shape[1]-39-x
    image[centre-height//2:centre+height//2+1, start:start+39] = 188
    return image


def _runs(inputs, *, synthetic, smooth=False, centres=(1417, 1478, 1538), compare=_compare):
    ref, crops, rows, times, windows = inputs
    for key in (SHAPES if synthetic else centres):
        if synthetic:
            reference = _render(key, 0, 0, "clear")
            boxes = WINDOWS
            images = [reference]*7
            original = [compare_rims(reference, reference, boxes)]*7
            clock = [i*170_000_000 for i in range(7)]
            centre, x = 105, 120-SHAPES[key][0]-19
            indices = None
        else:
            reference, boxes = ref, windows
            indices = [key+10*i for i in range(-3, 4)]
            images, original, clock = _window(indices, crops, rows, times)
            centre, x = 97, 0

        @lru_cache(maxsize=192)
        def sample(i, dx, dy, side, height):
            if synthetic:
                im = _render(key, dx, dy, "clear")
            else:
                im = shift(images[i], (dy, dx, 0), order=1, mode="nearest", prefilter=False)
            if height:
                _mask(im, side, height, centre, x)
            return im, compare_rims(reference, im, boxes)

        for length in (2, 3):
            for group, path in _paths(length):
                for side, height in [(None, None)]+[(s, h) for h in (17, 29, 37)
                                                     for s in ("left", "right")]:
                    scene, altered = list(images), list(original)
                    offsets = [(0, 0)]*7
                    for i, (dx, dy) in enumerate(path, 2):
                        offsets[i] = (dx, dy)
                        scene[i], altered[i] = sample(i, dx, dy, side, height)
                    yield compare(scene, altered, clock, boxes, original, offsets,
                                   smooth_reference=reference if smooth else None, source=key,
                                   indices=indices, group=group, length=length, side=side,
                                   height=height, centre=centre)
        sample.cache_clear()


def _replay(inputs):
    _, crops, rows, times, windows = inputs
    split = TAIL[0]-FIRST
    result = {}
    for name, part in (("withdrawal", slice(None, split)), ("tail", slice(split, None))):
        result[name] = dict(primary=Counter(r["reason"] for r in rows[part]),
                            **temporal_rims(rows[part], times[part], crops[part], windows,
                                            partial_runs=True))
    return result


def _counts(rows):
    residuals = [v for r in rows for v in r["recovered_residuals_px"]]
    return dict(n=len(rows), before=Counter(r["before"]["status"] for r in rows),
                after=Counter(r["after"]["status"] for r in rows),
                complete=sum(r["after"]["unresolved"] == 0 for r in rows),
                measurements=len(residuals), over_one=sum(v > 1 for v in residuals),
                worst=max(residuals, default=None),
                lost=sum(r["before"]["status"] == "motion_2d" and r["after"]["status"] != "motion_2d"
                         for r in rows))


def _summary(rows):
    groups = {}
    for r in rows:
        name = r["group"] if r["group"] in ("still", "small") else "slide"
        label = (r["centre"] if r["length"] == 1 else r["length"]) if r["height"] else "clear"
        groups.setdefault(f"{label}_{name}", []).append(r)
    return {name: _counts(group) for name, group in groups.items()}


def _strict(rows):
    """Subset with a missing primary side in every masked frame."""
    return [r for r in rows if r["height"] and r["group"] in ("peak", "step", "gradual")
            and r["reasons"][2:2+r["length"]] == ["missing_side"]*r["length"]]


def plot(report, font, path):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1160, 755), "#f7fafb")
    draw = ImageDraw.Draw(image)
    ink, muted, teal = "#122e43", "#466275", "#007269"

    def label(x, y, text, size=20, color=ink, anchor="lm"):
        draw.text((x, y), text, font=ImageFont.truetype(str(font), size), fill=color, anchor=anchor)

    label(40, 48, "下侧遮挡时，能检出多少次滑动？", 32)
    label(40, 100, "同一段 619 外拍视频，位移和遮挡由程序加入。显示检出数与总数，其余均未知。", 21, muted)
    label(40, 166, "遮挡条件", 19, muted)
    label(300, 166, "检出比例", 19, muted)
    label(845, 166, "上版", 19, muted, "mm")
    label(1045, 166, "新版", 19, teal, "mm")
    strict = _strict(report["video_masks"])
    single = [r for r in report["repeat"] if r["centre"] == 93 and r["group"] == "slide"]
    groups = [("单帧下侧遮挡", single)]
    groups.extend((f"连续 {n} 帧缺侧", [r for r in strict if r["length"] == n]) for n in (2, 3))
    groups.extend((f"以第 {i} 帧为中心", [r for r in strict if r["source"] == i])
                  for i in (1417, 1478, 1538))
    for j, (title, rows) in enumerate(groups):
        y = 223+59*j+(90 if j >= 3 else 0)
        before, after = [sum(r[k]["status"] == "motion_2d" for r in rows) for k in ("before", "after")]
        label(40, y, title, 21)
        draw.rounded_rectangle((300, y-10, 745, y+10), radius=4, fill="#dde7ee")
        if after:
            draw.rectangle((300, y-10, 300+445*after/len(rows), y+10), fill=teal)
        label(845, y, f"{before} / {len(rows)}", 21, muted, "mm")
        label(1045, y, f"{after} / {len(rows)}", 22, teal, "mm")
    draw.line((40, 390, 1120, 390), fill="#b4c8d3", width=2)
    label(40, 428, "把上述连续缺侧序列按画面分组，三组的恢复效果差异明显。", 21)
    label(40, 692, "遮挡前后均有原始读数，每个非零方向的峰值为 5 像素。各组共享视频帧，不能推断实机成功率。", 19, muted)
    with path.open("xb") as stream:
        image.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--ffmpeg-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    base = args.base
    inputs = _replay_inputs(base, args.ffmpeg_dir)
    frozen = json.loads(_checked(base.with_name(base.name+"_temporal_final")/"report.json", PRIOR_SHA))
    cases = dict(repeat=list(_repeat(inputs, frozen["varying_neighbors"])),
                 synthetic=list(_runs(inputs, synthetic=True)),
                 video_masks=list(_runs(inputs, synthetic=False)))
    summary = {name: _summary(rows) for name, rows in cases.items()}
    for key in ("synthetic", "video_masks"):
        strict = _strict(cases[key])
        summary[key+"_missing_side"] = _summary(strict)
    report = dict(prior_sha256=PRIOR_SHA, unmodified=_replay(inputs), summary=summary, **cases)
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if args.font:
        plot(report, args.font, args.out/"comparison.png")
    print(json.dumps(summary))
    if any((r["after"]["recovered"] and r["after"]["status"] == "consistent_2d")
           or (r["group"] != "still" and r["after"]["status"] == "consistent_2d")
           or (r["group"] == "still" and r["after"]["status"] == "motion_2d")
           or (r["before"]["status"] == "motion_2d" and r["after"]["status"] != "motion_2d")
           for rows in cases.values() for r in rows):
        raise SystemExit("inspect motion and false consistency in report")


if __name__ == "__main__":
    main()
