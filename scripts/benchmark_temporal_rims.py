"""Five-frame, known-displacement stress tests and a separate unlabelled 619 replay."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_memory.split_rim import compare_rims, registered_rims, summarize_rims
from scene_memory.temporal_rims import _recover, _weak_side, temporal_rims
from scripts.benchmark_rim_motion import _render, SHAPES, WINDOWS
from scripts.check_619_rim_registration import AUTO_SHA, _fit
from scripts.replay_619_moving_shelf import FIRST, PNG_SHA, REGION, TAIL, TRACK_SHA, VIDEO_SHA, _checked
from scripts.replay_619_prop_track import _decode

TIMES = [i*300_000_000 for i in range(5)]
DIRECTIONS = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
HEIGHTS = (15, 19, 25, 31, 41)
PATHS = {"before": [0, 1, 1, 1, 1], "during": [0, 0, 1, 1, 1],
         "after": [0, 0, 0, 1, 1], "return": [0, 0, 1, 0, 0],
         "slow": [0, .25, .5, .75, 1], "reverse": [0, -1, 0, 1, 0]}


def _paths():
    yield "still", "still", [(0, 0)]*5
    for x, y in DIRECTIONS:
        for name, steps in PATHS.items():
            yield "slide", name, [(5*x*s, 5*y*s) for s in steps]
        for d in (.1, .5, 1.5, 3):
            yield f"small_{d}", "return", [(d*x*s, d*y*s) for s in PATHS["return"]]


def _sample(ref, image, windows):
    direct = compare_rims(ref, image, windows)
    # Previous optional gradient-limited branch, including its visibility gate.
    limited = (compare_rims(ref, image, windows, soft_edges=True, limit_gradient=True)
               if direct["reason"] in ("paired", "sides_disagree")
               else dict(reason="primary_unavailable", offset_xy_px=None))
    return image, direct, limited


def _sequence(samples, windows, times=TIMES):
    crops, rows, limited = zip(*samples)
    result = temporal_rims(rows, times, crops, windows)
    return dict(primary=[row["reason"] for row in rows], middle=rows[2],
                limited_status=summarize_rims(limited, times)["status"], **result)


def _score(samples, windows, shifts):
    row = _sequence(samples, windows)
    if row["recovered"]:
        attempt, = row["attempts"]
        xy = attempt["offset_xy_px"]
        row["max_error_px"] = float(np.max(abs(np.subtract(xy, shifts[attempt["index"]]))))
    return row


def _grid():
    for shape in SHAPES:
        ref = _render(shape, 0, 0, "clear")

        @lru_cache(maxsize=256)
        def frame(dx, dy, side=None, height=None):
            effect = side+"_cover" if side else "clear"
            image = _render(shape, dx, dy, effect, cover_height=height)
            return _sample(ref, image, WINDOWS)

        for group, name, shifts in _paths():
            samples = [frame(*xy) for xy in shifts]
            for side, height in [(None, None)]+[(s, h) for h in HEIGHTS for s in ("left", "right")]:
                samples[2] = frame(*shifts[2], side, height)
                yield dict(shape=shape, group=group, path=name, shifts=shifts,
                           side=side, height=height, **_score(samples, WINDOWS, shifts))
        frame.cache_clear()


def _negative():
    for shape in SHAPES:
        ref = _render(shape, 0, 0, "clear")
        clean = _sample(ref, ref, WINDOWS)
        for effect in ("hidden_still", "hidden_return", "left_missing", "right_missing",
                       "opposed_x", "opposed_y", "adjacent", "last", "long_gap", "outside_search"):
            dx = 0 if effect in ("hidden_still", "opposed_x", "opposed_y") else 5
            if effect.startswith("hidden"):
                image = np.full_like(_render(shape, dx, 0, "clear"), 185)
            elif effect == "outside_search":
                image = _render(shape, 16, 0, "clear")
            elif effect in ("adjacent", "last", "long_gap"):
                image = _render(shape, dx, 0, "left_cover", cover_height=25)
            else:
                image = _render(shape, dx, 0, effect)
            samples = [clean]*5
            indices = [4] if effect == "last" else [2, 3] if effect == "adjacent" else [2]
            for i in indices:
                samples[i] = _sample(ref, image, WINDOWS)
            times = TIMES if effect != "long_gap" else [0, 300000000, 1200000000, 1500000000, 1800000000]
            yield dict(shape=shape, effect=effect, image_sha256=sha256(image).hexdigest(),
                       times_ns=times, **_sequence(samples, WINDOWS, times))


def _stats(rows):
    errors = [r["max_error_px"] for r in rows if r["recovered"]]
    return dict(n=len(rows), recovered=len(errors), worst_px=max(errors, default=None),
                over_1px=sum(err > 1 for err in errors),
                lost_motion=sum(r["direct_status"] == "motion_2d" and r["status"] != "motion_2d"
                                for r in rows),
                **{field: Counter(r[field] for r in rows)
                   for field in ("direct_status", "limited_status", "status")})


def _summary(rows):
    out = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        for condition, covered in (("clear", False), ("cover", True)):
            out[group+"_"+condition] = _stats([r for r in subset if bool(r["height"]) == covered])
    slides = [r for r in rows if r["group"] == "slide" and r["height"]]
    for key in ("path", "height"):
        for value in sorted({r[key] for r in slides}):
            out[str(value)] = _stats([r for r in slides if r[key] == value])
    return out


def _injections(ref, centres):
    """Translate the whole middle patch, including background, with edge padding."""
    padded = np.pad(ref, ((5, 5), (5, 5), (0, 0)), mode="edge")
    masks = [(s, h, c) for c in centres for h in HEIGHTS for s in ("left", "right")]
    for x, y in [(0, 0)]+DIRECTIONS:
        dx, dy = 5*x, 5*y
        shifted = padded[5-dy:5-dy+len(ref), 5-dx:5-dx+ref.shape[1]]
        for side, height, centre in [(None, None, None)]+masks:
            image = shifted.copy()
            if side:
                start = 0 if side == "left" else image.shape[1]-39
                image[centre-height//2:centre+height//2+1, start:start+39] = 188
            yield image, dict(group="slide" if x or y else "still", path="return", side=side,
                              height=height, centre=centre, shifts=[(0, 0)]*2+[(dx, dy)]+[(0, 0)]*2)


def _texture(ref, windows, centres):
    clean = _sample(ref, ref, windows)
    for image, spec in _injections(ref, centres):
        samples = [clean, clean, _sample(ref, image, windows), clean, clean]
        yield dict(**spec, **_score(samples, windows, spec["shifts"]))


def _one_reference(rows, ref, target, times, windows):
    """Ablate neighbor diversity. Identical templates reduce to one reference match."""
    middle = rows[2]
    weak = _weak_side(middle)
    if weak is None:
        return dict(recovered=False, status=summarize_rims(rows, times)["status"])
    origin = compare_rims(ref, ref, windows)
    candidate = _recover([origin, middle, origin], [ref, target, ref], windows, 1, weak)
    if candidate["reason"] != "recovered":
        return dict(recovered=False, status="unknown")
    trial = list(rows)
    trial[2] = candidate
    motion = summarize_rims(trial, times)["status"] == "motion_2d"
    return dict(recovered=True, status="motion_2d" if motion else "unknown",
                offset_xy_px=candidate["offset_xy_px"])


def _varying_neighbors(ref, crops, rows, times, windows):
    """Three non-overlapping sparse windows with real image variation and synthetic masks.

    Use the unmodified measurement only as a comparator, never as physical truth.
    """
    for first in (1380, 1441, 1502):
        indices = [first+15*i for i in range(5)]
        ids = [i-FIRST for i in indices]
        images = [crops[j] for j in ids]
        clock = [times[j] for j in ids]
        original = [rows[j] for j in ids]
        if any(row["reason"] != "paired" for row in original):
            raise ValueError("unexpected comparison window")
        baseline = temporal_rims(original, clock, images, windows)
        for image, spec in _injections(images[2], (63, 78, 93)):
            altered = list(original)
            altered[2] = compare_rims(ref, image, windows)
            result = temporal_rims(altered, clock, images[:2]+[image]+images[3:], windows)
            control = _one_reference(altered, ref, image, clock, windows)
            for check in (result, control):
                if check["recovered"]:
                    xy = (check["attempts"][0]["offset_xy_px"] if check is result
                          else check["offset_xy_px"])
                    change = np.subtract(xy, original[2]["offset_xy_px"])
                    check["increment_residual_px"] = float(np.max(abs(change-spec["shifts"][2])))
            yield dict(indices=indices, times_ns=clock, unmodified=baseline,
                       original_middle=original[2], middle=altered[2], single=control, **spec, **result)


def _varying_stats(cases):
    result = {}
    for group in ("slide", "still"):
        for covered in (True, False):
            rows = [r for r in cases if r["group"] == group and bool(r["height"]) == covered]
            summary = dict(n=len(rows), direct=Counter(r["direct_status"] for r in rows))
            for key, items in (("single", [r["single"] for r in rows]), ("temporal", rows)):
                residuals = [r["increment_residual_px"] for r in items if r["recovered"]]
                summary[key] = dict(status=Counter(r["status"] for r in items),
                                    recovered=len(residuals), worst=max(residuals, default=None),
                                    above_one=sum(v > 1 for v in residuals))
            result[group+("_cover" if covered else "_clear")] = summary
    return result


def _replay_inputs(base, ffmpeg_dir):
    prior = json.loads(_checked(base.with_name(base.name+"_auto_anchors")/"report.json", AUTO_SHA))
    video = base/"received/2611f9b1dec3e10872f115eea4addd70.mp4"
    _checked(video, VIDEO_SHA)
    track = json.loads(_checked(base.with_name(base.name+"_track")/"tracks.json", TRACK_SHA))
    display = dict(track["stream"], width=720, height=1280)
    if display["time_base"] != "1/90000" or prior["time_base"] != display["time_base"]:
        raise ValueError("unexpected clock")
    stamps = [row["pts"] for row in track["frames"]]
    with Image.open(BytesIO(_checked(base/"review/frame-1380.png", PNG_SHA))) as im:
        ref = np.asarray(im.convert("RGB"))
    windows = prior["rim_windows_local_xyxy"]
    frames = prior["frames"]
    split = TAIL[0]-FIRST
    ref_box = frames[split]["raw_xyxy"]
    crops, rows, times = [], [], []
    for i, (pts, rgb) in enumerate(_decode(ffmpeg_dir/"ffmpeg.exe", video, display, stamps)):
        if i < FIRST:
            continue
        old = frames[i-FIRST]
        if (i, pts, sha256(rgb).hexdigest()) != (old["index"], old["pts"], old["rgb_sha256"]):
            raise ValueError("unmatched PTS or pixels")
        if i == TAIL[0] and not np.array_equal(rgb, ref):
            raise ValueError("wrong reference")
        fit = _fit(old)
        row = registered_rims(ref, rgb, REGION, fit, windows, ref_box, old["relative_xyxy"])
        if row != old["rim"]:
            raise ValueError(f"original result changed at {i}")
        rows.append(row)
        crops.append(fit.sample(rgb, REGION) if row["reason"] in ("paired", "missing_side") else None)
        times.append(round(pts*1_000_000_000/90000))
    if len(rows) != len(frames):
        raise ValueError("incomplete replay")

    x, y, r, b = REGION
    return ref[y:b, x:r], crops, rows, times, windows


def _replay(base, ffmpeg_dir):
    ref, crops, rows, times, windows = _replay_inputs(base, ffmpeg_dir)
    split = TAIL[0]-FIRST

    def section(start, end):
        result = temporal_rims(rows[start:end], times[start:end], crops[start:end], windows)
        return dict(first=FIRST+start, last=FIRST+end-1,
                    primary=Counter(r["reason"] for r in rows[start:end]), **result)

    replay = dict(video_sha256=VIDEO_SHA, auto_sha256=AUTO_SHA, physical_stability="unknown",
                  withdrawal=section(0, split), tail=section(split, len(rows)),
                  frame_1412=rows[1412-FIRST])
    texture = list(_texture(ref, windows, (78,)))
    # Different texture frame and off-centre masks, fixed after initial development.
    second = crops[1500-FIRST]
    shifted_masks = [case for case in _texture(second, windows, (63, 93)) if case["height"]]
    varying = list(_varying_neighbors(ref, crops, rows, times, windows))
    return replay, texture, shifted_masks, varying


def plot_summary(report, font, path):
    """Same injected return, split by masking location and middle frame."""
    from PIL import ImageDraw, ImageFont

    ink, muted, teal = "#102c42", "#415d72", "#006760"
    image = Image.new("RGB", (1160, 690), "#f7fafb")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=20, color=ink, anchor="lm"):
        draw.text((x, y), text, font=ImageFont.truetype(str(font), size), fill=color, anchor=anchor)

    label(40, 48, "遮挡时滑动又复位，哪些位置还能检出？", 34)
    label(40, 101, "619 画面叠加合成位移。每格 80 条序列，显示检出数，其余为未知。", 22, muted)
    rows = [r for r in report["varying_neighbors"] if r["height"] and r["group"] == "slide"]
    label(40, 175, "遮挡中心行", 20, muted)
    frames = sorted({r["indices"][2] for r in rows})
    for j, frame in enumerate(frames):
        label(361+j*210, 175, f"第 {frame} 帧", 21, ink, "mm")
    label(1006, 175, "合计", 21, muted, "mm")
    for i, centre in enumerate(sorted({r["centre"] for r in rows})):
        y = 238+83*i
        label(40, y, f"第 {centre} 行", 22)
        subset = [r for r in rows if r["centre"] == centre]
        for j, frame in enumerate(frames):
            group = [r for r in subset if r["indices"][2] == frame]
            if len(group) != 80:
                raise ValueError("unexpected number of mask cases")
            n = sum(r["status"] == "motion_2d" for r in group)
            x = 361+j*210
            color = tuple(round(a+(b-a)*n/80) for a, b in zip((229, 237, 241), (0, 102, 97)))
            draw.rounded_rectangle((x-99, y-35, x+99, y+35), radius=5, fill=color)
            label(x, y, str(n), 27, "white" if n >= 44 else ink, "mm")
        total = sum(r["status"] == "motion_2d" for r in subset)
        label(1006, y, f"{total} / {len(subset)}", 23, teal, "mm")
    draw.line((40, 466, 1120, 466), fill="#bdcdd6", width=2)
    stats = report["summary"]["varying"]["slide_cover"]
    before = stats["direct"].get("motion_2d", 0)
    after = stats["temporal"]["status"].get("motion_2d", 0)
    label(40, 513, f"原方法检出 {before} 条，前后帧复核检出 {after} 条，共 {len(rows)} 条。", 25, teal)
    label(40, 578, "每格覆盖 8 个方向、5 种遮挡高度及左右两侧。中间帧整块图像沿非零轴平移 5 像素。", 20)
    label(40, 630, "三段视频取自同一次外拍。位移由程序加入，不能据此判断真实碗是否滑动或放稳。", 20, muted)
    with path.open("xb") as stream:
        image.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--ffmpeg-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    replay, texture, shifted, varying = _replay(args.base, args.ffmpeg_dir)
    grid, negatives = list(_grid()), list(_negative())
    summary = dict(grid=_summary(grid), texture=_summary(texture), shifted=_summary(shifted),
                   varying=_varying_stats(varying), negatives=Counter(r["status"] for r in negatives))
    report = dict(times_ns=TIMES, summary=summary, synthetic_grid=grid, synthetic_texture=texture,
                  synthetic_frame1500=shifted, varying_neighbors=varying, reject=negatives,
                  unlabelled_replay=replay)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if args.font:
        plot_summary(report, args.font, args.out/"comparison.png")
    print(json.dumps(summary))
    if (any(r["status"] != "unknown" or r["recovered"] for r in negatives)
            or any(r["group"] == "slide" and r["status"] == "consistent_2d" for r in varying)
            or any(r.get("max_error_px", 0) > 1 or
                   (r["group"] in ("small_0.5", "small_1.5", "small_3") and r["status"] != "unknown") or
                   (r["group"] == "slide" and r["status"] == "consistent_2d") or
                   (r["group"] == "still" and r["status"] == "motion_2d") or
                   (r["direct_status"] == "motion_2d" and r["status"] != "motion_2d")
                   for r in grid+texture+shifted)):
        raise SystemExit("unexpected result, inspect report")


if __name__ == "__main__":
    main()
