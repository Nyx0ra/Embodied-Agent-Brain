"""Deterministic stress cases for local contour translation, not physical labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from scene_memory.split_rim import compare_rims, summarize_rims


WINDOWS = [[20, 16, 104, 154], [136, 16, 220, 154]]
# The projected silhouette is translated relative to a fixed foreground post.
SHAPES = {"wide": (76, 39, 0.0), "tilted": (63, 49, .12)}
SHIFTS = [(0, 0)] + [(a*d, b*d) for d in (1.5, 5, 9)
                     for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1),
                                  (1, 1), (-1, 1), (1, -1), (-1, -1))]
EFFECTS = ("clear", "blur", "dim", "left_glint", "right_glint", "large_glint",
           "left_cover", "right_cover", "large_cover", "mixed")
REJECT = ("left_missing", "right_missing", "opposed_x", "opposed_y")
VARIANTS = ("original", "soft", "limited")


def _render(shape, dx, dy, effect, *, cover_height=None):
    rx, ry, slope = SHAPES[shape]
    y, x = np.indices((170, 240))
    u, v = x-120-dx, y-85-dy
    # Two incompatible motions must not be reported as a single translation.
    if effect == "opposed_x":
        u = u + np.where(x < 120, 3, -3)
    if effect == "opposed_y":
        v = v + np.where(x < 120, 3, -3)
    radius = np.hypot(u/rx, (v-slope*u)/ry)
    alpha = np.clip(.5 + (1-radius)*min(rx, ry), 0, 1)
    bg = 160 + 8*np.sin(.12*x) + 5*np.cos(.16*y)
    paint = np.broadcast_to([222., 105., 137.], (170, 240, 3)).copy()
    if "glint" in effect or effect == "mixed":
        # Smooth bright patches on the surface only, independent of the mask edge.
        side = 1 if effect in ("right_glint", "mixed") else -1
        sigma = 9 if effect == "large_glint" else 5
        intensity = np.exp(-((u-side*.90*rx)**2+(v+.32*ry)**2)/(2*sigma**2))
        paint += (247-paint)*intensity[..., None]
    rgb = bg[..., None] + (paint-bg[..., None])*alpha[..., None]
    if "cover" in effect or effect == "mixed":
        # Fixed in the image, unlike the glint. The large occluder removes
        # more of the rim and can legitimately make the observation unknown.
        side = 1 if effect == "right_cover" else -1
        height = cover_height if cover_height is not None else (25 if effect == "large_cover" else 11)
        rgb[(abs(x-120-side*rx) <= 19) & (abs(y-89) <= height//2)] = 188
    if effect == "left_missing":
        rgb[:, :120] = 180
    if effect == "right_missing":
        rgb[:, 120:] = 180
    rgb[:, 109:131] = 240
    if effect in ("blur", "mixed"):
        rgb = gaussian_filter(rgb, (1.5, 1.5, 0))
    if effect == "dim":
        rgb = .70*rgb + 9
    return np.rint(rgb).astype(np.uint8)


def _observe(ref, image):
    return {name: compare_rims(ref, image, WINDOWS, soft_edges=name != "original",
                               limit_gradient=name == "limited") for name in VARIANTS}


def _grade(row, expected):
    xy = row["offset_xy_px"]
    if expected is None:
        return "rejected" if xy is None else "false_pair"
    if xy is None:
        return "unknown"
    return "within_1px" if max(abs(np.subtract(expected, xy))) <= 1 else "error"


def _gated(results, name):
    primary = results["original"]
    if name != "original" and primary["reason"] not in ("paired", "sides_disagree"):
        return dict(offset_xy_px=None, reason="primary_unavailable")
    return results[name]


def _sample(shape, effect, ref, dx, dy, *, cover_height=None):
    result = _observe(ref, _render(shape, dx, dy, effect, cover_height=cover_height))
    expected = None if effect in REJECT else [dx, dy]
    return dict(shape=shape, effect=effect, shift=[dx, dy], expected=expected, measurements=result,
                standalone={k: _grade(result[k], expected) for k in VARIANTS},
                gated={k: _grade(_gated(result, k), expected) for k in VARIANTS})


def _sequences(shape, ref):
    # Times are synthetic. The expected moving cases have >=5 px excursion.
    paths = {"still": [(0, 0)]*5,
             "slow_x": [(0, 0), (1.5, 0), (3, 0), (4.5, 0), (6, 0)],
             "reverse_y": [(0, 0), (0, -3), (0, -6), (0, -3), (0, 0)],
             "diagonal": [(0, 0), (-5, 5), (0, 0), (5, -5), (0, 0)]}
    times = [i*300_000_000 for i in range(5)]
    for label, path in paths.items():
        for effect in ("clear", "left_glint", "right_cover", "mixed", "left_missing"):
            samples = [_observe(ref, _render(shape, dx, dy, effect if i == 2 else "clear"))
                       for i, (dx, dy) in enumerate(path)]
            expected = "consistent_2d" if label == "still" else "motion_2d"
            if effect == "left_missing":
                expected = "unknown"
            summaries = {k: summarize_rims([_gated(row, k) for row in samples], times) for k in VARIANTS}
            yield dict(shape=shape, path=label, shifts=path, times_ns=times, middle=effect,
                       expected=expected, measurements=samples, gated=summaries)


def _cover_sweep():
    # Control width, centre, reference and motion. Only the odd height varies.
    # Keep separate from the main grid since some conditions repeat.
    for shape in SHAPES:
        ref = _render(shape, 0, 0, "clear")
        for height in (5, 9, 11, 13, 15, 17, 19, 21, 25):
            for effect in ("left_cover", "right_cover"):
                for dx, dy in ((0, 0), (-5, 0), (5, 0), (0, -5), (0, 5), (5, -5), (-5, 5)):
                    yield dict(height=height, **_sample(shape, effect, ref, dx, dy, cover_height=height))


def run():
    samples, sequences = [], []
    for shape in SHAPES:
        ref = _render(shape, 0, 0, "clear")
        for effect in (*EFFECTS, *REJECT):
            samples.extend(_sample(shape, effect, ref, dx, dy) for dx, dy in SHIFTS)
        sequences.extend(_sequences(shape, ref))
    counts = {scope: {k: dict(Counter(row[scope][k] for row in samples)) for k in VARIANTS}
              for scope in ("standalone", "gated")}
    counts["sequences"] = {k: dict(Counter(row["expected"]+"->"+row["gated"][k]["status"]
                                           for row in sequences)) for k in VARIANTS}
    return dict(windows=WINDOWS, shapes=SHAPES, counts=counts, samples=samples, sequences=sequences,
                cover_sweep=list(_cover_sweep()))


def plot_sweep(report, font, path):
    """Compare the same occlusion states at each height. Values are counts."""
    from PIL import Image, ImageDraw, ImageFont

    ink, muted, teal = "#163451", "#476179", "#006960"
    image = Image.new("RGB", (1160, 640), "#f8fafc")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=20, color=ink, anchor="lm"):
        draw.text((x, y), text, font=ImageFont.truetype(str(font), size), fill=color, anchor=anchor)

    label(38, 45, "局部遮挡对碗沿位移估计的影响", 32)
    label(38, 94, "每列 28 组同条件合成对照。数字为横、纵轴误差均不超过 1 像素的组数。", 21, muted)
    label(38, 159, "遮挡高度（像素）", 20)
    rows = report["cover_sweep"]
    heights = sorted({r["height"] for r in rows})
    methods = [("原主算法", "standalone", "original"), ("上版对照", "standalone", "soft"),
               ("改进版单独运行", "standalone", "limited"), ("改进版沿用主检查", "gated", "limited")]
    for j, (title, scope, key) in enumerate(methods):
        y = 217 + j*76
        label(38, y, title, 21, teal if j == 2 else ink)
        for i, h in enumerate(heights):
            x = 274 + i*98
            cases = [row for row in rows if row["height"] == h]
            if len(cases) != 28:
                raise ValueError("expected 28 measurements per column")
            n = sum(row[scope][key] == "within_1px" for row in cases)
            if not j:
                label(x, 159, str(h), 21, muted, "mm")
            f = n / len(cases)
            color = tuple(round(a*(1-f)+b*f) for a, b in zip((231, 237, 241), (0, 100, 95)))
            draw.rounded_rectangle((x-45, y-32, x+45, y+32), radius=5, fill=color)
            label(x, y, str(n), 25, "white" if f >= .62 else "#0d2535", "mm")
    draw.line((38, 502, 1122, 502), fill="#becdd9", width=2)
    label(38, 537, "遮挡宽 39 像素，分别覆盖左、右弧。每种高度测试 2 种轮廓、7 种位移和 2 个遮挡方向。", 19)
    label(38, 583, "沿用主检查时，主算法未测出两侧位移的样例保留未知。图中的像素范围仅适用于这组图形。", 19, muted)
    with path.open("xb") as stream:
        image.save(stream, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = run()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if args.font:
        plot_sweep(report, args.font, args.out.with_suffix(".png"))
    print(report["counts"])
