"""Replay frozen 619 poses. Test a second contour score without promoting it."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from scene_memory.split_rim import (
    _arc, _correlate, compare_rims, registered_rims, soft_rim_comparison, summarize_rims,
)
from scripts.check_619_rim_registration import AUTO_SHA, _fit
from scripts.replay_619_moving_shelf import FIRST, PNG_SHA, REGION, TAIL, TRACK_SHA, VIDEO_SHA, _checked
from scripts.replay_619_prop_track import _decode


def _vertical_votes(ref, current, window, sign, soft, limit_gradient):
    """Decompose correlation at the old integer peak versus zero vertical shift.

    Fixed integer shifts from the original #1412 peaks, not an estimator.
    Report the contribution per reference third with full-window norms.
    """
    a, b = [_arc(im, window, sign, soft_edges=soft, limit_gradient=soft and limit_gradient)
            for im in (ref, current)]
    dx, dy = (0, 1) if sign == 1 else (1, -1)

    def terms(v):
        other = np.roll(b, (-v, -dx), axis=(0, 1))
        if dx:
            other[:, -dx:] = 0
        if v == 1:
            other[-1] = 0
        elif v == -1:
            other[0] = 0
        return (a.conj()*other).real/(np.linalg.norm(a)*np.linalg.norm(b))

    gain = terms(dy)-terms(0)
    return dict(dx=dx, dy=dy, score_gain=float(gain.sum()),
                thirds=[float(g.sum()) for g in np.array_split(gain, 3)])


def _profile(ref, current, windows):
    """Post and highlight proxies on this clip only, never matching inputs."""
    green = current[..., 1]
    grad = green[35:105, 4:] - green[35:105, :-4]
    # Use wider bounds than the gap. A post extending into the windows is observable.
    left = grad[:, 79:109].argmax(axis=1)+79
    right = grad[:, 109:141].argmin(axis=1)+109
    rows = np.arange(len(left))
    valid = (grad[rows, left] >= 35) & (grad[rows, right] <= -35)
    edges = [[int(i+35), int(left[i]+2), int(right[i]+2)] for i in rows[valid]]
    energy, bands, visible = [], [], []
    for window, sign in zip(windows, (1, -1)):
        a, b = [_arc(image, window, sign) for image in (ref, current)]
        power = abs(b)**2
        energy.append(float(power.sum()/(abs(a)**2).sum()))
        bands.append([float(part.sum()/power.sum()) for part in np.array_split(power, 3)])
        # Horizontal ridge positions on rows with usable peaks in both images.
        keep = (a.real.max(axis=1) > 1.5) & (b.real.max(axis=1) > 1.5)
        dx = (b.real.argmax(axis=1)-a.real.argmax(axis=1))[keep]
        visible.append(dict(rows=len(dx), median_dx_px=float(np.median(dx)) if len(dx) else None,
                            jumps_gt_2=int((abs(dx) > 2).sum())))
    a, b = [_arc(image, windows[0], 1) for image in (ref, current)]
    spot = np.s_[55:92, 49:86]
    fraction = float((abs(b[spot])**2).sum()/(abs(b)**2).sum())
    # Remove feature weights after computing gradients to avoid drawing new edges.
    a[spot] = b[spot] = 0
    return dict(post_edges_y_left_right=edges, green_peak=float(green[spot].max()),
                highlight_energy_fraction=fraction, without_highlight_left=_correlate(a, b),
                relative_energy=energy, thirds_energy_fraction=bands, ridge_rows=visible)


def _synthetic(*, limit_gradient=False):
    """Fixed post, known shifts. Reflections here are bright patches, not optics."""
    y, x = np.indices((170, 240))
    windows = [[24, 24, 102, 147], [138, 24, 216, 147]]

    def scene(dx, dy, effect):
        yy = y-85-dy
        xx = x-120-dx
        oval = (xx/70)**2 + (yy/45)**2 <= 1
        bg = 153+12*((x//7+y//9) % 2)
        im = np.repeat(bg[..., None], 3, axis=2).astype(float)
        im[oval] = (222, 101, 130)
        if effect == "inner_spot":
            im[(x-78)**2+(y-80)**2 < 36] = 244
        elif effect == "edge_spot":
            im[oval & ((x-56)**2+(y-65)**2 < 64)] = 240
        elif effect == "cover":
            im[75:87, 36:72] = 185
        elif effect == "missing":
            im[:, 130:] = 185
        im[:, 110:130] = 246
        if effect == "blur":
            im = gaussian_filter(im, (1.6, 1.6, 0))
        return im

    ref = scene(0, 0, "clean")
    samples = []
    for effect in ("clean", "inner_spot", "edge_spot", "cover", "blur", "missing", "opposed"):
        for dx, dy in ((0, 0), (5, 0), (-5, 0), (0, 5), (0, -5), (4, -4), (-4, 4)):
            image = scene(dx, dy, effect)
            expected = [dx, dy]
            if effect == "missing":
                expected = None
            if effect == "opposed":
                image = scene(dx, dy-4, "clean")
                image[:, 130:] = scene(dx, dy+4, "clean")[:, 130:]
                expected = None
            sample = dict(effect=effect, shift=[dx, dy], expected=expected)
            for key in ("original", "soft"):
                result = compare_rims(ref, image, windows, soft_edges=key == "soft",
                                      limit_gradient=key == "soft" and limit_gradient)
                offset = result["offset_xy_px"]
                if expected is None:
                    grade = "rejected" if offset is None else "false_pair"
                elif offset is None:
                    grade = "unknown"
                else:
                    grade = "within_1px" if max(abs(np.subtract(expected, offset))) <= 1 else "error"
                sample[key] = dict(grade=grade, measurement=result)
            samples.append(sample)
    return samples


def _summary(rows):
    times = [round(r["pts"] * 1e9 / 90000) for r in rows]
    return {key: dict(summarize_rims([r[key] for r in rows], times),
                      reasons=dict(Counter(r[key]["reason"] for r in rows)))
            for key in ("original", "soft")}


def _probe(ref, rgb, fit, windows, ref_box, box, limit_gradient):
    """Hold image, rotation and scale fixed. Repeat the previous half-pixel test."""
    probes = []
    for shift in (-.5, .5, -.5j, .5j):
        other = replace(fit, offset=fit.offset+fit.factor*shift)
        original = registered_rims(ref, rgb, REGION, other, windows, ref_box, other.project_box(box))
        soft = soft_rim_comparison(original, ref, rgb, REGION, other, windows, limit_gradient=limit_gradient)
        probes.append(dict(shift=[shift.real, shift.imag], original=original, soft=soft))
    return probes


def replay(base, ffmpeg_dir, *, limit_gradient=False):
    prior = json.loads(_checked(base.with_name(base.name+"_auto_anchors")/"report.json", AUTO_SHA))
    video = base/"received/2611f9b1dec3e10872f115eea4addd70.mp4"
    _checked(video, VIDEO_SHA)
    track = json.loads(_checked(base.with_name(base.name+"_track")/"tracks.json", TRACK_SHA))
    display = dict(track["stream"], width=720, height=1280)
    if display["time_base"] != "1/90000":
        raise ValueError("unexpected presentation clock")
    stamps = [row["pts"] for row in track["frames"]]
    png = _checked(base/"review/frame-1380.png", PNG_SHA)
    with Image.open(BytesIO(png)) as im:
        ref = np.asarray(im.convert("RGB"))
    x, y, r, b = REGION
    windows = prior["rim_windows_local_xyxy"]
    ref_box = prior["frames"][TAIL[0]-FIRST]["raw_xyxy"]
    rows, crops = [], {}
    for i, (pts, rgb) in enumerate(_decode(ffmpeg_dir/"ffmpeg.exe", video, display, stamps)):
        if i < FIRST:
            continue
        old = prior["frames"][i-FIRST]
        if (i, pts, sha256(rgb).hexdigest()) != (old["index"], old["pts"], old["rgb_sha256"]):
            raise ValueError("unmatched PTS or pixels")
        if i == TAIL[0] and not np.array_equal(rgb, ref):
            raise ValueError("wrong reference frame")
        fit = _fit(old)
        original = registered_rims(ref, rgb, REGION, fit, windows, ref_box, old["relative_xyxy"])
        if original != old["rim"]:
            raise ValueError(f"original result changed at {i}")
        soft = soft_rim_comparison(original, ref, rgb, REGION, fit, windows, limit_gradient=limit_gradient)
        row = dict(index=i, pts=pts, rgb_sha256=old["rgb_sha256"], original=original, soft=soft)
        if i >= TAIL[0]:
            row["probes"] = _probe(ref, rgb, fit, windows, ref_box, old["raw_xyxy"], limit_gradient)
        if i == TAIL[0] or 1410 <= i <= 1416:
            aligned = fit.sample(rgb, REGION)
            crops[i] = aligned
            row["profile"] = _profile(ref[y:b, x:r], aligned, windows)
            if i == 1412:
                row["vertical_votes"] = {
                    key: [_vertical_votes(ref[y:b, x:r], aligned, window, sign, key == "soft", limit_gradient)
                          for window, sign in zip(windows, (1, -1))]
                    for key in ("original", "soft")}
        rows.append(row)
    cut = TAIL[0]-FIRST
    return dict(source_sha256=VIDEO_SHA, baseline_sha256=AUTO_SHA, region=REGION, windows=windows,
                reference=TAIL[0], withdrawal=_summary(rows[:cut]), tail=_summary(rows[cut:]),
                frames=rows, synthetic=_synthetic(limit_gradient=limit_gradient)), crops


def plot(report, crops, font, path):
    image = Image.new("RGB", (1150, 730), "#f8fafc")
    draw = ImageDraw.Draw(image)
    ink, blue, orange = "#19354b", "#047777", "#b34a26"

    def label(x, y, text, size=18, color=ink, anchor="lm"):
        draw.text((x, y), text, font=ImageFont.truetype(str(font), size),
                  fill=color, anchor=anchor)

    label(32, 37, "619   /   碗沿测量复核", 30)
    label(1114, 38, "同一层架坐标系   ·   绿色虚线之间为排除带", anchor="rm")
    for j, idx in enumerate([1380, 1412, 1416]):
        x = 28 + j*369
        label(x, 83, f"#{idx}    " + ["参考图", "冲突帧", "相邻对照"][j], 20)
        image.paste(Image.fromarray(np.rint(crops[idx]).astype("uint8")).resize((350, 295)), (x, 105))
        for edge in (report["windows"][0][2], report["windows"][1][0]):
            u = x+round(edge*350/185)
            for y in range(106, 397, 10):
                draw.line((u, y, u, y+5), fill=blue, width=2)
    label(32, 443, "左右位移分歧（像素）", 22)
    label(693, 444, "● 原算法", 18, orange)
    label(808, 444, "● 新算法", 18, blue)
    label(1115, 444, "灰线为 2 px 阈值", anchor="rm")
    for start in range(42, 1100, 12):
        draw.line((start, 532, start+6, 532), fill="#8997a0", width=2)
    for j, i in enumerate(range(1410, 1417)):
        u = 116+153*j
        row = report["frames"][i-FIRST]
        for key, shift, color in [("original", -28, orange), ("soft", 28, blue)]:
            gap = row[key]["disagreement_px"]
            top = 642-round(gap*55)
            draw.rectangle((u+shift-13, top, u+shift+13, 642), fill=color)
            text = f"{gap:.2f}"
            v = top-13
            draw.rectangle((u+shift-19, v-10, u+shift+19, v+9), fill="#f8fafc")
            label(u+shift, v, text, 16, color, "mm")
        label(u, 664, f"#{i}", 17, ink, "mm")
    label(32, 705, "分歧取横、纵两轴差值绝对值的较大者。两侧读数接近不能证明碗已放稳。", 17)
    image.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ffmpeg-dir", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--limit-gradient", action="store_true")
    args = parser.parse_args()
    data, crops = replay(args.base, args.ffmpeg_dir, limit_gradient=args.limit_gradient)
    if args.limit_gradient:
        data["limit_gradient"] = True
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"report.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if args.font:
        plot(data, crops, args.font, args.out/"review.png")
    print(data["tail"])
