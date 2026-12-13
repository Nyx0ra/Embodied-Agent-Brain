"""Disentangle image motion, shelf fit, chroma and local contour appearance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter, laplace, map_coordinates
from scipy.optimize import minimize

from scene_memory.split_rim import _arc, _correlate, compare_rims
from scripts.check_619_rim_registration import AUTO_SHA, MANUAL_SHA, _fit, _static
from scripts.replay_619_moving_shelf import FIRST, REGION, TRACK_SHA, VIDEO_SHA, _checked
from scripts.replay_619_prop_track import _decode

INDICES = sorted({1380, 1387, 1395, 1397, *range(1405, 1421), 1425, 1427, 1437,
                  1447, 1471, 1478, 1532, 1538})
# Reference-local patches on the perforated shelf outside the pink silhouette.
PATCHES = [(164, 20, 181, 52), (138, 134, 170, 152), (5, 122, 37, 151)]


def _luma(im):
    return im.astype(float) @ np.array([.299, .587, .114])


def _local_shift(a, b, box):
    x, y, r, h = box
    yy, xx = np.mgrid[y:h, x:r]
    ref = a[y:h, x:r]
    ref = (ref-ref.mean())/max(ref.std(), 1e-6)

    def loss(d):
        part = map_coordinates(b, (yy+d[1], xx+d[0]), order=1)
        part = (part-part.mean())/max(part.std(), 1e-6)
        return 1-float((ref*part).mean())

    initial = min(((u, v) for u in range(-2, 3) for v in range(-2, 3)), key=loss)
    result = minimize(loss, initial, method="Powell", bounds=[(-2.5, 2.5)]*2, tol=1e-4)
    valid = bool(result.success and result.fun <= .15 and max(abs(result.x)) < 2.49)
    return dict(shift=result.x.tolist(), score=1-result.fun, valid=valid)


def _channels(im):
    rgb = im.astype(float)
    return {"chroma": rgb[..., 0]-rgb[..., 1], "luma": _luma(rgb)}


def _width(a, b):
    """Match edge profiles horizontally, independent of the arc estimator.

    Lock the row and fit each side separately. A common translation cancels
    in right-minus-left. This is an appearance diagnostic, not 3-D geometry.
    """
    shifts = np.arange(-5, 6)
    sides = []
    for x in (17, 156):
        ref = a[50:86, x-11:x+12]
        ref = ref-ref.mean(axis=1, keepdims=True)
        stack = np.stack([b[50:86, x-11+d:x+12+d] for d in shifts])
        stack -= stack.mean(axis=2, keepdims=True)
        norm = np.linalg.norm(ref, axis=1)*np.linalg.norm(stack, axis=2)
        scores = np.sum(ref*stack, axis=2)/np.maximum(norm, 1e-8)
        k = scores.argmax(axis=0)
        j = np.arange(len(k))
        keep = (k > 0) & (k < len(shifts)-1) & (scores[k, j] >= .85)
        k, j = k[keep], j[keep]
        lo, mid, hi = scores[k-1, j], scores[k, j], scores[k+1, j]
        dx = shifts[k]+.5*(hi-lo)/np.maximum(2*mid-lo-hi, 1e-8)
        sides.append(dict(zip(j.tolist(), dx.tolist())))
    common = sorted(sides[0].keys() & sides[1].keys())
    if len(common) < 18:
        return dict(rows=len(common), width_px=None)
    left, right = np.array([[s[i] for i in common] for s in sides])
    return dict(rows=len(common), left=float(np.median(left)), right=float(np.median(right)),
                width_px=float(np.median(right-left)))


def _scores(ref, im, windows):
    result = {}
    for name in ("primary", "soft", "smooth"):
        if name == "primary":
            result[name] = compare_rims(ref, im, windows)
            continue
        pair = []
        for box, sign in zip(windows, (1, -1)):
            arc = [_arc(image, box, sign, soft_edges=True, limit_gradient=True,
                        smooth=name == "smooth") for image in (ref, im)]
            pair.append(_correlate(*arc))
        xy = [s["offset_xy_px"] for s in pair]
        diff = None if None in xy else float(np.max(abs(np.subtract(*xy))))
        result[name] = dict(left=pair[0], right=pair[1], disagreement_px=diff)
    return result


def _controls(ref, windows):
    """Separate resolution loss and symmetric expansion of the R-G profile."""
    yy, xx = np.indices(ref.shape[:2], dtype=float)
    red = _channels(ref)["chroma"]
    cases = []
    for sigma in (0, 1, 2, 3):
        for delta in (-4, -2, 0, 2, 4):
            # A synthetic change in color extent only, not motion of a bowl.
            src = 86+(xx-86)/(1+delta/140)
            altered = map_coordinates(red, (yy, src), order=1, mode="nearest")
            im = ref.astype(float).copy()
            im[..., 0] = np.clip(im[..., 1]+altered, 0, 255)
            im = gaussian_filter(im, (sigma, sigma, 0))
            cases.append(dict(sigma=sigma, width_change=delta, **_scores(ref, im, windows)))
    return cases


def _replace_bands(ref, source, donor, windows):
    """Substitute feature rows before scoring. No seams in the RGB gradients."""
    cases = {}
    for name, band in (("upper", slice(0, 52)), ("middle", slice(52, 104)),
                       ("lower", slice(104, 156)), ("all", slice(None))):
        pair = []
        for box, sign in zip(windows, (1, -1)):
            a, b, c = [_arc(im, box, sign) for im in (ref, source, donor)]
            b[band] = c[band]
            pair.append(_correlate(a, b))
        xy = [s["offset_xy_px"] for s in pair]
        cases[name] = dict(pair=pair, delta=None if None in xy else np.subtract(*xy).tolist())
    return cases


def _anchors(ref, crops, auto, windows):
    """Diagnostic only. Hold the masked target and future template fixed."""
    from scripts.benchmark_temporal_rims import _injections
    from scene_memory.temporal_rims import temporal_rims

    for mid, previous, following in ((1410, (1395, 1407), 1425),
                                    (1417, (1397, 1407, 1416), 1437)):
        for im, spec in _injections(crops[mid], (93,)):
            if not spec["height"] or spec["group"] != "slide":
                continue
            current = compare_rims(ref, im, windows)
            for first in previous:
                records = [auto["frames"][j-FIRST] for j in (first, mid, following)]
                times = [round(r["pts"]*1e9/90000) for r in records]
                rows = [records[0]["rim"], current, records[2]["rim"]]
                for smooth in (False, True):
                    res = temporal_rims(rows, times, [crops[first], im, crops[following]], windows,
                                        partial_runs=True, smooth_reference=ref if smooth else None)
                    # Only per-frame measurements: these three frames span less than one second.
                    err = None
                    if res["recovered"]:
                        change = np.subtract(res["attempts"][0]["offset_xy_px"],
                                             records[1]["rim"]["offset_xy_px"])
                        err = float(np.max(abs(change-spec["shifts"][2])))
                    yield dict(indices=[first, mid, following], smooth=smooth, spec=spec,
                               residual=err, attempts=res["attempts"])


def inspect(base, ffmpeg):
    auto, manual = [json.loads(_checked(base.with_name(base.name+"_"+name)/"report.json", digest))
                    for name, digest in (("auto_anchors", AUTO_SHA), ("auto_rim_review", MANUAL_SHA))]
    track = json.loads(_checked(base.with_name(base.name+"_track")/"tracks.json", TRACK_SHA))
    video = base/"received/2611f9b1dec3e10872f115eea4addd70.mp4"
    _checked(video, VIDEO_SHA)
    display = dict(track["stream"], width=720, height=1280)
    stamps = [row["pts"] for row in track["frames"]]
    command = [ffmpeg/"ffprobe.exe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
               "-show_entries", "frame=pts,key_frame,pict_type,pkt_size", "-of", "json", video]
    meta = json.loads(subprocess.check_output(command))["frames"]
    if [r["pts"] for r in meta] != stamps:
        raise ValueError("codec metadata timeline mismatch")
    windows = auto["rim_windows_local_xyxy"]
    x, y, r, b = REGION
    pivot = complex((x+r-1)/2, (y+b-1)/2)
    frames, crops, manual_crops = [], {}, {}
    for i, (pts, rgb) in enumerate(_decode(ffmpeg/"ffmpeg.exe", video, display, stamps)):
        if i not in INDICES:
            continue
        a, m = [rep["frames"][i-FIRST] for rep in (auto, manual)]
        if any((i, pts, sha256(rgb).hexdigest()) != (v["index"], v["pts"], v["rgb_sha256"])
               for v in (a, m)):
            raise ValueError("unmatched pixels or PTS")
        if i == 1380:
            first, reference = rgb, rgb[y:b, x:r]
            channels = _channels(reference)
        fit, alternate = _fit(a), _fit(m)
        patch = fit.sample(rgb, REGION)
        crops[i] = patch
        manual_crops[i] = alternate.sample(rgb, REGION)
        if (manual["rim_windows_local_xyxy"] != windows or
                compare_rims(reference, manual_crops[i], windows) != m["rim"]):
            raise ValueError("manual readout changed")
        scores = _scores(reference, patch, windows)
        if scores["primary"] != a["rim"]:
            raise ValueError("primary readout changed")
        image = _channels(patch)
        shifts = [_local_shift(channels["luma"], image["luma"], box) for box in PATCHES]
        delta = (fit.factor-1)*pivot+fit.offset
        manual_delta = (alternate.factor-fit.factor)*pivot+alternate.offset-fit.offset
        frames.append(dict(index=i, **meta[i], centre_xy=[delta.real, delta.imag],
                           angle_deg=float(np.angle(fit.factor, deg=True)), scale=abs(fit.factor),
                           fit_max_px=a["registration"]["max_error_px"], shelf=shifts,
                           alternate_xy=[manual_delta.real, manual_delta.imag],
                           manual=m["rim"],
                           rigid=_static(first, fit, fit, windows),
                           mismatched=_static(first, alternate, fit, windows),
                           width={k: _width(channels[k], im) for k, im in image.items()},
                           sharpness={k: float(laplace(im[35:110, 5:180]).std()) for k, im in image.items()},
                           **scores))
    if [row["index"] for row in frames] != INDICES:
        raise ValueError("incomplete video")
    swaps = {i: _replace_bands(reference, crops[i], crops[1416], windows) for i in range(1410, 1416)}
    return dict(video_sha256=VIDEO_SHA, patches=PATCHES, frames=frames, controls=_controls(reference, windows),
                swaps=swaps, anchors=list(_anchors(reference, crops, auto, windows)),
                manual_anchors=list(_anchors(reference, manual_crops, manual, windows)))


def plot(report, font, path):
    from PIL import Image, ImageDraw, ImageFont

    rows = [r for r in report["frames"] if 1405 <= r["index"] <= 1420]
    ink, muted, teal, orange = "#102b41", "#435d70", "#006961", "#b44220"
    canvas = Image.new("RGB", (1160, 764), "#f8fafc")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, value, size=19, color=ink, anchor="lm"):
        draw.text((x, y), str(value), fill=color, font=ImageFont.truetype(str(font), size), anchor=anchor)

    label(40, 48, "第 1416 帧前后，左右碗沿的位移分歧骤降", 31)
    label(40, 99, "原片逐帧测量，单位为像素。第 1416 帧是关键帧，时间重合无法证明编码是原因。", 20, muted)

    def x(i):
        return 100+66*(i-1405)

    for j, (title, top, low, high, axis, series) in enumerate([
        ("左右位移的最大轴差", 196, 0, 2.6, [0, 1, 2],
         [("原配准", orange, [r["primary"]["disagreement_px"] for r in rows]),
          ("替换架体锚点", teal, [r["manual"]["disagreement_px"] for r in rows])]),
        ("两侧边缘间距变化", 470, -2, 2.3, [-2, -1, 0, 1, 2],
         [("红绿差", orange, [r["width"]["chroma"]["width_px"] for r in rows]),
          ("亮度", teal, [r["width"]["luma"]["width_px"] for r in rows])])
    ]):
        def y(value):
            return top+175*(high-value)/(high-low)

        label(40, top-37, title, 22)
        for tick in axis:
            draw.line((100, y(tick), 1090, y(tick)), fill="#cfdae1", width=2)
            label(77, y(tick), tick, color=muted, anchor="rm")
        draw.line((x(1416), top, x(1416), top+175), fill="#526e82", width=2)
        for k, (name, color, values) in enumerate(series):
            label(638+190*k, top-37, "●  "+name, 20, color)
            points = [(x(row["index"]), y(v)) for row, v in zip(rows, values)]
            draw.line(points, fill=color, width=3)
            for u, v in points:
                draw.ellipse((u-4, v-4, u+4, v+4), fill=color)
    for row in rows:
        i = row["index"]
        label(x(i), 673, i, 17, ink if i == 1416 else muted, "mm")
    label(40, 726, "间距相对第 1380 帧，只测中央行的水平变化。不同通道的边缘可见性不同，不能推断碗的物理形变。", 18, muted)
    with path.open("xb") as stream:
        canvas.save(stream, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ffmpeg-dir", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    report = inspect(args.base, args.ffmpeg_dir)
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if args.font:
        plot(report, args.font, args.out/"transition_detail.png")
