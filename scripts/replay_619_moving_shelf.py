"""Offline local shelf comparison on the frozen external clip and appearance track."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_memory.shelf_motion import compare_candidate, motion_summary, register_shelf
from scene_memory.visual_change import _background
from scripts.replay_619_bowl_outcome import _timeline
from scripts.replay_619_prop_track import _decode
from scripts.review_619_liu_clip import TAIL, VIDEO_SHA


TRACK_SHA = "14723e8ca9528c9209653ed8c907066b23731e3d341e9b23b9e175e782b68761"
PNG_SHA = "11e4ffd5e7a9014fccc6049c7b498bf25e87b4a4e03daad8657440682b95a6ad"
# Manual setup on frame 1380 only. The first box describes an image window,
# not a shelf footprint. The second samples change near the upper visible rim.
ANCHORS = [(356, 708), (485, 765), (558, 751), (350, 901), (506, 984), (353, 1063), (649, 1034)]
REGION = [370, 805, 555, 961]
RIM = [390, 805, 466, 884]
FIRST = 1260
# Local to REGION in the reference image. Excludes the entire strip x=[460,500)
# containing the foreground post, independently of the candidate box.
ARC_WINDOWS = [[0, 10, 90, 130], [130, 10, 185, 130]]


def _checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("unexpected source: " + path.name)
    return raw


def _visible_box(row):
    # A program track is not a physical identity. Never bridge a missing box.
    if row["state"] not in ("observed", "resumed") or row["track"] != 6:
        return None
    return [2*v for v in row["observed_box"]]


def _measure(ref, rgb, track, ref_box, *, split_rim=False, selection=None, anchor_selection=None,
             controls=None):
    reference, ref_luma = ref
    luma = np.asarray(Image.fromarray(rgb).convert("L"))
    box = _visible_box(track)
    anchors = ANCHORS if anchor_selection is None else anchor_selection["anchors_xy"]
    fit = None
    if anchors:
        fit = register_shelf(ref_luma, luma, anchors, REGION, excluded=[ref_box],
                             current_excluded=[box] if box else [])
    row = compare_candidate(fit, reference, rgb, ref_box, box, REGION)
    row.update(index=track["index"], pts=track["pts"], state=track["state"],
               rgb_sha256=sha256(rgb).hexdigest(), rim_change=None)
    if fit is not None:
        aligned = fit.sample(rgb, RIM)
        if aligned is not None:
            x, y, r, b = RIM
            row["rim_change"] = float((abs(aligned-reference[y:b, x:r]) > 24).any(axis=2).mean())
    if selection is not None and selection["windows_xyxy"] is None:
        row["rim"] = dict(offset_xy_px=None, reason="no_reference_windows")
    elif split_rim or selection is not None:
        from scene_memory.split_rim import registered_rims
        windows = ARC_WINDOWS if selection is None else selection["windows_xyxy"]
        row["rim"] = registered_rims(reference, rgb, REGION, fit, windows, ref_box, row["relative_xyxy"])
    if controls is not None:
        from scene_memory.rim_registration import audit_registration
        row["rim_registration"] = audit_registration(
            row["rim"], fit, controls, REGION, selection["windows_xyxy"], ref, (rgb, luma), ref_box, box)
    if track["index"] in TAIL[1:]:
        row["fixed"] = _background(ref_luma.astype(np.float32), luma.astype(np.float32),
                                   [[354, 785, 570, 1005]])
    return row


def _summarize(rows, base):
    # No success decision. Preserve gaps even when the rack was matched.
    times = [round(r["pts"] * base * 10**9) for r in rows]
    result = motion_summary(rows, times)
    if "rim" in rows[0]:
        from scene_memory.split_rim import summarize_rims
        rims = [r["rim"] for r in rows]
        paired = [r for r in rows if r["rim"]["offset_xy_px"] is not None]
        summary = summarize_rims(rims, times)
        summary["reasons"] = dict(Counter(r["reason"] for r in rims))
        # For a fair comparison use exactly the same rows for both measurements.
        # These spans neither fill gaps nor change the full-window decision.
        if paired:
            boxes = np.array([r["relative_xyxy"] for r in paired])
            centres = (boxes[:, :2] + boxes[:, 2:])/2
            summary["box_span_same_frames_xy_px"] = np.ptp(centres, axis=0).tolist()
        result["rim_motion"] = summary
    result.update(states=dict(Counter(r["state"] for r in rows)),
                  projection=dict(Counter(r["projection"] for r in rows)),
                  first=rows[0]["index"], last=rows[-1]["index"])
    return result


def replay(video, reference, tracks, ffmpeg_dir, out, *, split_rim=False, auto_rim_windows=False,
           auto_shelf_anchors=False, audit_rim_registration=False):
    if audit_rim_registration and not (auto_shelf_anchors and auto_rim_windows):
        raise ValueError("rim registration audit requires automatic anchors and windows")
    if split_rim and auto_rim_windows:
        raise ValueError("choose automatic or manual rim windows")
    _checked(video, VIDEO_SHA)
    _checked(reference, PNG_SHA)
    trace = json.loads(_checked(tracks, TRACK_SHA))
    stream, stamps = _timeline(ffmpeg_dir / "ffprobe.exe", video)
    records = trace["frames"]
    if (trace["video_sha256"] != VIDEO_SHA or trace["scale_to_original"] != 2
            or trace["stream"]["time_base"] != stream["time_base"] or len(stamps) != 1569
            or [(r["index"], r["pts"]) for r in records] != list(enumerate(stamps))):
        raise ValueError("video/track mismatch")
    base = Fraction(stream["time_base"])
    with Image.open(reference) as im:
        ref = np.asarray(im.convert("RGB")), np.asarray(im.convert("L"))
    ref_box = _visible_box(records[TAIL[0]])
    anchor_selection = None
    if auto_shelf_anchors:
        from scene_memory.shelf_anchors import select_shelf_anchors
        anchor_selection = select_shelf_anchors(*ref, REGION, excluded=[ref_box])
    selection = None
    if auto_rim_windows:
        from scene_memory.rim_windows import select_rim_windows
        selection = select_rim_windows(ref[0], REGION, ref_box)
    controls = None
    if audit_rim_registration:
        from scene_memory.rim_registration import control_anchors
        controls = control_anchors(*ref, REGION, anchor_selection["anchors_xy"], [ref_box])
    display = dict(stream, width=720, height=1280)
    rows = []
    for i, (_, rgb) in enumerate(_decode(ffmpeg_dir / "ffmpeg.exe", video, display, stamps)):
        if i == TAIL[0] and not np.array_equal(ref[0], rgb):
            raise ValueError("wrong reference pixels")
        if i >= FIRST:
            rows.append(_measure(ref, rgb, records[i], ref_box, split_rim=split_rim, selection=selection,
                                 anchor_selection=anchor_selection, controls=controls))
    if len({row["rgb_sha256"] for row in rows}) != len(rows):
        raise ValueError("duplicate RGB in analysis window")
    groups = dict(withdrawal=[r for r in rows if r["index"] < TAIL[0]],
                  tail=[r for r in rows if r["index"] >= TAIL[0]],
                  sampled=[r for r in rows if r["index"] in TAIL])
    report = dict(video_sha256=VIDEO_SHA, tracks_sha256=TRACK_SHA, reference_png_sha256=PNG_SHA,
                  reference_index=TAIL[0], region_xyxy=REGION, rim_xyxy=RIM,
                  anchors_xy=ANCHORS if anchor_selection is None else anchor_selection["anchors_xy"],
                  time_base=str(base), displayed_wh=[720, 1280], sampled_indices=TAIL,
                  scope="Visible part of a pink candidate, relative to the rack in display pixels only",
                  agent_verdict="unknown", hand_release=None, physical_support=None, physical_stability=None,
                  windows={k: _summarize(v, base) for k, v in groups.items()}, frames=rows)
    if controls is not None:
        report["control_anchor_selection"] = controls
    if anchor_selection is not None:
        report["anchor_selection"] = anchor_selection
    if selection is not None:
        report["rim_selection"] = selection
        report["rim_windows_local_xyxy"] = selection["windows_xyxy"]
    elif split_rim:
        report["rim_windows_local_xyxy"] = ARC_WINDOWS
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def plot_anchors(report, reference, font, path):
    """Plot reference patch extents and how often each survived consensus."""
    from PIL import ImageDraw, ImageFont
    from scene_memory.shelf_motion import _RADIUS

    anchors = report["anchors_xy"] or []
    rows = report["frames"]
    used = Counter(i for row in rows if row["registration"]
                   for i in row["registration"]["anchor_indices"])
    x, y, r, b = report["region_xyxy"]
    pad = min(r-x, b-y) + 25
    l, t = max(x-pad, 0), max(y-pad, 0)
    with Image.open(reference) as image:
        crop = image.crop((l, t, min(image.width, r+pad), min(image.height, b+pad)))
    scale = 1.4
    canvas = Image.new("RGB", (1160, 900), "#fafbfc")
    canvas.paste(crop.resize(tuple(round(s*scale) for s in crop.size)), (32, 103))
    draw = ImageDraw.Draw(canvas)
    ink, teal = "#173348", "#006b63"

    def label(x, y, value, size=19, color=ink, anchor="lm"):
        draw.text((x, y), value, font=ImageFont.truetype(str(font), size), fill=color, anchor=anchor)

    def rect(i, j, u, v):
        return (32+(i-l)*scale, 103+(j-t)*scale, 32+(u-l)*scale, 103+(v-t)*scale)

    label(32, 40, "619  /  首帧自动提取的架体锚点", 29)
    label(32, 80, "绿色方框为参考图像块，橙色框内不选点", 18)
    draw.rectangle(rect(x, y, r, b), outline="#ff952f", width=4)
    label(786, 88, f"纳入配准的帧数   /   共 {len(rows)} 帧", 20)
    for i, (u, v) in enumerate(anchors):
        d = _RADIUS
        box = rect(u-d, v-d, u+d+1, v+d+1)
        draw.rectangle(box, outline=teal, width=3)
        draw.ellipse((box[0]+8, box[1]+8, box[0]+35, box[1]+35), fill=teal)
        label(box[0]+21, box[1]+21, str(i+1), 15, "white", "mm")
        yy = 139+41*i
        label(788, yy, str(i+1), 18)
        draw.rectangle((828, yy-5, 1052, yy+5), fill="#d9e5e7")
        draw.rectangle((828, yy-5, 828+224*used[i]/len(rows), yy+5), fill=teal)
        label(1110, yy, str(used[i]), 18, ink, "rm")
    label(32, 865, "计数仅代表图像块通过匹配和几何一致性检查。无法据此判断碗是否放稳。", 18)
    canvas.save(path)


def plot_selection(report, reference, font, path):
    """Show the reference crop and the two proposed windows in the same coordinates."""
    from PIL import ImageDraw, ImageFont

    scale = 3
    with Image.open(reference) as image:
        crop = image.crop(report["region_xyxy"]).convert("RGB")
    w, h = crop.size
    crop = crop.resize((w*scale, h*scale), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (1220, 680), "white")
    draw = ImageDraw.Draw(canvas)
    ink, orange, teal = "#162f42", "#b75419", "#007762"

    def label(x, y, value, size=20, color=ink):
        draw.text((x, y), value, font=ImageFont.truetype(str(font), size), fill=color, anchor="lm")

    def outline(origin, box, color):
        x, y, r, b = box
        draw.rectangle((origin+scale*x, 125+scale*y, origin+scale*r-1, 125+scale*b-1),
                       outline=color, width=4)

    selection = report["rim_selection"]
    label(36, 40, f"619  /  第 {report['reference_index']} 帧的自动选区", 30)
    label(36, 94, "原检测框只覆盖粉碗的可见部分", 22, orange)
    label(629, 94, "按架体坐标固定的左右观察窗", 22, teal)
    for x in (36, 629):
        canvas.paste(crop, (x, 125))
    row = next(r for r in report["frames"] if r["index"] == report["reference_index"])
    if row["raw_xyxy"] is not None:
        local = [a-b for a, b in zip(row["raw_xyxy"], report["region_xyxy"][:2]*2)]
        outline(36, local, "#ffb336")
    for box in selection["windows_xyxy"] or []:
        outline(629, box, "#008871")
    label(36, 633, "同一张层架局部图，放大 3 倍。", 19)
    if selection["windows_xyxy"]:
        lo, hi = selection["excluded_x"]
        draw.line((629+lo*scale, 606, 629+hi*scale-1, 606), fill=ink, width=4)
        label(629, 633, f"两窗之间排除 {hi-lo} 像素宽的区域，遮挡处不补画。", 19)
    else:
        label(629, 633, "未选区  /  " + selection["reason"], 19)
    canvas.save(path)


def plot(report, font, path):
    """Plot measured tracks only. Never bridge a dropped candidate."""
    from PIL import ImageDraw, ImageFont

    canvas = Image.new("RGB", (1150, 665), "white")
    draw = ImageDraw.Draw(canvas)
    ink, grey, teal, orange = "#152d42", "#526679", "#007869", "#bd5216"

    def label(x, y, value, size=19, fill=ink, anchor="lm"):
        draw.text((x, y), value, font=ImageFont.truetype(str(font), size), fill=fill, anchor=anchor)

    def panel(rows, top, height, ticks, series, percent=False):
        start, end = rows[0]["pts"], rows[-1]["pts"]
        unit = float(Fraction(report["time_base"]))

        def x(t):
            return 95 + 980 * (t-start)/(end-start)

        for tick in ticks:
            y = top + height * (1-tick/ticks[-1])
            label(80, y, str(tick) + ("%" if percent else ""), 16, grey, "rm")
            draw.line((95, y, 1075, y), fill="#d8e1e7", width=1)
        for t in np.linspace(start, end, 5):
            label(x(t), top+height+20, f"{t*unit:.3f} s", 16, grey, "mm")
        for color, values in series:
            last = None
            for row, value in zip(rows, values):
                if value is None:
                    last = None
                    continue
                pt = (x(row["pts"]), top + height * (1-value/ticks[-1]))
                if last is not None:
                    draw.line((last, pt), fill=color, width=3)
                last = pt

    label(43, 38, "619  外拍  /  粉碗可见部分与置物架的相对运动", 29)
    label(44, 86, "末段 189 帧   ·   候选框中心距第 1380 帧的位置（像素）", 20)
    label(795, 86, "━  原画面", 19, orange)
    label(930, 86, "━  对齐置物架后", 19, teal)
    tail = [r for r in report["frames"] if r["index"] >= report["reference_index"]]

    def distances(key):
        def centre(box):
            return (np.array(box[:2]) + box[2:])/2
        origin = centre(tail[0]["raw_xyxy"])
        return [None if r[key] is None else np.linalg.norm(centre(r[key])-origin) for r in tail]

    panel(tail, 118, 190, [0, 8, 16, 24, 32], [(orange, distances("raw_xyxy")),
                                                (teal, distances("relative_xyxy"))])
    label(44, 386, "撤手前后   ·   对齐后碗口小窗与第 1380 帧不同的像素比例", 20)
    label(794, 386, "红色短线标出未输出框的帧", 18, "#aa2340")
    rows = report["frames"]
    changes = [None if r["rim_change"] is None else 100*r["rim_change"] for r in rows]
    panel(rows, 420, 132, [0, 50, 100], [(ink, changes)], True)
    for r in rows:
        if r["raw_xyxy"] is None:
            x = 95 + 980 * (r["pts"]-rows[0]["pts"])/(rows[-1]["pts"]-rows[0]["pts"])
            draw.line((x, 545, x, 559), fill="#aa2340", width=3)
    label(44, 625, "两图均使用视频显示时间。碗口变化受遮挡和取景影响，无法单凭此图确定松手时刻、承托或物理静止。", 18, grey)
    canvas.save(path)
    if "rim_windows_local_xyxy" not in report:
        return
    draw.rectangle((0, 0, canvas.width, canvas.height), fill="white")
    label(43, 38, "619  外拍  /  隔开前柱，分别测量两侧碗沿", 29)
    label(44, 86, "相对第 1380 帧的位移长度（已对齐置物架，像素）", 20)
    label(763, 86, "━  颜色框中心", 19, orange)
    label(940, 86, "━  双侧碗沿", 19, teal)
    joint = [r["rim"]["offset_xy_px"] for r in tail]
    offsets = [None if v is None else np.linalg.norm(v) for v in joint]
    panel(tail, 118, 190, [0, 1, 2, 3, 4], [(orange, distances("relative_xyxy")), (teal, offsets)])
    label(44, 386, "左右两侧的位移分歧（横纵两轴取较大值，像素）", 20)
    label(765, 386, "超过 2 像素时不合并两侧读数", 18, "#aa2340")
    diff = [r["rim"].get("disagreement_px") for r in tail]
    panel(tail, 420, 132, [0, 1, 2, 3], [("#aa2340", [2]*len(tail)), (ink, diff)])
    count = sum(v is not None for v in joint)
    label(44, 625, f"末段 {len(tail)} 帧中有 {count} 帧可合并。上图绿线在缺测处断开。位移仅反映画面变化，无法证明物理静止。", 18, grey)
    canvas.save(path.with_name("rims.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "reference", "tracks", "ffmpeg-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--auto-shelf-anchors", action="store_true", help="locate rack patches on reference only")
    parser.add_argument("--audit-rim-registration", action="store_true", help="audit both automatic modes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-rim", action="store_true", help="use the two manual rim windows")
    mode.add_argument("--auto-rim-windows", action="store_true", help="select once from the reference RGB")
    parser.add_argument("--font", type=Path, help="optional local CJK font for the diagnostic plot")
    args = vars(parser.parse_args())
    font = args.pop("font")
    report = replay(**args)
    if font:
        plot(report, font, args["out"] / "motion.png")
        if "anchor_selection" in report:
            plot_anchors(report, args["reference"], font, args["out"] / "anchors.png")
        if "rim_selection" in report:
            plot_selection(report, args["reference"], font, args["out"] / "selection.png")
    print(report["windows"])
