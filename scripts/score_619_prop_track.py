"""Post-hoc scoring. The replay does not import this module or its references."""
import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import subprocess

from PIL import Image

from scripts.replay_619_bowl_outcome import VIDEO_SHA, _timeline


REFERENCE = Path("docs/evidence/2026-12-12/prop-track-reference.json")


def _overlap(a, b):
    x, y, r, t = a
    u, v, s, w = b
    common = max(0, min(r, s)-max(x, u)) * max(0, min(t, w)-max(y, v))
    return common / ((r-x)*(t-y) + (s-u)*(w-v) - common)


def _grade(box, ref):
    if ref["visibility"] in ("visible", "partial"):
        if not box:
            return "abstain"
        return "match" if _overlap(box, ref["bbox_xyxy"]) >= .5 else "off_target"
    if ref["visibility"] == "absent":
        return "extra_box" if box else "no_box"
    return "unscored_box" if box else "unscored_abstain"


def _boxes(row):
    def native(box):
        return [v*2 for v in box] if box else None
    result = dict(single=native(row["regions"][0]) if len(row["regions"]) == 1 else None,
                  track=native(row["observed_box"]))
    if "original" in row:
        d = row["original"]
        result["original"] = d["candidates"][0]["bbox_xyxy"] if d["status"] == "unique" else None
    return result


def _window(frames, start, end):
    """Descriptive pixel motion only, in one uninterrupted run of original PTS."""
    subset = [r for r in frames if start*600 <= r["pts"] <= end*600]
    result = dict(seconds=[start, end], count=len(subset), center_span_px=None)
    if (not subset or subset[0]["pts"] != start*600 or subset[-1]["pts"] != end*600
            or len({r["track"] for r in subset}) != 1 or any(not r["observed_box"] for r in subset)):
        return result
    centers = [((x+r)/2, (y+b)/2) for x, y, r, b in (_boxes(row)["track"] for row in subset)]
    return dict(result, first_center_px=centers[0], last_center_px=centers[-1],
                center_span_px=[max(c)-min(c) for c in zip(*centers)])


def _score(data, reference, stream, timeline):
    frames = data["frames"]
    if (data["video_sha256"] != VIDEO_SHA or reference["video_sha256"] != VIDEO_SHA
            or data["stream"] != stream or data["scale_to_original"] != 2
            or reference["resolution"] != [stream["width"], stream["height"]]
            or reference["time_base"] != stream["time_base"] or stream["time_base"] != "1/600"
            or [r["pts"] for r in frames] != timeline):
        raise ValueError("different video, image size, time base or PTS")
    by_pts = {r["pts"]: r for r in frames}
    marked = {a["pts"]: a for a in reference["frames"]}
    chosen = {t for t, a in marked.items() if a["group"] == "selected"}
    changed = {r["pts"] for r in frames if _boxes(r)["single"] != _boxes(r)["track"]}
    if (len(marked) != len(reference["frames"]) or not set(marked) <= set(timeline)
            or chosen != {r["pts"] for r in frames if "original" in r} or not changed <= set(marked)):
        raise ValueError("missing, repeated or foreign reference timestamps")
    records, counts = [], {}
    for t, a in sorted(marked.items()):
        group = a["group"]
        row = by_pts[t]
        boxes = _boxes(row)
        grades = {name: _grade(box, a) for name, box in boxes.items()}
        for key in ([group, "disagreement"] if t in changed else [group]):
            for name, grade in grades.items():
                counts.setdefault(key, {}).setdefault(name, Counter())[grade] += 1
        records.append(dict(**a, boxes=boxes, grades=grades, state=row["state"], track_id=row["track"],
                            iou={name: _overlap(box, a["bbox_xyxy"]) if box and a["bbox_xyxy"] else None
                                 for name, box in boxes.items()}))
    return dict(counts=counts, samples=records, disagreement_pts=sorted(changed),
                image_windows=[_window(frames, a, b) for a, b in ((50, 56), (56, 61), (61, 70))])


def _extract(video, ffmpeg, out, samples, frames):
    index = {row["pts"]: i for i, row in enumerate(frames)}
    indices = [index[a["pts"]] for a in samples]
    expr = "+".join(f"eq(n\\,{idx})" for idx in indices)
    run = subprocess.run([
        ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-hwaccel", "none",
        "-protocol_whitelist", "file", "-threads", "1", "-copyts", "-i", video, "-map", "0:v:0",
        "-an", "-sn", "-dn", "-vf", f"select={expr},showinfo", "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24", "-c:v", "png", "-threads", "1", "-start_number", "0", "-n", out/"%02d.png",
    ], capture_output=True, check=True, timeout=120)
    actual = [int(t) for t in re.findall(rb"\bn:\s*\d+\s+pts:\s*(\d+)\s", run.stderr)]
    if actual != [a["pts"] for a in samples]:
        raise ValueError("gallery frames differ from scored timestamps")
    for i, sample in enumerate(samples):
        sample["filename"] = f"{i:02d}.png"
        with Image.open(out/sample["filename"]) as im:
            raw = sha256(im.tobytes()).hexdigest()
        if "original" in sample["boxes"] and raw != frames[indices[i]]["raw_rgb_sha256"]:
            raise ValueError("decoded sample changed")


def _gallery(samples):
    body = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>619 桌面抓碗 · 逐帧复核</title>
<style>
body{max-width:1350px;margin:3% auto;padding:0 20px;color:#172f39;background:#f4f5f1;font:16px/1.6 system-ui}
label{margin-right:18px;padding:5px;background:white} main{margin-top:20px;display:grid;gap:18px;
grid-template-columns:repeat(auto-fit,minmax(min(100%,510px),1fr))}
article{background:white;border:1px solid #d4e1df;padding:16px;border-radius:8px}
svg{display:block;width:100%;margin:9px 0} small{font-size:14px;color:#52626e}
#r:not(:checked)~main .ref,#s:not(:checked)~main .single,#t:not(:checked)~main .track,
#o:not(:checked)~main .original,#d:checked~main .same{display:none}
</style><h1>619 桌面抓碗 · 逐帧复核</h1>
<p>11 月 25 日外部录像，15 帧预选，20 帧事后抽查。点击画面查看原帧。缺框表示未给出候选。
AI 目视框仅作近似参照。没有核验脱手、层位或物理稳定。</p>
<input type="checkbox" id="r" checked><label for="r">白色虚线　目视</label>
<input type="checkbox" id="s"><label for="s">橙色　新单帧</label>
<input type="checkbox" id="t" checked><label for="t">青色　跟踪</label>
<input type="checkbox" id="o"><label for="o">紫色　旧单帧（仅预选）</label>
<input type="checkbox" id="d"><label for="d">只看新单帧与跟踪分歧</label><main>''']
    colors = dict(single="#ffac11", track="#00ffde", original="#c17aff", ref="white")
    for row in samples:
        boxes = row["boxes"]
        cls = "same" if boxes["single"] == boxes["track"] else "diff"
        title = "预选" if row["group"] == "selected" else "抽查"
        file = row["filename"]
        body.append(f'<article class="{cls}"><b>{row["pts"]/600:.3f} 秒</b> · {title} · '
                    f'{escape(row["state"])} · PTS {row["pts"]}<a href="{file}">'
                    f'<svg viewBox="0 0 1280 720"><image href="{file}" width="1280" height="720"/>')
        for name, box in dict(**boxes, ref=row["bbox_xyxy"]).items():
            if box:
                x, y, r, t = box
                dash = 'stroke-dasharray="7 7"' if name == "ref" else ""
                body.append(f'<rect class="{name}" x="{x}" y="{y}" width="{r-x}" height="{t-y}"'
                            f' stroke="{colors[name]}" stroke-width="4" fill="none" {dash}/>')
        body.append('</svg></a>' + escape(row["note"]) + '<br><small>与目视框交并比　')
        for name, label in (("original", "旧单帧"), ("single", "新单帧"), ("track", "跟踪")):
            if name in boxes:
                score = row["iou"][name]
                body.append(label + (" —" if score is None else f" {score:.2f}") + "　")
        body.append("</small></article>")
    return "\n".join(body) + "</main></html>"


def main(video, ffmpeg_dir, tracks, out):
    if sha256(video.read_bytes()).hexdigest() != VIDEO_SHA:
        raise ValueError("wrong recording")
    stream, pts = _timeline(ffmpeg_dir/"ffprobe.exe", video)
    raw, refs = tracks.read_bytes(), REFERENCE.read_bytes()
    data = json.loads(raw)
    report = _score(data, json.loads(refs), stream, pts)
    report.update(tracks_sha256=sha256(raw).hexdigest(), reference_sha256=sha256(refs).hexdigest(),
                  video_sha256=VIDEO_SHA, scope="approximate_ai_visual_spots_only", iou_threshold=.5)
    out.mkdir(parents=True, exist_ok=False)
    _extract(video, ffmpeg_dir/"ffmpeg.exe", out, report["samples"], data["frames"])
    (out/"scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    (out/"index.html").write_text(_gallery(report["samples"]), encoding="utf8")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("video", "ffmpeg-dir", "tracks", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    main(**vars(parser.parse_args()))
