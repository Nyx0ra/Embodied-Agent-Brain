"""Replay fixed, unlabelled tabletop media with a local CPU detector."""
import argparse
import asyncio
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


MEDIA = (
    ("image32.jpeg", None), ("image72.jpeg", None), ("image74.jpg", None),
    ("image81.gif", 0), ("image81.gif", 45), ("image81.gif", 89),
    ("image82.gif", 40), ("image82.gif", 56), ("image82.gif", 79),
    ("image83.gif", 0),
)
ARCHIVE = tuple((f"image_{i}.jpg", None) for i in (2, 4, 5, 7))
EXTRA = (("image80.gif", 0), ("image80.gif", 30), ("image80.gif", 60), ("image80.gif", 89),
         ("image81.gif", 20), ("image81.gif", 65), ("image82.gif", 0), ("image82.gif", 25),
         ("image83.gif", 30), ("image83.gif", 60))
LABELS = {"bowl": "碗", "cup": "杯", "bottle": "瓶"}
STATUS = {"unique": "稳定候选", "poor_quality": "证据不足",
          "ambiguous": "有歧义", "not_detected": "未检出"}


def _image(source, index):
    """Preserve still bytes even when their file suffix disagrees with the encoding."""
    with Image.open(BytesIO(source)) as image:
        if index is None:
            return source, {"JPEG": "jpg", "PNG": "png"}[image.format], image.size
        if image.format != "GIF" or not 0 <= index < image.n_frames:
            raise ValueError("invalid GIF frame")
        image.seek(index)
        stream = BytesIO()
        image.convert("RGB").save(stream, format="PNG")
        return stream.getvalue(), "png", image.size


def _review_attempts(second, frames):
    """Let the host select its own image IDs at the original decision boundaries."""
    from scripts.check_619_second_test import field_history, read_field_archive
    from scripts.replay_619_bowl_vision import _replay_tool

    cache = {r["image_sha256"]: r["results"]["bowl"] for r in frames if r["source"].startswith("archive/")}
    files = read_field_archive(second)
    session, journal, images, field = field_history(files)
    return asyncio.run(_replay_tool(session, journal, images, files, lambda data: cache[sha256(data).hexdigest()],
                                    field["agent_attempts"]))


def replay(detector, *, model, out, media=None, archive=None, second=None, m3=None):
    if m3 is not None:
        if any(arg is not None for arg in (media, archive, second)):
            raise ValueError("run the M3 screen separately")
        names = [(path.name, None) for path in sorted(m3.glob("frame*.jpg"))]
        if len(names) != 115:
            raise ValueError("expected 115 M3 RGB frames")
        groups = [("M3", m3, names)]
    else:
        if not media or not archive:
            raise ValueError("provide both --media and --archive, or --m3")
        groups = [("media", media, MEDIA), ("archive", archive, ARCHIVE), ("extra", media, EXTRA)]
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use an empty output directory to preserve earlier evidence")
    report = {"scope": "unlabelled_m3_screen" if m3 else "unlabelled_development_replay", "gif_index_base": 0,
              "model_sha256": sha256(model.read_bytes()).hexdigest(), "frames": []}
    for group, folder, inputs in groups:
        for name, frame in inputs:
            original = (folder / name).read_bytes()
            data, suffix, (w, h) = _image(original, frame)
            digest = sha256(data).hexdigest()
            slot = out / "frames" / f"{len(report['frames'])+1:02d}"
            slot.mkdir(parents=True)
            path = slot / ("input." + suffix)
            path.write_bytes(data)
            raw = slot / "raw"
            results = detector.inspect(data, raw_dir=raw)
            for label in LABELS:
                result = results[label]
                if (result["image_sha256"] != digest or result["model_sha256"] != report["model_sha256"]
                        or result["target_label"] != label or (result["width"], result["height"]) != (w, h)):
                    raise ValueError("detector provenance differs from replay inputs")
            hashes = {p.relative_to(out).as_posix(): sha256(p.read_bytes()).hexdigest()
                      for p in sorted(raw.rglob("*")) if p.is_file()}
            row = dict(source=f"{group}/{name}", source_sha256=sha256(original).hexdigest(),
                       gif_frame=frame, image=path.relative_to(out).as_posix(), image_sha256=digest,
                       width=w, height=h, raw_sha256=hashes, results=results)
            report["frames"].append(row)
            (slot / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            print(slot.name, name, frame, {key: results[key]["status"] for key in LABELS}, flush=True)
    if second:
        report["attempts"] = _review_attempts(second, report["frames"])
        for attempt in report["attempts"]:
            print(attempt["before"], attempt["terminal"], attempt["visual_change"]["status"])
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out / "index.html").write_text(render(report), encoding="utf-8")
    return report


def _card(row):
    title = escape(row["source"])
    if row["gif_frame"] is not None:
        title += f' · 第 {row["gif_frame"]} 帧'
    image = escape(row["image"])
    boxes, details = [], []
    for key, name in LABELS.items():
        result = row["results"][key]
        status = result["status"]
        scores = []
        for item in result["candidates"] + result.get("weak_proposals", []):
            weak = item in result.get("weak_proposals", [])
            line = "hint weak" if weak else ("stable" if status == "unique" else "weak")
            x, y, right, bottom = item["bbox_xyxy"]
            score = f'{item["score"]:.3f}'
            scores.append(("低分 " if weak else "") + score)
            note = "低分备选" if weak else STATUS[status]
            boxes.append(f'<rect class="{key} {line}" x="{x}" y="{y}" width="{right-x}" height="{bottom-y}">'
                         f'<title>{name} · {note} · {score}</title></rect>')
        note = {"insufficient_context": "需扩大视野", "edge_or_small": "贴边或过小",
                "conflicting_category": "类别冲突", "weak_or_inconsistent": "低分或两次不一致",
                "multiple_candidates": "多个候选", "weak_only": "仅有低分备选"}.get(result["reason"], STATUS[status])
        details.append(f'<li title="{escape(result["reason"])}"><b class="{key}">{name}</b>'
                       f'{note} <small>{" / ".join(scores)}</small></li>')
    return (f'<article id="frame-{Path(image).parent.name}"><h2><a href="{image}">{title}</a></h2>'
            f'<div class="photo"><img loading="lazy" width="{row["width"]}" height="{row["height"]}" src="{image}" alt="{title}">'
            f'<svg viewBox="0 0 {row["width"]} {row["height"]}">{"".join(boxes)}</svg></div>'
            f'<ul>{"".join(details)}</ul></article>')


def render(report):
    summary = "<p>前 14 帧用于开发，extra 为规则调整后另选的同源片段。GIF 帧号从 0 开始。</p>"
    if report.get("scope") == "unlabelled_m3_screen":
        summary = "<p>M3 115 帧逐帧筛查。多帧可能重复看到同一处，帧数不能充当物体数。</p>"
    for label, name in LABELS.items():
        links = []
        for row in report["frames"]:
            result = row["results"][label]
            if result["status"] == "unique" or result["reason"] == "insufficient_context":
                key = Path(row["image"]).parent.name
                title = "需扩大视野" if result["reason"] == "insufficient_context" else "稳定候选"
                links.append(f'<a href="#frame-{key}">{key} {title}</a>')
        if links:
            summary += f'<p>{name} · {"　".join(links)}</p>'
    for attempt in report.get("attempts", []):
        change = attempt["visual_change"]
        verdict = {"changed": "候选位置变化", "unchanged": "候选位置接近", "uncertain": "位置变化未知"}
        summary += (f'<p>11 月 25 日 {escape(attempt["before"])} → {escape(attempt["terminal"])} · '
                    f'{verdict[change["status"]]}。原 Agent 判失败，放置结果未知。</p>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>桌面寻物 · 语义候选回放</title>
<style>
body{max-width:1180px;margin:auto;padding:24px;background:#f3f5f8;color:#10253a;font:16px/1.6 "Microsoft YaHei",sans-serif}
h1,h2,p{margin:6px 0}h1{font-size:26px}h2{font-size:16px}p,small{color:#526579}a{color:#194e6c}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:16px;margin-top:16px}
article{background:white;padding:8px 16px;border-radius:12px}label{margin-right:18px}ul{list-style:none;padding:0;margin:8px 0}
li{overflow-wrap:anywhere}b{padding:0 6px;border-radius:4px;margin-right:10px;background:var(--ink);color:#092536}
.photo{position:relative}img{width:100%;height:auto;display:block}svg{position:absolute;inset:0;width:100%;height:100%;fill:none}
.bowl{--ink:#39e7bf}.cup{--ink:#ffcb49}.bottle{--ink:#dbabff}
rect{stroke:var(--ink);stroke-width:3;vector-effect:non-scaling-stroke;filter:drop-shadow(0 0 1px #13222c)}
.weak{stroke-dasharray:6 4;stroke-width:2}
.hint{stroke-dasharray:2 6;opacity:.8}
#hints:not(:checked)~main .hint{display:none}
#boxes:not(:checked)~main svg,#weak:not(:checked)~main .weak{display:none}
</style><body><h1>桌面寻物 · 语义候选回放</h1>
<p>开发样例缺少独立标注，仅供检查。未检出仍可能存在目标。单帧候选不能确认跨帧实物身份。</p>
<p>实线表示原图与镜像下都稳定的单个候选，虚线表示待核，点线表示低分备选。分数显示两者中的较高值。</p>
""" + summary + """
<input id="boxes" type="checkbox" checked><label for="boxes">显示候选框</label>
<input id="weak" type="checkbox" checked><label for="weak">包含待复核框</label>
<input id="hints" type="checkbox"><label for="hints">显示低分备选</label>
<a href="report.json">逐帧结果与来源</a><main>""" + "".join(map(_card, report["frames"])) + "</main></body></html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "media", "archive", "out", "second", "m3"):
        parser.add_argument("--" + name, type=Path, required=name in ("model", "out"))
    args = parser.parse_args()
    from scene_memory.tabletop_semantics import TabletopDetector

    replay(TabletopDetector(args.model), **vars(args))


if __name__ == "__main__":
    main()
