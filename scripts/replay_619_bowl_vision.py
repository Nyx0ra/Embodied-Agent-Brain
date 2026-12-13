"""Replay fixed 619 JPEGs on CPU. Keep original results distinct from appearance evidence."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from primitive_vla.memory import Memory
from scene_memory.bowl_appearance import BowlAppearance
from scene_memory.brain_skills import SelectAttemptImagesTool
from scripts.check_619_second_test import (
    ARCHIVE_SHA, PICK, deny_network, field_history, read_field_archive, require,
)

REFERENCE_ARCHIVE = "969a32ae8ff17f7647c913d32e7a329dad711a7b745c5b6cf4e54de467bb4414"
REFERENCE_MEMBER = "01_bowl-wtsx4rh4/before.jpg"
PATCH = (550, 180, 615, 215)


async def _replay_tool(session, journal, images, files, profile, attempts):
    """Reconstruct only the journal and aliases visible before each decision."""
    records = []
    with TemporaryDirectory() as work:
        memory = Memory(work)
        view = SimpleNamespace(task_id=session["task_id"], image_references={})
        agent = SimpleNamespace(memory=memory, sessions={session["id"]: view})
        tool = SelectAttemptImagesTool(agent, appearance_by_tool={PICK: profile})
        context = SimpleNamespace(session_id=session["id"], task_id=session["task_id"], call_id="offline-review")
        cursor = 0
        for attempt in attempts:
            end = next(i for i, row in enumerate(journal) if row.id == attempt["agent_outcome_id"]) - 1
            decision = journal[end]
            require(end > cursor and decision.event_type == "decision" and decision.payload["action"] == "finish",
                    "missing decision boundary")
            for event in journal[cursor:end]:
                for alias, image in images.items():
                    if image["record_id"] == event.id:
                        (memory.blobs / image["sha256"]).write_bytes(files[image["member"]])
                        view.image_references[alias] = session["image_references"][alias]
                memory.write(event)
            cursor = end
            payload = (await tool.execute({"call_id": attempt["call_id"]}, context)).payload
            require(payload["status"] == "paired", "cannot establish an unambiguous original pair")
            records.append({"call_id": attempt["call_id"], "before": payload["before"]["alias"],
                            "terminal": payload["terminal"]["alias"], "decision_id": decision.id,
                            "original_agent_status": attempt["agent_status"],
                            "original_tool_status": attempt["tool_status"], "original_effect": attempt["effect"],
                            "visual_change": payload["visual_change"]})
    return records


def replay(first, second, output, *, m3=None):
    require(sha256(first.read_bytes()).hexdigest() == REFERENCE_ARCHIVE, "unexpected reference archive")
    with ZipFile(first) as z:
        profile = BowlAppearance.from_reference(z.read(REFERENCE_MEMBER), PATCH)
    files = read_field_archive(second)
    session, journal, images, field = field_history(files)
    raw = {image["id"]: files[image["member"]] for image in images.values()}
    detections = {alias: profile(raw[row["id"]]) for alias, row in images.items()}
    records = asyncio.run(_replay_tool(session, journal, images, files, profile, field["agent_attempts"]))
    report = {"scope": "offline_exemplar_matching_only", "reference_archive": REFERENCE_ARCHIVE,
              "reference_member": REFERENCE_MEMBER, "manual_patch": PATCH, "reference_sha256": profile.reference_sha256,
              "profile_id": profile.profile_id, "second_archive": ARCHIVE_SHA, "session_id": session["id"],
              "task_id": session["task_id"], "target_mark": field["target_mark"], "retry_input": field["retry"],
              "images": detections, "attempts": records}
    if m3:
        frames = sorted(m3.glob("frame*.jpg"))
        require(len(frames) == 115, "expected original M3 results directory")
        results = [dict(file=path.name, **profile(path.read_bytes())) for path in frames]
        report["m3_unlabelled"] = dict(Counter(row["status"] for row in results))
    output.mkdir(parents=True, exist_ok=True)
    if m3:
        (output / "m3_screen.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for alias, row in images.items():
        require(alias in {f"image_{i}" for i in range(1, 8)}, "unexpected image alias")
        path = output / (alias + ".jpg")
        if path.exists():
            require(path.read_bytes() == raw[row["id"]], "existing original image differs")
        else:
            path.write_bytes(raw[row["id"]])
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "index.html").write_text(render(report), encoding="utf-8")
    return report


def render(report):
    """Display the original JPEGs with switchable pixel-box annotations."""
    def picture(alias):
        row = report["images"][alias]
        w, h = row["width"], row["height"]
        label = {"unique": "唯一外观候选", "ambiguous": "多个候选", "poor_quality": "图像或候选不完整",
                 "not_detected": "未匹配到候选"}[row["status"]]
        boxes = []
        for candidate in row["candidates"]:
            x, y, right, bottom = candidate["bbox_xyxy"]
            boxes.append(f'<rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}"/>')
        return (f'<figure><div><img alt="{alias}" src="{alias}.jpg">'
                f'<svg class="{row["status"]}" viewBox="0 0 {w} {h}">{"".join(boxes)}</svg></div>'
                f'<figcaption>{alias} · {label}</figcaption></figure>')

    sections = []
    for i, attempt in enumerate(report["attempts"], 1):
        change = attempt["visual_change"]
        evidence = change["evidence"]
        title = "首次执行" if i == 1 else "人工要求重试"
        status = {"changed": "候选位置变化", "unchanged": "候选中心接近", "uncertain": "位移未知"}[change["status"]]
        note = "缺少可比较的唯一候选或稳定背景。"
        if "delta_xy_px" in evidence:
            dx, dy = evidence["delta_xy_px"]
            note = f"中心位移 Δx {dx:+.1f} px，Δy {dy:+.1f} px。坐标原点在左上角。"
        sections.append(f'<section><h2>{title} · {status}</h2><main>{picture(attempt["before"])}'
                        f'{picture(attempt["terminal"])}</main><p>{note} 原 Agent 结论为 '
                        f'{escape(attempt["original_agent_status"])}。目标区结果未知。</p></section>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>619 抓碗 · 离线回放</title>
<style>
body{font:16px/1.6 "Microsoft YaHei",sans-serif;color:#192c38;background:#f0f4f5;max-width:1080px;margin:auto;padding:24px}
h1,h2,p{margin:8px 0}h1{font-size:28px}h2{font-size:20px}p,figcaption{color:#3c5564}
section{padding:16px 24px;background:white;border-radius:14px;margin:16px 0}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0}figure div{position:relative}
img{display:block;width:100%}svg{position:absolute;inset:0;width:100%;height:100%;fill:none;stroke:#ffd463;stroke-width:3}
.unique{stroke:#2fffd1}#boxes:not(:checked)~section svg{display:none}a{color:#15615b}
@media(max-width:680px){main{grid-template-columns:1fr}body{padding:8px}}
</style><body><h1>619 抓碗 · 同次动作前后图</h1>
<p>2026 年 11 月 25 日头部相机原图。左为执行前，右为同轮最新观察。用 11 月 23 日人工选定的色块匹配外观。框只表示二维候选。</p>
<input type="checkbox" id="boxes" checked><label for="boxes">显示候选框</label>
""" + "".join(sections) + """<p>两帧无法证明抓起、释放或进入指定区域。此处保留原任务判断。</p>
<a href="report.json">逐帧结果与来源</a></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--m3", type=Path)
    args = parser.parse_args()
    sys.addaudithook(deny_network)
    report = replay(args.first, args.second, args.out, m3=args.m3)
    for row in report["attempts"]:
        print(row["call_id"], row["before"], row["terminal"], row["visual_change"]["status"],
              row["visual_change"]["evidence"].get("delta_xy_px"))
    print(report.get("m3_unlabelled", {}))


if __name__ == "__main__":
    main()
