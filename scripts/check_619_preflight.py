"""Check the five literal commands, archived plans and guarded replay coverage offline."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from scene_memory.v6_exchange import V6Exchange
from scene_memory.v6_joint import EvidenceTaskRun, REVISION
from scene_memory.v6_log import GOALS
from scene_memory.v6_preflight import preflight
from scripts.assess_619_v6_readiness import assess
from scripts.check_619_demo_routes import block_network, read_instructions
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.replay_619_v6_host import checkout


def audit(html, archive, report):
    checkout()
    commands = read_instructions(html)
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected rehearsal archive")
    replay = json.loads(report.read_bytes())
    assess(replay)
    tasks = {}
    with ZipFile(BytesIO(raw)) as bundle:
        for task, command in zip(GOALS, commands):
            plan = _load(bundle, f"data/05_host/A/{task}/plan.json")
            port = V6Exchange(EvidenceTaskRun(plan, plan["task_id"]), run_id="check-" + task)
            result = preflight(port, command)
            if result["request"]["kind"] != "observe" or result["request"] != port.next()["request"]:
                raise ValueError("first observation mismatch")
            previews = {(q["subgoal_id"], q["skill"]) for case in replay["cases"] if case["task"] == task
                        for run in (case["guarded"], *case["variants"].values())
                        for q in run["requests"] if q["kind"] == "skill_preview"}
            for row in result["actions"]:
                row["preview_in_replay"] = (row["goal"], row["skill"]) in previews
            tasks[task] = result
    return dict(revision=REVISION, archive_sha256=ARCHIVE_SHA, tasks=tasks,
                external_services_supplied=False, execution_authorized=False, physical_result_verified=False)


def summary(report):
    lines = ["# 619 五链执行前检查", "",
             "仅检查本地口令、计划、检查点恢复和首次请求。未提供现场服务注册表，接口连接状态待核实。",
             "回放列仅计指定记录中出现的动作预览，不表示动作完成或真机可执行。", "",
             "| 任务 | 首次观察 | 额外前提 | 记录中的动作预览 | 未覆盖 |",
             "|---|---|---|---|---|"]
    for task, row in report["tasks"].items():
        needs = row["observation"]
        gaps = [a["skill"] for a in row["actions"] if not a["preview_in_replay"]]
        n = len(row["actions"])
        lines.append(f"| {task} | {needs['observe']} | {', '.join(needs['prerequisites']) or '无'} "
                     f"| {n-len(gaps)}/{n} | {', '.join(gaps) or '无'} |")
    for task, row in report["tasks"].items():
        lines.extend(["", "## " + task, "", "首次请求字段为 " + ", ".join(row["request"]["fields"]), ""])
        for action in row["actions"]:
            lines.append(f"- {action['skill']} 需要 " + ", ".join(action["required"]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.addaudithook(block_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("html", "archive", "report", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.html, args.archive, args.report)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "review.md").write_text(summary(result), encoding="utf-8")
