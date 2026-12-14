"""Compare archived perception leads with the observation fields used in guarded V6 replays."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from scene_memory.v6_perception import adapt_m3, adapt_household
from scripts.assess_619_v6_readiness import assess
from scripts.check_619_v6 import _unique


_NEEDS = {
    "01": "逐瓶核对是否有水、可取及是否为不同实例，按同次座位与通道状态决定补水。",
    "02": "同一观察方向区分两桌、四杯及颜色顺序，等待后独立复核演示桌。",
    "03": "绑定碗、箱和设备，核对脚踏、离手、落垫及回桌后的新画面。",
    "04": "跟踪借出杯与受保护杯，确认小桌空杯、取回及倾倒时的身份和碗。",
    "05": "记录白杯初始位姿和标定，搬箱回桌后补看完整目标区、双杯及净空。",
}


def demand(cases):
    """Index fields by task and subgoal, without using answers to label images."""
    index = {task: defaultdict(set) for task in _NEEDS}
    for case in cases:
        task = case["task"]
        for run in [case["guarded"], *case["variants"].values()]:
            for request in run["requests"]:
                if request["kind"] not in ("observe", "verify_effect"):
                    continue
                fields = request["fields"]
                if (not isinstance(fields, list) or not fields
                        or not all(isinstance(f, str) and f.strip() for f in fields)
                        or len(set(fields)) != len(fields)):
                    raise ValueError("invalid observation fields")
                for field in fields:
                    index[task][field].add((request["kind"], request["subgoal_id"]))
    if not all(index.values()):
        raise ValueError("missing observation requests")
    return index


def coverage(index, m3, reference):
    """A field may have several candidate regions and still have no usable value."""
    sources = {"m3": m3, "reference": reference}
    tasks = {}
    for task, fields in index.items():
        tasks[task] = dict(next_observation=_NEEDS[task], fields={
            f: dict(requests=[dict(kind=k, subgoal_id=g) for k, g in sorted(goals)],
                    status="unknown", m3=[], reference=[])
            for f, goals in sorted(fields.items())})
    for name, data in sources.items():
        scope = "archived_m3_candidates" if name == "m3" else "archived_household_candidates"
        if (data["scope"] != scope or data["facts"] != {} or data["execution_authorized"] is not False
                or data["physical_result_verified"] is not False):
            raise ValueError("unexpected source or asserted facts")
        for i, frame in enumerate(data["frames"]):
            for box in frame["candidates"]:
                lead = dict(row=i, frame_id=frame["frame_id"], frame_seq=frame["frame_seq"],
                            label=box["label"], proposal_index=box["proposal_index"],
                            unique_in_view=box["status"] == "unique",
                            has_depth=bool(box["depth"] and box["depth"]["retained_px"] > 0))
                for task, fields in box["candidate_fields"].items():
                    for f in fields:
                        if task not in tasks or f not in tasks[task]["fields"]:
                            raise ValueError(f"unrequested lead {task}/{f}")
                        tasks[task]["fields"][f][name].append(lead)
    for row in tasks.values():
        row["requested"] = len(row["fields"])
        row["by_kind"] = {k: sum(any(r["kind"] == k for r in f["requests"])
                                 for f in row["fields"].values()) for k in ("observe", "verify_effect")}
        for name in sources:
            leads = [f[name] for f in row["fields"].values() if f[name]]
            row[name] = dict(fields_with_leads=len(leads),
                             frame_rows=sorted({v["row"] for field in leads for v in field}),
                             unique_frame_rows=sorted({v["row"] for field in leads for v in field
                                                       if v["unique_in_view"]}))
    return dict(tasks=tasks, execution_authorized=False, physical_result_verified=False,
                sources={k: {key: val for key, val in data.items() if key != "frames"}
                         for k, data in sources.items()})


def summary(result):
    lines = ["# 619 五链观察缺口", "",
             "按任务内字段名去重。观察与动作效果核验有重叠，合计取并集。各字段仍为 unknown。线索只指向值得补看的类别，不给宿主填值。",
             "两组输入独立统计。逐框索引见 coverage.json，按 row 从零查同名来源 JSON 的 frames。", ""]
    for name, title in (("m3", "自主采集"), ("reference", "历史参照")):
        stats = result["sources"][name]["summary"]
        lines.append(f"- {title} {stats['frames']} 帧，{stats['candidate_frames']} 帧有候选，"
                     f"合计 {stats['candidates']} 框。")
        for label, counts in stats["by_label"].items():
            lines.append(f"  - {label} 共 {counts['candidates']} 框，单帧唯一候选 {counts['unique_frames']} 帧。")
    depth = result["sources"]["m3"]["summary"]["boxes_with_retained_depth"]
    lines += ["", f"自主采集中 {depth} 框内有保留的深度像素。框内可能包含背景，不能确定实例位姿。",
              "", "|任务|观察|效果核验|合计|自主采集有线索的字段|历史参照有线索的字段|仍需观察|",
              "|---|---:|---:|---:|---|---|---|"]
    for task, row in result["tasks"].items():
        lead_names = [", ".join(f for f, v in row["fields"].items() if v[src]) or "无"
                      for src in ("m3", "reference")]
        counts = row["by_kind"]
        lines.append(f"|{task}|{counts['observe']}|{counts['verify_effect']}|{row['requested']}|"
                     f"{'|'.join(lead_names)}|{row['next_observation']}|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset-root", "archive", "m3-report", "reference-report", "requests", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("archive", "m3", "reference"):
        parser.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args()
    report = json.loads(args.requests.read_bytes(), object_pairs_hook=_unique)
    checked = assess(report)
    index = demand(report["cases"])
    m3 = adapt_m3(args.dataset_root, args.m3_report, archive=args.archive,
                  archive_sha256=args.archive_sha256, report_sha256=args.m3_sha256)
    reference = adapt_household(args.reference_report, report_sha256=args.reference_sha256)
    result = coverage(index, m3, reference)
    result.update(request_report_digest=checked["report_digest"], host_revision=checked["host_revision"])
    args.out.mkdir(parents=True, exist_ok=False)
    for name, payload in (("m3", m3), ("reference", reference), ("coverage", result)):
        (args.out / (name + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(summary(result), encoding="utf-8")
    print(summary(result))


if __name__ == "__main__":
    main()
