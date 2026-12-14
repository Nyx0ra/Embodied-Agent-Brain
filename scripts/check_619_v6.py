"""Check the archived D3 rehearsal traces offline, without importing the host."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from scene_memory.v6_log import digest, review_prefix, review_record

ARCHIVE_SHA = "450be9c0820a6629b320fd7f11fcdfe3a89fdaaecd872bbfedc793cf1f67ba83"


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _load(archive, name):
    return json.loads(archive.read(name), object_pairs_hook=_unique)


def _case(archive, task, path, run_id, prefixes):
    plan = _load(archive, path.split("logs/")[0] + "plan.json")
    record = _load(archive, path)
    checkpoint = None
    if record["after_box_checkpoint"] is not None:
        checkpoint = _load(archive, path[:-5] + "-after-box.json")
    result = review_record(task, plan, record, run_id=run_id, checkpoint=checkpoint)
    rows = record["state"]["log"]
    if prefixes:
        for n in range(len(rows) + 1):
            partial = review_prefix(task, plan["task_id"], rows[:n], run_id=run_id)
            if n < len(rows) and partial["host_outcome"] is not None:
                raise ValueError("early terminal in archived case")
        if partial["checks"] != result["checks"]:
            raise ValueError("prefix and archived review disagree")
    result.update(source=path, rows=len(rows), sha256=sha256(archive.read(path)).hexdigest())
    return result


def _signature(result):
    # Strip only the plan-specific prefix of the two call references.
    calls = [dict(info, after_call=info["after_call"].rsplit(".", 1)[-1] if info["after_call"] else None)
             for info in result["calls"].values()]
    checks = [(item["call_id"].rsplit(".", 1)[-1], item["code"], item["status"])
              for item in result["checks"]]
    return digest([calls, checks, result["host_outcome"]])


def audit(bundle, *, prefixes=False):
    data = bundle.read_bytes()
    fingerprint = sha256(data).hexdigest()
    if fingerprint != ARCHIVE_SHA:
        raise ValueError("expected the 2026-12-14 D3619 archive")
    results = []
    with ZipFile(BytesIO(data)) as archive:
        # The table is only an index. Neither terminal labels nor scenario names
        # enter a task reviewer. After-box snapshots are not additional scenarios.
        table = archive.read("data/00_tables/scenarios.csv").decode("utf-8-sig")
        for index, row in enumerate(csv.DictReader(table.splitlines()), 1):
            task = row["任务"]
            pair = {}
            for arm in ("A", "B"):
                path = row[arm + " 日志"]
                run_id = f"{fingerprint}/{arm}/{task}/{index}"
                try:
                    pair[arm] = _case(archive, task, path, run_id, prefixes)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            results.append(dict(task=task, scenario=row["分支"], arms=pair,
                                checks_match=_signature(pair["A"]) == _signature(pair["B"])))
    if len(results) != 41 or len({r["source"] for p in results for r in p["arms"].values()}) != 82:
        raise ValueError("incomplete or duplicated pair list")
    return dict(bundle_sha256=fingerprint, synthetic=True, real_dispatch_authorized=False,
                physical_result_verified=False, prefixes_checked=prefixes, pairs=results)


def summary(report):
    pairs = report["pairs"]
    runs = [r for pair in pairs for r in pair["arms"].values()]
    checkpoints = sum(r["checkpoint_rows"] is not None for r in runs)
    matches = sum(pair["checks_match"] for pair in pairs)
    lines = ["# 619 V6 合成日志独立核验", "",
             f"共 {len(pairs)} 对场景，{len(runs)} 条主日志，另核对 {checkpoints} 份搬箱后快照。"
             f"{matches} 对的逐项判定和调用顺序一致。两组使用相同场景，不能作为独立样本相加。"]
    if report["prefixes_checked"]:
        lines.append(f"逐步读取 {sum(r['rows'] + 1 for r in runs)} 个日志前缀，包含每次回放的空前缀。")
    lines.extend(["", "宿主终态单列。冲突表示对应事实或准入条件不成立，宿主随后暂停可能正符合要求。"
                  "缺证项保留未知。已支持的项目只针对合成字段。未调用模型、执行器或仿真器，未验证物理结果。",
                  "", "逐项中文解释和原始行号见 [report.json](report.json) 的 checks 及 calls。"
                  "行号从各自 state.log 的第一个事件算起。"])
    for task in ("05", "04", "01", "02", "03"):
        subset = [p for p in pairs if p["task"] == task]
        counts = Counter(r["host_outcome"] for p in subset for r in p["arms"].values())
        lines += ["", f"## 任务 {task} · {len(subset)} 对", "",
                  "两组合计的宿主终态为 " + "，".join(f"{k} {v}" for k, v in sorted(counts.items())) + "。",
                  "", "|场景|组|宿主终态|冲突项|缺证项|", "|---|---|---|---|---|"]
        for pair in subset:
            groups = [("A、B", pair["arms"]["A"])] if pair["checks_match"] else pair["arms"].items()
            for arm, run in groups:
                def codes(status):
                    return "、".join(dict.fromkeys(c["code"] for c in run["checks"]
                                                 if c["status"] == status)) or "—"
                lines.append(f"|{pair['scenario']}|{arm}|{run['host_outcome']}|"
                             f"{codes('conflict')}|{codes('unknown')}|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--prefixes", action="store_true", help="also parse every archived prefix")
    args = parser.parse_args()
    report = audit(args.archive, prefixes=args.prefixes)
    args.out.mkdir(parents=True)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    note = summary(report)
    (args.out / "summary.md").write_text(note, encoding="utf-8")
    print("\n".join(note.splitlines()[:4]))
