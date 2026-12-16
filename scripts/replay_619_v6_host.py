"""Replay pre-recorded replies through the pinned TaskRun and our optional evidence checks."""
import argparse
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from sgtp.v6.long_task import host
from scene_memory.v6_joint import EvidenceTaskRun, REVISION, provider_request
from scene_memory.v6_log import digest, review_snapshot
from scripts.check_619_demo_routes import block_network
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.fixture_619_joint import placement_policy, reply_for, supplement, water_rows
from scripts.fixture_619_transfer_cleanup import after_wait, desk_return, variants


def checkout():
    root = Path(host.__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise ValueError("expected clean public 85e3e60 checkout")


def _pairs(rows):
    """Only reconstruct responses to the recorded request. Ignore summaries and task labels."""
    request = None
    for row in rows:
        event = row["event"]
        if event == "request":
            request = row["request"]
        if event not in ("observation", "observation_rejected", "controller_reply"):
            continue
        if event == "observation":
            reply = dict(task_id=request["task_id"], subgoal_id=row["subgoal"], usable=True,
                         facts=deepcopy(row["observed"]), **{k: row[k] for k in (
                             "call_id", "after_call", "scene_version", "frame_id", "session", "frame_seq")})
        else:
            reply = deepcopy(row["reply"])
        yield request, reply


def _compatible(current, original):
    # An extension can ask for more evidence, but cannot borrow a receipt
    # belonging to another call, action, target, coordinate or destination.
    if current.get("execution_authorized") is not False or current.get("kind") != original["kind"]:
        return False
    current = provider_request(current)
    if current.get("kind") == "skill_preview":
        return all(digest(current.get(k)) == digest(original.get(k)) for k in (
            "task_id", "call_id", "subgoal_id", "scene_version", "after_call", "kind", "skill",
            "target", "parameters"))
    return all(current.get(k) == original.get(k) for k in (
        "task_id", "call_id", "subgoal_id", "scene_version", "after_call", "kind", "attempt")
    ) and set(original["fields"]) <= set(current["fields"])


def _reopen(run):
    saved = json.loads(json.dumps(run.snapshot(), ensure_ascii=False, allow_nan=False))
    return type(run).resume(run.plan, saved)


def _summary(run, decision):
    state = run.state
    previews = [r["request"]["skill"] for r in state["log"]
                if r["event"] == "request" and r["request"]["kind"] == "skill_preview"]
    requests = [dict(provider_request(r["request"]), input_frame=r["input_frame"], reason=r["reason"])
                for r in state["log"] if r["event"] == "request"]
    return dict(next=decision, requests=requests, done=state["done"], verified=state["actions_verified"],
                previews=previews, checks=state.get("guard_checks", []),
                journal_sha256=digest(state["log"]))


def replay(task, plan, record, *, guarded=False, additions=None):
    policy = placement_policy() if task == "05" and additions else None
    run = (EvidenceTaskRun(plan, plan["task_id"], placement_policy=policy)
           if guarded else host.TaskRun(plan, plan["task_id"]))
    for index, (original, reply) in enumerate(_pairs(record["state"]["log"]), 1):
        decision = run.next()
        if not _compatible(decision, original):
            if not guarded:
                raise ValueError(f"unmodified host diverged at call {index}")
            return run, decision
        if additions and index in additions:
            if "facts" not in reply or reply["facts"].keys() & additions[index].keys():
                raise ValueError("supplements may only add independently specified missing fields")
            reply["facts"].update(deepcopy(additions[index]))
        run.accept(reply)
        run = _reopen(run)
    decision = run.next()
    if not guarded and (decision != record["next"] or digest(run.state["log"]) != digest(record["state"]["log"])):
        raise ValueError("native replay changed the terminal decision or the archived journal")
    return run, decision


def _continue_water(run):
    s = run.state
    run.clarify_water("zone-C", task_id=s["task_id"], after_call=s["after_call"], frame_id=s["frame_id"])
    for kind, facts in water_rows():
        run = _reopen(run)
        request = run.next()
        if request.get("skill", request["kind"]) != kind:
            raise ValueError("water continuation departed from supplied evidence")
        if kind == "place_water" and (request["parameters"] != {"region": "zone-C"}
                                      or request["target"] != "bottled_water"):
            raise ValueError("mismatched water proposal")
        run.accept(reply_for(provider_request(request), facts, run.state["frame_seq"] + 1))
    run = _reopen(run)
    return run, run.next()


def _counterfactuals(task, plan, scenario):
    # These are supplemental inputs, never facts attributed to the original archive.
    calls = (4, 7, 9) if task == "05" else (1, 3, 5, 6, 8)
    full = {i: supplement(task, i, plan["task_id"], white=scenario == "missing_white") for i in calls}
    if scenario == "not_empty":
        # This is an explicit synthetic measurement at the small table.
        # Never copy the cup state from a later observation into call 003.
        yield "early_nonempty", {1: full[1], 3: dict(full[3], cup_empty=False)}, "paused"
        return
    yield "supplemented", full, "simulation_complete"
    if task == "05":
        for title, index, changes, expected in (
                ("return_missing", 7, dict(settled_at_desk=None), "observe"),
                ("cable", 7, dict(cable_in_zone=True), "paused"),
                ("white_motion", 9, dict(protected_stationary=False), "paused"),
                ("motion_missing", 9, dict(protected_stationary=None), "verify_effect")):
            altered = deepcopy(full)
            altered[index].update(changes)
            yield title, altered, expected
        altered = deepcopy(full)
        altered[9]["cups"][0]["clearance_m"] = .01
        yield "grasp_blocked", altered, "paused"
    else:
        for title, index, changes, expected in (
                ("empty_unknown", 3, dict(cup_empty=None), "observe"),
                ("nonempty", 3, dict(cup_empty=False), "paused"),
                ("wrong_return", 5, dict(used_cup_id="other"), "paused"),
                ("protected_replaced", 6, dict(protected_cup_id="other"), "paused"),
                ("tilted_other", 8, dict(used_cup_id="other"), "paused")):
            altered = deepcopy(full)
            altered[index].update(changes)
            yield title, altered, expected


def _continue(run, end, mode, scenario):
    """Supply new, separately authored inputs only after a matching guarded request."""
    if run.task == "02":
        if end["kind"] != "paused":
            raise ValueError("missing busy-table pause")
        run = _reopen(run)
        s = run.state
        run.recheck_old_table(task_id=s["task_id"], after_call=s["after_call"], frame_id=s["frame_id"])
        rows = after_wait(s["task_id"], mode)
        run = _reopen(run)
        end = run.next()
    else:
        fresh = desk_return(closed=scenario == "closed")
        rows = [("observe", fresh)]
        if mode == "equipment_moved":
            fresh["equipment_unchanged"]["e1"] = False
        if mode in ("occluded", "reinspect"):
            rows = [("observe", dict(fresh, zone_visible=False))]
            if mode == "reinspect":
                rows.append(("observe", fresh))
    for kind, facts in rows:
        if end.get("skill", end["kind"]) != kind or end["subgoal_id"] != (
                "clear" if run.task == "02" else "box"):
            raise ValueError(f"unexpected continuation {mode}: {end}")
        if kind == "store_old_cup" and end["target"] != "long." + run.state["observations"]["old_cups"][0]:
            raise ValueError("foreign cup")
        if run.task == "03" and "equipment_reference" not in end["fields"]:
            raise ValueError("missing return-to-desk request")
        run.accept(reply_for(provider_request(end), facts, run.state["frame_seq"] + 1))
        run = _reopen(run)
        end = run.next()
    return run, end


def _variants(task, plan, scenario):
    if task in ("02", "03"):
        yield from variants(task, plan["task_id"], scenario)
    elif (task == "05" and scenario == "nominal") or (
            task == "04" and scenario in ("nominal", "missing_white", "not_empty")):
        for key, extra, expected in _counterfactuals(task, plan, scenario):
            yield key, extra, None, expected


def compare(bundle):
    checkout()
    raw = bundle.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("expected December 14 archive")
    cases = []
    with ZipFile(BytesIO(raw)) as z:
        rows = csv.DictReader(z.read("data/00_tables/scenarios.csv").decode("utf-8-sig").splitlines())
        for row in rows:
            task, scenario = row["任务"], row["分支"]
            for arm in ("A", "B"):
                path = row[arm + " 日志"]
                plan = _load(z, path.split("logs/")[0] + "plan.json")
                record = _load(z, path)
                baseline, decision = replay(task, plan, record)
                result = dict(source=path, task=task, scenario=scenario, arm=arm,
                              native=_summary(baseline, decision), variants={})
                cases.append(result)
                guarded, next_req = replay(task, plan, record, guarded=True)
                result["guarded"] = _summary(guarded, next_req)
                review_snapshot(task, plan, guarded.snapshot(), run_id=path)
                if task == "05" and scenario == "restore":
                    checkpoint = _load(z, path[:-5] + "-after-box.json")
                    if record["after_box_checkpoint"] != checkpoint["sha256"]:
                        raise ValueError("wrong checkpoint")
                    warm = EvidenceTaskRun.from_native(plan, checkpoint)
                    fresh = warm.next()
                    if fresh["kind"] != "observe" or fresh["subgoal_id"] != "stage":
                        raise ValueError("missing fresh observation after restored box")
                    result["from_checkpoint"] = _summary(warm, fresh)
                if task == "01" and scenario == "nominal":
                    if _reopen(baseline).next() != decision:
                        raise ValueError("unexpected native continuation")
                    warm = EvidenceTaskRun.from_native(plan, baseline.snapshot())
                    continued, end = _continue_water(warm)
                    if end["kind"] != "simulation_complete" or continued.state["actions_verified"][:3] != result["native"]["verified"]:
                        raise ValueError("lost verified seats")
                    review_snapshot(task, plan, continued.snapshot(), run_id=path)
                    result["variants"]["clarified"] = _summary(continued, end)
                for key, additions, mode, expected in _variants(task, plan, scenario):
                    # Offer both hosts identical supplements on common calls.
                    control, original = replay(task, plan, record, additions=additions)
                    run, end = replay(task, plan, record, guarded=True, additions=additions)
                    if mode:
                        run, end = _continue(run, end, mode, scenario)
                    if end["kind"] != expected:
                        raise ValueError(f"{path} {key} expected {expected}, got {end} {run.state['guard_checks']}")
                    review_snapshot(task, plan, run.snapshot(), run_id=path)
                    result["variants"][key] = dict(_summary(run, end), control=_summary(control, original))
    return dict(host_revision=REVISION, archive_sha256=ARCHIVE_SHA, synthetic=True,
                physical_result_verified=False, real_dispatch_authorized=False, cases=cases)


def summary(report):
    cases = report["cases"]
    count = sum(len(c["variants"]) for c in cases)
    lines = ["# 619 · V6 实际宿主离线对照", "",
             f"公开版 {REVISION[:7]} 共重读 {len(cases)} 条主日志，原宿主事件序列和终态与存档一致。"
             "A、B 使用同一组场景。每次回件后均通过 JSON 快照重开。", "",
             f"另列 {count} 条合成补证及异常分支。计数包括同一场景的两组回放，不能据此估计成功率。"
             "所有动作均为离线预览。", "",
             "## 各任务的分支计数", "",
             "|任务|原日志|合成分支|离线完成|暂停|待补观察|待核效果|",
             "|---|---|---|---|---|---|---|"]
    for task in sorted({c["task"] for c in cases}):
        group = [c for c in cases if c["task"] == task]
        kinds = [v["next"]["kind"] for c in group for v in c["variants"].values()]
        lines.append(f"|{task}|{len(group)}|{len(kinds)}|{kinds.count('simulation_complete')}|"
                     f"{kinds.count('paused')}|{kinds.count('observe')}|{kinds.count('verify_effect')}|")
    lines.extend(["", "## 仅使用原始回件", "",
             "原始回放仅提供当步回件。接入核验后，新增观察字段若在原件中缺失，保留未知。"
             "遇到不匹配的请求立即停止提供旧回件。表格记录此处或最终的请求。", "",
             "|任务|场景|组|原宿主|接入后|已提出技能数变化|", "|---|---|---|---|---|---|"])
    for case in cases:
        if "guarded" in case:
            old, new = case["native"], case["guarded"]
            lines.append(f"|{case['task']}|{case['scenario']}|{case['arm']}|{old['next']['kind']}|"
                         f"{new['next']['kind']}|{len(old['previews'])} → {len(new['previews'])}|")
    lines.extend(["", "## 单列的合成补证和反例", "",
                  "补证样例采用预先指定的示例身份、位置、容差和回执。动作均为预览，未产生物理结果。"
                  "下表只展示 A 组，B 组和逐项原因见 [完整结果](report.json)。", "",
                  "02–05 的共同调用向两个版本提供相同的补充字段，原宿主会过滤未请求字段。01 从原宿主暂停快照接续。"
                  "02 等待后和 03 回桌后的新回件仅给提出对应请求的接入版。"
                  "05 的 restore 另从原始搬箱快照重开，仅请求查看桌面。", "",
                  "|任务|场景|变更|原宿主 → 接入后|技能预览次数|接入后的预览|", "|---|---|---|---|---|---|"])
    for case in cases:
        if case["arm"] == "A":
            for name, result in case["variants"].items():
                old = result.get("control", case["native"])
                lines.append(f"|{case['task']}|{case['scenario']}|{name}|"
                             f"{old['next']['kind']} → {result['next']['kind']}|"
                             f"{len(old['previews'])} → {len(result['previews'])}|"
                             f"{' → '.join(result['previews']) or '无'}|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(block_network)
    report = compare(args.archive)
    args.out.mkdir(parents=True)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    (args.out / "summary.md").write_text(summary(report), encoding="utf-8")
    print(len(report["cases"]), "native traces matched")
