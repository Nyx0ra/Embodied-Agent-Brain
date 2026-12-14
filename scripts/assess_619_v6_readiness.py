"""Summarize five-task 619 replay evidence without running a host, model or robot."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scene_memory.v6_log import GOALS, MISSING_WATER_REGION, digest
from scripts.check_619_v6 import ARCHIVE_SHA, _unique
from scripts.fixture_619_transfer_cleanup import variants


_REVISION = "85e3e602078a6779d785bd8dd86eefca2ec2aeaa"
_SCENARIOS = {
    "01": "nominal one_seated full route aisle",
    "02": "nominal matching middle_busy in_use not_ready ambiguous_tables",
    "03": "nominal closed ambiguous_carton no_bin lid_open loaded mat_busy",
    "04": "nominal missing_white on_long both_present unknown_long no_cup not_empty",
    "05": ("nominal loaded mat_busy cable occluded stale duplicate retake no_accept no_return "
           "unstable lost unverified_box wrong_white white_moved restore"),
}
_LABEL = {"simulation_complete": "离线完成", "paused": "暂停", "observe": "待观察",
          "verify_effect": "待核效果", "query_call": "查原调用"}
_BLOCKERS = {
    "01": (MISSING_WATER_REGION, "摆水区域未确认"),
    "02": ("cup_inventory_unknown", "两桌杯子实例清单缺证"),
    "03": ("missing_bowl_stable", "关屉前缺碗放稳证据"),
    "04": ("missing_departure_id", "出发时缺保护杯 ID"),
    "05": ("missing_bound_placement_policy", "缺少绑定白杯初始帧的摆放配置，单靠补拍不能解决"),
}
# These are interface proposals. Observed paths and counts come from the input report.
_GUIDE = {
    "01": dict(name="座位与饮水", example=("nominal", "clarified"),
               mechanism="澄清与原暂停绑定，保留已核座位并复看座位、通道及瓶数。",
               gap="核对现场区域标识与任务区域的一一对应。",
               host="澄清回传 task_id、after_call、暂停 frame_id 和区域，保留原重试预算。",
               field="感知方给出座位朝向、通道、摆水空位和实际瓶数，执行方提供放稳记录。",
               sample="三次摆椅后暂停的快照、位置澄清和紧接着的一帧新观察。",
               criterion="三座仍合格时只补缺少的水瓶。区域、计数或通道冲突时不重复摆椅。"),
    "02": dict(name="换桌与收杯", example=("in_use", "cleared"),
               mechanism="两桌实例分开绑定，逐步核对换位，长桌有人时保留已完成布局。",
               gap="核对统一观察方向和从演示就绪到收杯的未变证据是否连续。",
               host="保留两桌 ID、viewpoint_id 和就绪观察号，等待结束后重新请求两桌观察。",
               field="感知方给出两桌四杯的实例、槽位和观察方向，动作方提供移动对象记录及期间变化。",
               sample="初次两桌观察、演示就绪和有人暂停的记录，再加一次等待后的复看。",
               criterion="无人且未变才收长桌杯，换位不重发。同色换杯或期间变动时停止。"),
    "03": dict(name="会后清桌", example=("nominal", "await_return"),
               mechanism="关屉前检查放稳与撤手，核对投放顺序和双手搬箱，落垫后另看桌面。",
               gap="将脚踏时序、搬箱前设备清单与回桌新帧按同次调用关联。",
               host="为投放和落垫分别保留回件，落垫确认后单独请求回桌观察。",
               field="执行方提供撤手、开盖后释放、松踏站稳和双手持箱证据。感知方复查遮挡区及各设备。",
               sample="关屉前的 bowl_stable 与 hands_clear。后段另给落垫回件及关联搬箱前画面的回桌新帧。",
               criterion="缺撤手证据时不关屉。落垫只确认搬箱，复看设备与桌面通过后才结束。"),
    "04": dict(name="借杯与倾倒", example=("not_empty", "early_nonempty"),
               mechanism="记录保护杯，取回前核空，倾倒前后核对同一目标和保护杯。",
               gap="确认相机切换、遮挡和回桌后的实例关联，并检查倾倒动作过程。",
               host="出发帧带 home_ids，小桌同帧带 small_ids、cup_empty 和搬运许可。",
               field="感知方给出目标与保护杯的实例和杯内状态，执行方提供持杯、倾倒与放回记录。",
               sample="出发时留桌杯身份及小桌目标观察，含一次明确非空或空杯未知的回件。",
               criterion="明确非空时取回预览为零，未知先补看。取回后身份冲突时不倾倒。"),
    "05": dict(name="搬箱与摆杯", example=("nominal", "return_missing"),
               mechanism="搬箱后复看，检查桌面净空和杯子位置，核对动作期间白杯未动。",
               gap="先确定桌面坐标系、目标区、抓取方向、误差和净空阈值，绑定初始白杯 ID 与画面。",
               host="保留搬箱后快照，复看使用原搬箱号并传回控制接收、回桌及停稳状态。",
               field="控制方给出接收与停稳记录。感知方给出双杯、线缆、净空、位置误差和白杯过程证据。",
               sample="初始白杯参照及配置、005 搬箱后快照、007 回桌观察，保留原号和画面关联。",
               criterion="未停稳先补看，有线缆暂停。落杯和白杯期间未动均有证据才确认效果。"),
}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _expected(task, scenario, task_id):
    if task in ("02", "03"):
        return {key: end for key, _, _, end in variants(task, task_id, scenario)}
    if task == "04" and scenario == "not_empty":
        return {"early_nonempty": "paused"}
    if scenario != "nominal" and (task, scenario) != ("04", "missing_white"):
        return {}
    if task == "01":
        return {"clarified": "simulation_complete"}
    if task == "04":
        return dict(supplemented="simulation_complete", empty_unknown="observe", nonempty="paused",
                    wrong_return="paused", protected_replaced="paused", tilted_other="paused")
    return dict(supplemented="simulation_complete", return_missing="observe", cable="paused",
                white_motion="paused", motion_missing="verify_effect", grasp_blocked="paused")


def _decision(task, task_id, run):
    decision, requests = run["next"], run["requests"]
    kind = decision["kind"]
    _require(kind in _LABEL and decision["execution_authorized"] is False and decision["task_id"] == task_id
             and re.fullmatch("[0-9a-f]{64}", run["journal_sha256"]), "unexpected scope or decision")
    _require(isinstance(requests, list) and requests and task_id and isinstance(task_id, str), "empty run")
    actions = {}
    for number, req in enumerate(requests, 1):
        _require(req["task_id"] == task_id and req["call_id"] == f"{task_id}.{number:03}"
                 and req["execution_authorized"] is False and req["subgoal_id"] in GOALS[task]
                 and req["kind"] in ("observe", "verify_effect", "skill_preview"), "invalid request")
        if req["kind"] == "skill_preview":
            _require(req["skill"] in GOALS[task][req["subgoal_id"]], "foreign skill")
            actions[req["call_id"]] = req["skill"]
    _require(run["previews"] == list(actions.values()) and run["verified"] == list(actions)[:len(run["verified"])],
             "invalid action history")
    for check in run["checks"]:
        _require(check["call_id"] in {req["call_id"] for req in requests}
                 and (check["verdict"] is None or type(check["verdict"]) is bool), "unlinked check")
    if kind in ("simulation_complete", "paused"):
        _require(decision["completed"] == run["done"], "inconsistent progress")
    else:
        _require(decision["call_id"] == requests[-1]["call_id"] and requests[-1]["kind"] ==
                 ("skill_preview" if kind == "query_call" else kind), "unlinked pending request")
    if kind == "simulation_complete":
        _require(set(run["done"]) == set(GOALS[task]) and len(run["done"]) == len(GOALS[task])
                 and run["verified"] == list(actions)
                 and all(check["verdict"] is not False for check in run["checks"]), "incomplete chain")
    reason = decision.get("reason") or requests[-1]["reason"]
    return dict(kind=kind, call_id=requests[-1]["call_id"], reason=reason, previews=run["previews"],
                verified=run["verified"], done=run["done"])


def _inspect(case):
    task, scenario, arm = case["task"], case["scenario"], case["arm"]
    _require(case["source"] == f"data/05_host/{arm}/{task}/logs/{scenario}.json", "source mismatch")
    native = case["native"]
    task_id = native["next"]["task_id"]
    before = _decision(task, task_id, native)
    after = _decision(task, task_id, case["guarded"])
    _require(before["kind"] in ("paused", "simulation_complete", "query_call"), "unfinished baseline")
    if scenario == "nominal":
        _require(after["reason"] == _BLOCKERS[task][0] and after["kind"] == ("paused" if task == "01" else "observe"),
                 "reassess changed nominal behavior")
        previous = case["guarded"]["requests"][-1 if task == "01" else -2]
        _require(previous["kind"] == "observe", "unlinked nominal blocker")
        after["evidence_request"] = previous["call_id"]
    if task == "05" and scenario == "restore":
        checkpoint = _decision(task, task_id, case["from_checkpoint"])
        _require(checkpoint["kind"] == "observe" and checkpoint["done"] == ["shelf", "box"],
                 "missing after-box observation")
    expected = _expected(task, scenario, task_id)
    _require(set(case["variants"]) == set(expected), "missing or extra synthetic branches")
    extra = {}
    for name, run in case["variants"].items():
        if task != "01":
            _require(digest(run["control"]) == digest(native), "unmatched control")
        extra[name] = _decision(task, task_id, run)
        _require(extra[name]["kind"] == expected[name], f"changed branch {task}/{scenario}/{name}")
        if expected[name] == "simulation_complete" and task != "01":
            _require(run["checks"] and run["checks"][-1]["verdict"] is True, "missing final evidence check")
    return dict(source=case["source"], arm=arm, scenario=scenario, native=before, guarded=after, variants=extra)


def _counts(rows):
    return dict(Counter(row["kind"] for row in rows))


def assess(report):
    """Assess the fixed paired rehearsal only. A missing case invalidates aggregate counts."""
    try:
        _require(report["synthetic"] is True and report["real_dispatch_authorized"] is False
                 and report["physical_result_verified"] is False and report["host_revision"] == _REVISION
                 and report["archive_sha256"] == ARCHIVE_SHA, "wrong rehearsal or evidence level")
        expected = {(t, s, a) for t, names in _SCENARIOS.items() for s in names.split() for a in ("A", "B")}
        groups = {t: [] for t in _SCENARIOS}
        for case in report["cases"]:
            key = case["task"], case["scenario"], case["arm"]
            _require(key in expected, "duplicate or foreign case")
            expected.remove(key)
            groups[case["task"]].append(_inspect(case))
        _require(not expected, "incomplete paired report")
        tasks = {}
        for task, rows in groups.items():
            rows.sort(key=lambda r: (r["scenario"], r["arm"]))
            tasks[task] = dict(guide=_GUIDE[task], cases=rows, native=_counts(r["native"] for r in rows),
                               guarded=_counts(r["guarded"] for r in rows),
                               variants=_counts(v for r in rows for v in r["variants"].values()))
        return dict(host_revision=_REVISION, archive_sha256=ARCHIVE_SHA, report_digest=digest(report),
                    synthetic=True, physical_result_verified=False, real_dispatch_authorized=False,
                    tasks=tasks, guarded=_counts(r["guarded"] for rows in groups.values() for r in rows),
                    variants=_counts(v for rows in groups.values() for r in rows for v in r["variants"].values()))
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid or incomplete replay record") from exc


def _totals(counts):
    return "、".join(f"{label} {counts[k]}" for k, label in _LABEL.items() if counts.get(k))


def _example(row, variant):
    native, branch = row["native"], row["variants"][variant]
    return (f"{_LABEL[native['kind']]} → {_LABEL[branch['kind']]}，"
            f"技能预览 {len(native['previews'])} → {len(branch['previews'])}")


def _paired(rows, scenario, render):
    values = {r["arm"]: render(r) for r in rows if r["scenario"] == scenario}
    if values["A"] == values["B"]:
        return "A、B 均为 " + values["A"]
    return f"A 为 {values['A']}，B 为 {values['B']}"


def _stop(row):
    guarded = row["guarded"]
    call = guarded["evidence_request"][-3:]
    if guarded["kind"] == "paused":
        return f"{call} 观察后暂停"
    return f"{call} 观察后发出 {guarded['call_id'][-3:]} 补看请求"


def summary(result):
    lines = ["# 619 五条任务 · Demo 就绪性检查", "",
             "五条链已有宿主级离线回放。当前材料没有真实模型、现场观察或同次执行终态，现场能否完成仍待验证。",
             "建议从 05 开始，先补初始白杯与摆放配置，再用搬箱后回桌的原始回件检查联调接点。", "",
             "## 原始回件能走到哪里", "",
             f"宿主 `{result['host_revision'][:7]}`，41 个场景各有 A、B 两条记录。"
             "表中按回放条数计，两组共享场景。受阻后不借用后续旧回件。", "",
             f"- 只用原回件，接入核验后共 {sum(result['guarded'].values())} 条。{_totals(result['guarded'])}。",
             f"- 另有 {sum(result['variants'].values())} 条合成补证和异常分支。{_totals(result['variants'])}。",
             "- 暂停可由明确反证、等待或补看预算用尽触发。待观察与待核效果仍在等回件，以上数量不能估算现场成功率。",
             "", "|任务|原回件接入后|合成补证与异常分支|", "|---|---|---|"]
    for t, group in result["tasks"].items():
        lines.append(f"|{t} {group['guide']['name']}|{_totals(group['guarded'])}|{_totals(group['variants'])}|")
    lines += ["", "## 逐条联调", "",
              "以下用 nominal 定位原回件首个阻塞点，调用号取各自日志尾号。"
              "合成对照只在共同请求上提供相同补证。澄清、等待恢复和回桌复看的新回件只给提出请求的一侧。"
              "职责和字段需共同确认，未假定协作方已经提供这些数据。各例保留同次计划与连续快照。"]
    for t, group in result["tasks"].items():
        guide, rows = group["guide"], group["cases"]
        scenario, key = guide["example"]
        nominal = _paired(rows, "nominal", _stop)
        example = _paired(rows, scenario, lambda row: _example(row, key))
        lines += ["", f"### {t} {guide['name']}", "", f"**{_BLOCKERS[t][1]}**。{nominal}。",
                  f"合成对照 `{scenario}/{key}` 中，{example}。", "",
                  f"- 本组离线核验范围包括{guide['mechanism']}", f"- 本组还需{guide['gap']}",
                  f"- 建议与宿主维护者确认如何接续。{guide['host']}",
                  f"- 现场证据待协作组确认。{guide['field']}", f"- 建议先回传{guide['sample']}",
                  f"- 联调时检查{guide['criterion']}"]
    lines += ["", "[各分支的原始来源、调用号和对照结果](readiness.json)。"
              "该检查依赖可信回放报告，未重新运行宿主或认证来源。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = assess(json.loads(args.report.read_text(encoding="utf-8"), object_pairs_hook=_unique))
    rendered = summary(result)
    args.out.mkdir(parents=True)
    (args.out / "readiness.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                            encoding="utf-8")
    (args.out / "summary.md").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
