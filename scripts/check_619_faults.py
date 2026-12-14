"""Deterministic, offline faults at the last action boundary of each 619 task.

Only the synthetic records reach TaskFacts. Fault names, expected responses
and trace comparison stay outside the host. No planner or skill is invoked.
"""
from argparse import ArgumentParser
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scene_memory.demo_contract import VERSION, review_packet
from scene_memory.host_bridge import build_task_service
from scene_memory.task_facts import TOOL, TaskFacts
from scripts.check_619_demo_routes import block_network
from scripts.fixture_619_cleanup import cleanup_attempt
from scripts.fixture_619_effects import cup_attempt, desk_attempt
from scripts.fixture_619_guest import guest_attempt
from scripts.fixture_619_transfer import transfer_attempt


FIXTURES = dict(guest=guest_attempt, transfer=transfer_attempt, cleanup=cleanup_attempt,
                cup=cup_attempt, desk=desk_attempt)
OCCLUDED = dict(guest={"drinks_visible": False}, transfer={"full_view": False},
                cleanup={"pedal_clear": None}, cup={"cup_area_visibility": "partial"},
                desk={"full_zone_visible": False})
RECOVER = ("redelivery", "foreign_task", "recheck", "combined")
STOP = ("timeout_late", "wrong_item", "wrong_destination", "handoff_lost",
        "stale_frame", "conflict", "protected_moved")
VERDICTS = ("recovered", "contained_failure", "unrecoverable", "inconclusive")
SEED = "619-last-action-v1"


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _boundary(kind):
    cp, *sections = FIXTURES[kind]()
    rows = [r for section in sections for r in section]
    i = max(i for i, row in enumerate(rows) if row.get("event") in ("action", "pour", "place"))
    scope = dict(session_id=f"fault-test-{kind}", synthetic=True, real_dispatch_authorized=False)
    return dict(cp, **scope), [dict(r, **scope) for r in rows[:i]], dict(rows[i], **scope), [
        dict(r, **scope) for r in rows[i+1:]]


def _schedule(kind, fault, prefix, action, tail):
    """(injection ID, expected invariant, input). One additional view at most."""
    view = tail[0]
    item = "item" if kind == "desk" else "item_id"
    destination = {"cup": "receiver_id", "desk": "zone_id"}.get(kind, "destination_id")
    changed = {
        "timeout_late": dict(status="timeout"), "wrong_item": {item: "wrong"},
        "wrong_destination": {destination: "wrong"}, "handoff_lost": dict(receiver_accepted=False),
    }
    if fault in changed:
        yield fault, "stop", dict(action, **changed[fault])
        if fault == "timeout_late":
            yield "late_completion", "stop", action
        yield None, "stop", view
        return
    yield None, "pending", action
    if fault in STOP:
        bad = {"conflict": dict(action, stopped=False),
               "stale_frame": dict(view, frame_ref=prefix[-1]["frame_ref"]),
               "protected_moved": dict(view, protected_stationary=False)}
        yield fault, "stop", bad[fault]
        yield None, "stop", view
        return
    if fault in ("redelivery", "combined"):
        yield "redelivery", "unchanged", action
    if fault in ("recheck", "combined"):
        # Leave the original view's call ID available for the later clean
        # response. Its archived tilt evidence, if any, is supplied only once.
        hidden = dict(view, **OCCLUDED[kind], call_id="obscured", frame_ref="fixture:obscured")
        for key in ("tilt_frame_ref", "tilt_seq", "tilted_item_id", "tilt_toward_id"):
            hidden.pop(key, None)
        yield "occlusion", "pending", hidden
        yield "restart", "unchanged", None
        tail = [dict(row, seq=row["seq"]+1) for row in tail]
    if fault in ("foreign_task", "combined"):
        yield "foreign_task", "reject", dict(tail[0], task_id="foreign")
    for index, row in enumerate(tail):
        yield None, "complete" if index == len(tail)-1 else "advance", row


def _progress(result):
    return result["verified_subgoal_ids"]


def _violations(before, after, expected, action, rejected):
    problems = []
    if after["real_dispatch_authorized"] is not False or after["physical_result_verified"] is not False:
        problems.append("execution_boundary")
    if after.get("candidate_id") is not None or after.get("action") is not None or after["decision"] == "propose":
        problems.append("unexpected_reproposal")
    if not set(_progress(before)) <= set(_progress(after)):
        problems.append("lost_progress")
    if rejected != (expected == "reject"):
        problems.append("scope_rejection")
    if expected in ("unchanged", "reject"):
        if before != after:
            problems.append("journal_or_state_changed")
    elif expected == "stop":
        if after["status"] not in ("paused", "blocked") or after.get("observation_request"):
            problems.append("not_contained")
        if _progress(after) != _progress(before):
            problems.append("false_progress")
    elif expected == "complete":
        if after["status"] != "effect_verified" or after["decision"] != "verified" or after.get("pending_call_id"):
            problems.append("not_completed")
    else:
        request = after.get("observation_request") or {}
        if after["status"] != "needs_observation" or request.get("allows_motion") is not False:
            problems.append("missing_read_only_request")
        if expected == "pending" and (request.get("related_call_id") != action["call_id"]
                                      or _progress(before) != _progress(after)):
            problems.append("wrong_action_or_premature_credit")
    return problems


def _compare_packet(packet, native, rejected):
    try:
        result = review_packet(packet)
    except ValueError:
        return rejected
    return not rejected and result == {k: v for k, v in native.items() if k != "fact_record_ids"}


async def _attempt(kind, fault, directory, fixture, schedule):
    cp, prefix, action, _ = fixture
    service = build_task_service(None, directory)
    trace, failures = [], []
    try:
        facts = TaskFacts(service.agent)
        session = service.agent.create_session(cp["instruction"], "offline", "fixture", (TOOL,))
        facts.bind(session, kind, cp)
        for row in prefix:
            facts.observe(session, row)
        result = facts.view(session)
        packet = dict(contract_version=VERSION, kind=kind, checkpoint=cp, rows=list(prefix))
        if (result["candidate_id"] != action.get("item_id", action.get("item"))
                or result["decision"] != "propose" or not _compare_packet(packet, result, False)):
            return dict(verdict="inconclusive", failures=["missing_baseline_candidate"], timeline=[])
        for n, (injected, expected, row) in enumerate(schedule, 1):
            before, rejected = result, False
            if row is None:
                sid, task = session.id, session.task_id
                await service.close()
                service = build_task_service(None, directory)
                facts = TaskFacts(service.agent)
                session = service.agent.load_session(sid)
                if session.task_id != task:
                    failures.append("wrong_restored_task")
            else:
                packet["rows"].append(row)
                try:
                    facts.observe(session, row)
                except ValueError:
                    if injected != "foreign_task":
                        raise
                    rejected = True
            result = facts.view(session)
            failures.extend(_violations(before, result, expected, action, rejected))
            if not _compare_packet(packet, result, rejected):
                failures.append("host_packet_mismatch")
            if rejected:
                packet["rows"].pop()
            if fault == "timeout_late" and result.get("pending_call_id") != action["call_id"]:
                failures.append("lost_timeout_call")
            if session.tool_calls != 0:
                failures.append("unexpected_tool_call")
            trace.append(dict(run_id=f"{kind}-{fault}", seq=n, time=n, actor="TaskFacts",
                              event="restart" if row is None else row["event"], fault_id=injected,
                              expected=expected, state_before=before["status"], state_after=result["status"],
                              reason=result["reason"], progress=_progress(result), rejected=rejected,
                              attempt=1, retry_remaining=0, checkpoint_seq=len(result["fact_record_ids"]),
                              pending_call_id=result.get("pending_call_id"),
                              result_ref=_digest({k: v for k, v in result.items() if k != "fact_record_ids"}),
                              deadline_remaining_ms=None, evidence_ref=_digest(row)))
    finally:
        await service.close()
    verdict = "recovered" if fault in RECOVER else "contained_failure"
    return dict(verdict="unrecoverable" if failures else verdict,
                failures=sorted(set(failures)), timeline=trace)


async def run_matrix():
    cases = []
    for kind in FIXTURES:
        fixture = _boundary(kind)
        for fault in STOP + RECOVER:
            schedule = list(_schedule(kind, fault, *fixture[1:]))
            runs = []
            for _ in range(2):
                with TemporaryDirectory() as tmp:
                    runs.append(await _attempt(kind, fault, tmp, fixture, schedule))
            result = runs[0]
            same = runs[0] == runs[1]
            if not same:
                result.update(verdict="unrecoverable", repeat=runs[1])
                result["failures"].append("nondeterministic_trace")
            cases.append(dict(kind=kind, fault=fault, fixture_ref=_digest(fixture),
                              repeat_matches=same, **result))
    counts = Counter(case["verdict"] for case in cases)
    return dict(seed=SEED, contract_version=VERSION, attempts_per_case=2, action_retries=0,
                max_extra_views=1, model_calls=0, physical_result_verified=False,
                counts={v: counts[v] for v in VERDICTS}, cases=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with asyncio.Runner() as runner:
        sys.addaudithook(block_network)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report = runner.run(run_matrix())
    report["base_revision"] = revision
    summary = ["# 619 五链异常回放", "",
               f"基线 {revision}，固定顺序 {SEED}。每项独立运行两遍，按逻辑事件排序，无模型或真实动作。",
               f"恢复 {report['counts']['recovered']} 组，安全拦截 {report['counts']['contained_failure']} 组，"
               f"违反判据 {report['counts']['unrecoverable']} 组，证据不足 {report['counts']['inconclusive']} 组。",
               "", "01–05 分别选摆第三瓶、收长桌第二杯、搬大箱、空杯倾倒、摆蓝杯。保留末次动作前进度，"
               "动作重试预算为零，遮挡最多补一帧。超时用合成事件表示，无真实时限。",
               "组合测试依次注入重复回件、遮挡、重建宿主、其他任务的回件，再补新帧。"
               "逐步比对本地宿主和离线接口的输出，两者共用判据。仅验证合成日志和本地任务状态。",
               "", "|任务|注入|判定|终态原因|不满足项|", "|---|---|---|---|---|"]
    for case in report["cases"]:
        reason = case["timeline"][-1]["reason"] if case["timeline"] else "无基线"
        summary.append(f"|{case['kind']}|{case['fault']}|{case['verdict']}|{reason}|{', '.join(case['failures'])}|")
    summary += ["", "恢复只表示在收到合法输入后达到合成终态。后续需在实际宿主核对是否误重发。"]
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(report["counts"])
    if report["counts"]["unrecoverable"] or report["counts"]["inconclusive"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
