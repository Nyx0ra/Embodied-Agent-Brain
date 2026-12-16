"""Sequential synthetic V6 sessions with adversarial delivery and serialized restarts."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from scene_memory.v6_exchange import V6Exchange, PROTOCOL
from scene_memory.v6_intake import ingest
from scene_memory.v6_joint import EvidenceTaskRun, REVISION
from scripts.check_619_demo_routes import block_network
from scripts.check_619_v6 import ARCHIVE_SHA
from scripts.exchange_619_v6 import _example, _json_copy, _read, _write
from scripts.fixture_619_joint import reply_for
from scripts.replay_619_v6_host import checkout

_CASES = (("01", "nominal", None), ("02", "in_use", "cleared"), ("03", "nominal", "returned"),
          ("04", "nominal", "supplemented"), ("05", "nominal", "supplemented"), ("05", "lost", None))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _restore(port, snapshot, head):
    return V6Exchange.resume(port.run.plan, _json_copy(snapshot), run_id=port.run_id, latest_sha256=head)


def _restart(port):
    saved = port.checkpoint()
    other = _restore(port, saved, saved["sha256"])
    _require(other.checkpoint() == saved, "restart changed state")
    return other


def _reject(port, label, message, counts):
    before = port.checkpoint()
    try:
        ingest(port, reply=_json_copy(message))
    except ValueError:
        _require(port.checkpoint() == before, f"{label} changed pending state")
        counts[label] += 1
    else:
        raise ValueError(f"unexpected acceptance of {label}")


def _challenge(port, index, messages, previous, before, counts):
    """Inject a single fault at a time before accepting the valid reply."""
    current = messages[index]
    body = current["reply"]
    old = previous[index]
    _require(old["run_id"] != port.run_id and old["reply"] == body, "expected same payload in another run")
    _reject(port, "previous_run" if "call_id" in body else "previous_pause", old, counts)
    if index:
        _reject(port, "duplicate", messages[index-1], counts)
    if index+1 < len(messages):
        _reject(port, "future", messages[index+1], counts)
    _reject(port, "foreign_task", dict(current, reply=dict(body, task_id="foreign")), counts)
    state = port.run.state
    if "frame_seq" in body and state["seen"]:
        _reject(port, "old_image", dict(current, reply=dict(body, frame_id=state["seen"][0])), counts)
        _reject(port, "old_sequence", dict(current, reply=dict(body, frame_seq=state["frame_seq"])), counts)

    latest = port.checkpoint()
    # The owner, not the incoming snapshot, holds the latest trusted digest.
    try:
        _restore(port, before, latest["sha256"])
    except ValueError:
        counts["rollback"] += 1
    else:
        raise ValueError("outdated checkpoint restored")
    restored = _restart(port)
    decision = restored.next()["request"]
    if state["pending"]:
        _require(decision["kind"] == "query_call" and decision["call_id"] == body["call_id"],
                 "pending call reissued on restart")
    else:
        _require(decision["kind"] == "paused", "pause released on restart")
    _require(restored.checkpoint() == latest, "polling changed state")
    counts["restart"] += 1
    return restored


def _retry_branches(port, original):
    """Fork the last effect of each complete example. No replay reply is reused as a new frame."""
    progress = port.run.state["actions_verified"].copy()
    effect = port.run.state["pending"]
    action = effect["after_call"]
    seq = port.run.state["frame_seq"] + 1
    retry = _restart(port)

    def observe(target, request, values, n):
        msg = reply_for(request, values, n)
        msg["frame_id"] = f"synthetic-retry-{n}"
        ingest(target, reply=dict(protocol=PROTOCOL, run_id=target.run_id, reply=msg))

    observe(retry, effect, {}, seq)
    req = retry.next()["request"]
    _require(req["kind"] == "verify_effect" and req["after_call"] == action
             and req["call_id"] != effect["call_id"] and req["attempt"] == 2, "expected one new effect view")
    _require(retry.run.state["actions_verified"] == progress, "empty observation advanced progress")
    gap = _restart(retry)
    observe(gap, req, {}, seq+1)
    end = gap.next()["request"]
    _require(end["kind"] == "paused" and "预算" in end["reason"]
             and gap.run.state["actions_verified"] == progress, "missing evidence bypassed retry limit")
    fresh = _restart(retry)
    # The positive contrast uses the fixture's synthetic measurement values,
    # with a separate image and the newly requested call. It is not field evidence.
    observe(fresh, req, original["reply"]["facts"], seq+1)
    _require(fresh.run.state["actions_verified"] == [*progress, action], "retry did not verify original action")
    return dict(action=action, previous_verified=len(progress), after_two_gaps=end["kind"],
                after_fresh="effect_verified", retry_call=req["call_id"])


def _run(name, case, *, previous=None, late_success=None, probe_retry=False):
    plan = case["plan"]
    port = V6Exchange(EvidenceTaskRun(plan, plan["task_id"], placement_policy=case["placement_policy"]))
    # Instantiate a new synthetic fixture. Retain each actual envelope unmodified for delayed delivery.
    messages = [dict(m, run_id=port.run_id) for m in _json_copy(case["replies"])]
    expected = [p["request"] for p in case["requests"]]
    _require(len(expected) == len(messages)+1, "unpaired example")
    skills, counts, retry = [], Counter(), None
    last_effect = max(i for i, q in enumerate(expected) if q["kind"] == "verify_effect")
    for i, message in enumerate(messages):
        before = port.checkpoint()
        req = port.next()["request"]
        _require(req == expected[i] and req["execution_authorized"] is False, f"{name} request mismatch at {i+1}")
        if req["kind"] == "skill_preview":
            skills.append({k: req[k] for k in ("call_id", "skill", "target", "parameters") if k in req})
        if previous is not None:
            port = _challenge(port, i, messages, previous, before, counts)
        if probe_retry and i == last_effect:
            retry = _retry_branches(port, message)
        ingest(port, reply=_json_copy(message))
    end = port.next()["request"]
    _require(end == expected[-1], f"{name} final request mismatch")
    if previous is not None:
        port = _restart(port)
        _reject(port, "last_duplicate", messages[-1], counts)
        if end["kind"] == "query_call":
            _require(late_success["reply"]["call_id"] == end["call_id"]
                     and late_success["reply"]["status"] == "completed", "expected a colliding success")
            _reject(port, "stale_success", late_success, counts)
        _require(port.next()["request"] == end, "poll altered final request")
    return dict(name=name, actions=skills, end=end, state_sha256=port.run.snapshot()["sha256"],
                accepted=len(messages), counts=dict(counts), retry=retry), messages


def _process_replay(case, baseline, folder):
    """Run one CLI process per persisted step. Keep the latest digest in this parent."""
    folder.mkdir(parents=True, exist_ok=False)
    plan = folder / "plan.json"
    _write(plan, case["plan"])
    opts = []
    if case["placement_policy"]:
        _write(folder / "policy.json", case["placement_policy"])
        opts = ["--placement-policy", folder / "policy.json"]
    run_id, latest, saved = None, None, None
    for index, expected in enumerate(case["requests"]):
        dest = folder / f"{index:02}"
        base = [sys.executable, "-B", "-S", "-m", "scripts.exchange_619_v6",
                "resume" if index else "start", "--plan", plan, "--out", dest]
        if index:
            base.extend(["--run-id", run_id, "--latest-sha256", latest, "--checkpoint", saved])
            fixture = case["replies"][index-1]
            if index == 1:
                # The original sample belongs to another session with identical task and call IDs.
                stale = folder / "stale.json"
                _write(stale, fixture)
                error = subprocess.run([*base, "--reply", stale], capture_output=True)
                _require(error.returncode != 0 and b"message.run_id" in error.stderr and not dest.exists(),
                         "another run was accepted or failure was unrelated")
            fresh = folder / f"{index:02}.json"
            _write(fresh, dict(fixture, run_id=run_id))
            opts = ["--reply", fresh]
        completed = subprocess.run([*base, *opts], check=True, stdout=subprocess.PIPE)
        identity, latest, kind = completed.stdout.decode("ascii").strip().split()
        _require(run_id is None or run_id == identity, "run identity changed")
        run_id, saved = identity, dest / "checkpoint.json"
        packet = _read(dest / "request.json")
        _require(packet["request"] == expected["request"] and kind == packet["request"]["kind"]
                 and packet["run_id"] == run_id, "process returned another request")
    port = V6Exchange.resume(case["plan"], _read(saved), run_id=run_id, latest_sha256=latest)
    _require(port.run.snapshot()["sha256"] == baseline["state_sha256"], "process state mismatch")
    return dict(restores=len(case["replies"]), rejected_previous_run=1, state_matched=True)


def stress(archive, *, processes=None):
    checkout()
    raw = archive.read_bytes()
    _require(sha256(raw).hexdigest() == ARCHIVE_SHA, "unexpected archive")
    with ZipFile(BytesIO(raw)) as bundle:
        cases = {f"{task}_{scenario}": _example(bundle, task, scenario, variant)
                 for task, scenario, variant in _CASES}
    names = list(cases)
    baseline, previous, runs, counts = {}, {}, [], Counter()
    for name, case in cases.items():
        baseline[name], previous[name] = _run(name, case, probe_retry=name != "05_lost")
    for order in (names[::-1], names[2:] + names[:2]):
        group = []
        for name in order:
            old_success = None
            if name == "05_lost":
                pending = baseline[name]["end"]["call_id"]
                old_success = next(m for m in previous["05_nominal"] if m["reply"].get("call_id") == pending)
            row, previous[name] = _run(name, cases[name], previous=previous[name], late_success=old_success)
            for field in ("actions", "end", "state_sha256", "accepted"):
                _require(row[field] == baseline[name][field], f"{name} differs in {field}")
            counts.update(row["counts"])
            group.append(row)
        runs.append(group)
    separate = {} if processes is None else {
        name: _process_replay(case, baseline[name], processes / name) for name, case in cases.items()}
    return dict(revision=REVISION, archive_sha256=ARCHIVE_SHA, synthetic=True, processes=separate,
                execution_authorized=False, physical_result_verified=False, baseline=baseline,
                rounds=runs, counts=dict(counts))


def summary(report):
    c = report["counts"]
    lines = ["# 619 五链连续回放", "",
             "固定版本 V6 宿主，原始离线记录加合成补证。单进程顺序运行，每次开新会话，"
             "通过 JSON 检查点重建对象。不涉及现场服务、并发写入或设备。", "",
             "先跑一轮对照，再逐步注入故障。每次拒收后检查原状态，继续提交正确回件。"
             "逐条比对请求、动作预览序列、末次请求和宿主状态摘要。", ""]
    for i, rows in enumerate(report["rounds"], 1):
        lines.append(f"- 第 {i} 轮注入顺序为 " + " → ".join(row["name"] for row in rows))
    lines += ["", "|样例|每轮正常回件|每轮动作预览|末次请求|与对照相同的注入轮次|",
              "|---|---|---|---|---|"]
    for name, row in report["baseline"].items():
        lines.append(f"|{name}|{row['accepted']}|{len(row['actions'])}|{row['end']['kind']}|"
                     f"{len(report['rounds'])}|")
    lines += ["", "## 注入次数", "",
              f"- 同任务同调用号的前次运行回件 {c['previous_run']} 次，旧暂停回件 {c['previous_pause']} 次。",
              f"- 任务错配 {c['foreign_task']} 次，重复 {c['duplicate']+c['last_duplicate']} 次，"
              f"未来回件提前到达 {c['future']} 次。",
              f"- 旧图像 {c['old_image']} 次，旧帧序 {c['old_sequence']} 次。",
              f"- 拒绝回退至旧检查点 {c['rollback']} 次，按最新摘要恢复待回件状态 {c['restart']} 次。",
              f"- 搬箱未决时拒绝另一运行同号成功回执 {c['stale_success']} 次，仍只查原调用。", "",
              "## 补观察分支", "",
              "从每条完整样例的最后一个动作效果核验处分叉，独立于上表。首次缺证后仅补查原动作。"
              "第二次仍缺证时暂停并保留进度。对照分支给新请求提供合成的齐全字段，仅核对原动作效果。", "",
              "|任务|动作号|此前已核实动作数|两次缺证|新帧补齐|", "|---|---|---|---|---|"]
    for name, row in report["baseline"].items():
        if (r := row["retry"]):
            lines.append(f"|{name}|{r['action']}|{r['previous_verified']}|{r['after_two_gaps']}|{r['after_fresh']}|")
    if report.get("processes"):
        checks = report["processes"]
        lines.extend(["", "## 独立进程复跑", "",
                      f"另取 {len(checks)} 个新会话，每步通过命令行启动独立进程。"
                      f"跨进程恢复 {sum(v['restores'] for v in checks.values())} 次，"
                      f"各拒绝一次同号旧回件，所有请求和末次状态摘要与对照相同。"
                      "这些次数单列。未测试写盘中途断电或并发。"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.addaudithook(block_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", action="store_true", help="Also exercise CLI restarts in fresh interpreters.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = stress(args.archive, processes=args.out / "processes" if args.processes else None)
    (args.out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "review.md").write_text(summary(result), encoding="utf-8")
