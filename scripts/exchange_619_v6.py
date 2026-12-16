"""Step through one offline provider exchange, or build five-chain synthetic examples."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from scene_memory.v6_exchange import PROTOCOL, V6Exchange, loads
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_intake import accept_view, ingest
from scene_memory.v6_observation import observation_needs
from scene_memory.v6_preflight import preflight
from scripts.check_619_demo_routes import block_network
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.fixture_619_joint import placement_policy, reply_for, supplement, water_rows
from scripts.fixture_619_transfer_cleanup import after_wait, desk_return
from scripts.replay_619_v6_host import _compatible, _pairs, _variants, checkout


def _write(path, content):
    with path.open("x", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _json_copy(item):
    return loads(json.dumps(item, ensure_ascii=False, allow_nan=False))


def _read(path):
    return loads(path.read_text(encoding="utf-8-sig"))


def step(session, out, *, instruction=None, receipt=None):
    check = preflight(session, instruction) if instruction is not None else None
    packet = session.next()
    checkpoint = session.checkpoint()
    out.mkdir(parents=True)
    _write(out / "checkpoint.json", checkpoint)
    _write(out / "request.json", packet)
    if check is not None:
        _write(out / "preflight.json", check)
    if receipt is not None:
        _write(out / "view_receipt.json", receipt)
    needs = observation_needs(session)
    if needs is not None:
        _write(out / "observation_needs.json", needs)
    print(session.run_id, checkpoint["sha256"], packet["request"]["kind"])


def _example(archive, task, scenario, variant):
    root = f"data/05_host/A/{task}/"
    plan = _load(archive, root + "plan.json")
    original = _load(archive, root + "logs/" + scenario + ".json")
    additions = {}
    if variant:
        additions = next(data for name, data, _, _ in _variants(task, plan, scenario) if name == variant)
    elif (task, scenario) == ("05", "lost"):
        # This synthetic example exercises a lost lift receipt. Supply the
        # separate visibility fixture only here, never in raw archive replay.
        additions = {4: supplement(task, 4, plan["task_id"])}
    config = placement_policy() if task == "05" and variant else None
    session = V6Exchange(EvidenceTaskRun(plan, plan["task_id"], placement_policy=config))
    packets, replies = [], []

    def issue():
        packet = _json_copy(session.next())
        packets.append(packet)
        return packet["request"]

    def receive(reply):
        nonlocal session
        message = _json_copy(dict(protocol=PROTOCOL, run_id=session.run_id, reply=reply))
        # Restore with a request outstanding. Feed only the reply, never
        # the expected verdict, future requests, or scenario name.
        checkpoint = session.checkpoint()
        session = V6Exchange.resume(plan, _json_copy(checkpoint), run_id=session.run_id,
                                    latest_sha256=checkpoint["sha256"])
        session.accept(message)
        replies.append(message)

    for i, (request, data) in enumerate(_pairs(original["state"]["log"]), 1):
        current = issue()
        if not _compatible(current, request):
            raise ValueError(f"{task} departed from the archived request at {i}")
        if i in additions:
            if additions[i].keys() & data["facts"].keys():
                raise ValueError("cannot replace an archived observation")
            data["facts"].update(deepcopy(additions[i]))
        receive(data)

    rows = ()
    if task in ("01", "02"):
        if issue()["kind"] != "paused":
            raise ValueError("expected original pause")
        anchor = {k: original["state"][k] for k in ("task_id", "after_call", "frame_id")}
        if task == "01":
            receive(dict(anchor, kind="clarify_water", region="zone-C"))
            rows = water_rows()
        else:
            receive(dict(anchor, kind="recheck_old_table"))
            rows = after_wait(plan["task_id"], "cleared")
    elif task == "03":
        rows = [("observe", desk_return(closed=scenario == "closed"))]
    for kind, data in rows:
        request = issue()
        if request.get("skill", request["kind"]) != kind:
            raise ValueError("unexpected request after continuation")
        receive(reply_for(request, data, session.run.state["frame_seq"] + 1))
    end = issue()
    if end["kind"] != ("query_call" if scenario == "lost" else "simulation_complete"):
        raise ValueError(f"{task} unexpected outcome {end}")
    return dict(plan=plan, placement_policy=config, requests=packets, replies=replies)


def examples(archive, out):
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected input archive")
    cases = [("01", "nominal", None), ("02", "in_use", "cleared"), ("03", "nominal", "returned"),
             ("04", "nominal", "supplemented"), ("05", "nominal", "supplemented"), ("05", "lost", None)]
    with ZipFile(BytesIO(raw)) as z:
        results = {(task, scenario): _example(z, task, scenario, variant) for task, scenario, variant in cases}
    out.mkdir(parents=True)
    lines = ["# 619 五条任务的离线接口样例", "",
             "以下样例来自 A 组原始回件及预先指定的合成补证。每次接收前都重开待回件快照。"
             "同一目录中的请求与回件按序号配对。最后一条为停止或待查状态。", "",
             "|任务|分支|已接收|结果|", "|---|---|---|---|"]
    for (task, scenario), case in results.items():
        folder = out / f"{task}_{scenario}"
        folder.mkdir()
        _write(folder / "plan.json", case["plan"])
        if case["placement_policy"]:
            _write(folder / "placement_policy.json", case["placement_policy"])
        for key, suffix in (("requests", "request"), ("replies", "reply")):
            for index, packet in enumerate(case[key], 1):
                _write(folder / f"{index:02}.{suffix}.json", packet)
        lines.append(f"|{task}|[{scenario}]({folder.name}/01.request.json)|{len(case['replies'])}|"
                     f"{case['requests'][-1]['request']['kind']}|")
    lines += ["", "只把当步 request.json 交给回件方。计划、配置、历史回件和未来样例由联调方保留。"
              "新运行会产生新的 run_id，示例回件不能直接跨运行提交。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("examples")
    sample.add_argument("--archive", type=Path, required=True)
    start = sub.add_parser("start")
    start.add_argument("--placement-policy", type=Path)
    native = start.add_mutually_exclusive_group()
    native.add_argument("--after-box", type=Path, help="Task 05 native snapshot after box verification, before the desk request.")
    native.add_argument("--water-pause", type=Path, help="Task 01 native snapshot paused for the water region.")
    resume = sub.add_parser("resume")
    resume.add_argument("--checkpoint", type=Path, required=True)
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--latest-sha256", required=True)
    incoming = resume.add_mutually_exclusive_group()
    incoming.add_argument("--reply", type=Path, help="Omit all inputs to query without reissuing a call.")
    incoming.add_argument("--view", type=Path, help="Scoped synthetic observation for a local evidence adapter.")
    resume.add_argument("--view-config", type=Path, help="Owner's table registry or post-box desk inputs.")
    resume.add_argument("--initial-reference", type=Path, help="Task 05 shelf measurement, calibration and target.")
    incoming.add_argument("--clarification", type=Path, help="Task 01 scoped user text at a water-region pause.")
    resume.add_argument("--regions", type=Path, help="Registered region IDs and aliases for --clarification.")
    for cmd in (start, resume):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--instruction", help="Check this command against the plan before producing a request.")
    for cmd in (sample, start, resume):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(block_network)
    checkout()
    if args.command == "examples":
        return examples(args.archive, args.out)
    plan = _read(args.plan)
    receipt = None
    if args.command == "start":
        policy = _read(args.placement_policy) if args.placement_policy else None
        if args.after_box or args.water_pause:
            run = EvidenceTaskRun.from_native(plan, _read(args.after_box or args.water_pause), placement_policy=policy)
            if run.task != ("05" if args.after_box else "01"):
                parser.error("wrong native snapshot for this recovery option")
        else:
            run = EvidenceTaskRun(plan, plan["task_id"], placement_policy=policy)
        session = V6Exchange(run)
    else:
        session = V6Exchange.resume(plan, _read(args.checkpoint), run_id=args.run_id,
                                    latest_sha256=args.latest_sha256)
        if bool(args.clarification) != bool(args.regions):
            parser.error("use --clarification and --regions together")
        if args.view_config and not args.view:
            parser.error("--view-config requires --view")
        if args.initial_reference and not args.reply:
            parser.error("--initial-reference requires the corresponding --reply")
        if args.clarification:
            ingest(session, clarification=_read(args.clarification), regions=_read(args.regions))
        if args.reply:
            reference = _read(args.initial_reference) if args.initial_reference else None
            if args.initial_reference and not isinstance(reference, dict):
                parser.error("--initial-reference must contain a JSON object")
            ingest(session, reply=_read(args.reply), initial_reference=reference)
        if args.view:
            config = _read(args.view_config) if args.view_config else None
            if args.view_config and not isinstance(config, dict):
                parser.error("--view-config must contain a JSON object")
            receipt = accept_view(session, _read(args.view), config)
    step(session, args.out, instruction=args.instruction, receipt=receipt)


if __name__ == "__main__":
    main()
