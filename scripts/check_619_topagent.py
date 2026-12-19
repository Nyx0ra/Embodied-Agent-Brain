"""Replay the Task05 report and independent archived inventories in TopAgent.

Run as a module with the reviewed TopAgent checkout on PYTHONPATH. Only recorded
tool choices or explicit read-only queries are used. No model, camera or selector.
"""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scene_memory import SceneMemory
from scene_memory.cup_memory_trial import choose, remember
from scene_memory.topagent_binding import binding_specs


def require(test, detail):
    if not test:
        raise ValueError(detail)


def client_for(turns):
    from agent_v1.llm import ChatClient

    def recorded(url, headers, body, timeout):
        name, args = turns.popleft()
        call = dict(id=f"replay_{len(json.loads(body)['messages'])}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        message = dict(role="assistant", content=None, tool_calls=[call])
        return 200, json.dumps(dict(choices=[dict(message=message, finish_reason="tool_calls")])).encode()

    return ChatClient(transport=recorded, environ={}, max_calls=40)


def replay_report(path, reference):
    from agent_v1 import object_binding, simulation
    from agent_v1.orchestrator import AgentSession

    data, _ = json.JSONDecoder().raw_decode(path.read_text(encoding="utf-8-sig").split("const DATA=", 1)[1])
    rows = data["rows"]
    require(data["summary"]["synthetic"] is True and data["summary"]["profile"] == "offline",
            "Expected offline Task05 data")
    root = Path(object_binding.__file__).resolve().parent.parent
    for name in ("object_binding", "tools", "simulation"):
        key = f"agent_v1/{name}.py"
        require(sha256((root / key).read_bytes()).hexdigest() == data["hashes"][key], key)
    provider = object_binding.load_provider(reference)
    try:
        object_binding.load_provider(Path(__file__).resolve().parents[1])
    except object_binding.BindingUnavailable as exc:
        require("SHA-256" in str(exc), str(exc))
        accepts_current = False
    else:
        accepts_current = True
    turns = deque((row["tool"], row["args"]) for row in rows)
    with TemporaryDirectory() as folder:
        sim = simulation.Simulation(simulation.load_scene(), folder, binding_provider=provider)
        require(sim.objects == rows[0]["result"]["facts"][0]["data"]["objects"], "Different scene")
        registry = sim.registry()
        client = client_for(turns)
        run = AgentSession(data["instruction"], client=client, registry=registry,
                           scene_version=0, require_action=True)
        run.run()
        require(run.status == "waiting_user", run.status)
        run.reply(data["answer"])
        report = run.run()
        actual = [(e["tool"], e["status"]) for e in run.audit if e["event"] == "tool_result"]
        require(not turns and actual == [(r["tool"], r["status"]) for r in rows], actual)
        require(report["status"] == "paused_missing_evidence"
                and report["pending"]["step_ids"] == ["s2", "s3"]
                and report["steps"][0]["state"] == "verified", report["steps"])
        # Compare the current selector on precisely the same host projection;
        # never replace the pinned provider or reuse its hash for the new code.
        original = provider._memory(run.state["observations"][0], run.run_id)
        current = SceneMemory(original.snapshot, original.relations, original.facts)
        decisions = []
        for event in run.audit:
            if event.get("stage") != "brain_query":
                continue
            q = current.query_context(**event["query"])
            require((q.status, list(q.candidate_ids), q.selected_object_id, q.needs_followup) ==
                    (event["provider_status"], event["candidate_ids"],
                     event["provider_selected_object_id"], event["provider_needs_followup"]),
                    event["call_id"])
            decisions.append(dict(query=event["query"]["task"], status=q.status,
                                  candidates=q.candidate_ids))
        require(len(decisions) == data["summary"]["brain_queries"], "Missing queries")
        restored = AgentSession.restore(run.checkpoint(), client=client, registry=registry)
        restored.resume("Reobserve; do not repeat the verified action.")
        turns.append(("observe", {}))
        resumed = restored.run(1)
        selections = [e for e in restored.audit if e.get("stage") == "selection_request"]
        require(len(selections) == 1 and selections[0]["sent"] is False and
                resumed["steps"] == report["steps"] and not turns and
                restored.state["observations_made"] == 3, "Resume did not retain progress")
    return dict(mode="simulated_report_replay", original_run=data["summary"]["run_id"],
                native_pin_accepts_current=accepts_current, turns=len(actual), comparisons=decisions,
                status=report["status"], steps=report["steps"], restored_and_reobserved=True,
                selection_preview=selections[0]["body"], sent=False)


def _archive_queries(observe):
    """v1.2.5 forbids archived data in integration. Query the component in isolation."""
    from agent_v1.integration import validate_binding
    from agent_v1.tools import CallContext

    queries = {spec.name: spec for spec in binding_specs()}
    history = []
    counter = 0

    def call(tool, args, *, probe_pause=False):
        nonlocal counter
        require(tool in queries or tool == "observe", "Archive is read-only")
        counter += 1
        scope = dict(run_id="archive", task_id="read-only", scene_version=len(history),
                     call_id=f"archive-{counter}", step_id=None, observations=tuple(history))
        ctx = CallContext(**scope, skill=tool)
        if tool == "observe":
            result = observe(args, ctx)
            row, = result["observations"]
            history.append(dict(row, after_call=ctx.call_id, observation_id=f"archive:o{counter}",
                                target_call_id=None, scene_version=result["scene_version"]))
            return {}
        result = queries[tool].handler(args, ctx)
        if probe_pause:
            require(result["status"] == "rejected", "Unexpected archive binding")
            return "component_rejected"
        require(result["status"] == "ok", result["data"]["status"])
        if tool == "bind_object":
            validate_binding(result, dict(scope, args=args), dict(scope, selections=[]))
        return dict(result["data"], archived=True, scope="component_only")

    return call


def archive_reader(sources):
    from agent_v1.integration import start
    from agent_v1.orchestrator import AgentSession
    from agent_v1.tools import ToolRegistry, SkillSpec

    pending = iter(sources)

    def observe(args, ctx):
        require(ctx.target is None, "Archived input cannot verify an action")
        source = next(pending)
        require(not source.get("synthetic") and not source.get("simulated"), "Archive origin conflict")
        version = ctx.scene_version + 1
        data = dict(source_id=source["source_id"], source_kind=source["source_kind"],
                    objects=source["objects"], evidence_ref=source["evidence_ref"],
                    synthetic=False, archived=True, scene_version=version,
                    run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                    after_call_id=None)
        return dict(status="ok", scene_version=version, observations=[dict(subject="world", data=data)])

    if hasattr(AgentSession, "_preflight"):
        return _archive_queries(observe)

    def unavailable(args, ctx):
        return dict(status="rejected", data=dict(sent=False, reason="read_only"))

    registry = ToolRegistry(binding_specs())
    for name, role, fn in (("observe", "observe", observe), ("disabled_action", "action", unavailable),
                           ("verify_effect", "verify", unavailable)):
        registry.register(SkillSpec(name, "Archived inventory only. No execution or verification.",
                                    dict(type="object", properties={}, additionalProperties=False),
                                    fn, role=role, meta={"provider": "external"}))
    turns = deque()
    run = start("Inspect archived inventories without executing any actions.",
                client=client_for(turns), registry=registry, scene_version=0)

    def call(tool, args, *, probe_pause=False):
        turns.append((tool, args))
        run.run(1)
        results = [e for e in run.audit if e["event"] == "tool_result"]
        if probe_pause:
            require(run.status == "paused_missing_evidence" and results[-1]["status"] == "paused"
                    and any(e["event"] == "handler_result_invalid" for e in run.audit),
                    "Host missing-binding behavior changed; review discovery policy")
            return run.status
        require(run.status == "ready" and not turns and results
                and results[-1]["status"] == "ok", (tool, run.audit[-3:]))
        return results[-1]["result"]["data"]
    return call


def check_source(source, queries):
    call = archive_reader([source])

    call("observe", {})
    rows = []
    for args in queries:
        preview = call("inspect_binding", args)
        require(preview["selected_object_id"] is None, "Discovery granted a binding")
        if preview["status"] == "ready":
            decision = call("bind_object", args)
            require(decision["selected_object_id"] in preview["candidate_ids"], "Changed candidate")
            rows.append(decision)
        else:
            rows.append(preview)
    return dict(source_id=source["source_id"], source_kind=source["source_kind"], rows=rows)


def compare_missing_mat(source):
    """Compare two independent reads of the same F11 receipt, without extra evidence."""
    args = dict(target_label="mat", attributes={"free": True})
    direct = archive_reader([source])
    direct("observe", {})
    paused = direct("bind_object", args, probe_pause=True)
    inspect = archive_reader([source])
    inspect("observe", {})
    mat = inspect("inspect_binding", args)
    require(mat["status"] == "missing_facts" and mat["followup"] == "inspect_attributes",
            "Unexpected F11 mat evidence")
    other = inspect("bind_object", dict(target_label="table", attributes={"color": "brown"}))
    require(other["status"] == "ready", "Independent role blocked")
    return dict(direct=paused, discovery=mat, independent_binding=other)


def reobserve_cup(first, last):
    """One phone clip only. Derive the missing role before reading the next window."""
    require(first["source_kind"] == last["source_kind"] == "rgb_window"
            and first["evidence_ref"] == last["evidence_ref"]
            and max(first["frames"]) < min(last["frames"]), "Foreign or reordered windows")
    call = archive_reader([first, last])
    call("observe", {})
    memory = remember(first["view"])
    require(memory, "Departure slots unknown")
    args = dict(target_label="cup", attributes={"color": memory["target"]})
    before = call("inspect_binding", args)
    require(before["followup"] == "search_again", "No reason to reobserve")
    call("observe", {})
    decision = choose(memory, last["view"])
    require(decision, "Missing target or protected slot changed")
    neutral = call("inspect_binding", dict(target_label="cup"))
    after = call("inspect_binding", args)
    require(neutral["status"] == "ambiguous" and after["status"] == "ready"
            and after["observation_id"] != before["observation_id"]
            and after["scene_version"] > before["scene_version"], "Unresolved or stale evidence")
    binding = call("bind_object", args)
    require(binding["selected_object_id"] == decision["selected"]
            and binding["observation_id"] == after["observation_id"]
            and last["objects"][decision["leave"]]["color"] == decision["protected"],
            "Selection or protection disagrees with memory")
    return dict(before=before, without_memory=neutral["status"], after=binding, decision=decision,
                frames=[first["frames"], last["frames"]], scope="archived_slot_binding_only")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    replay = replay_report(args.report, args.reference)
    report = dict(replay=replay, inventories=[], physical_result_verified=False)
    if args.scene:
        queries = [dict(target_label=k, attributes=v) for k, v in (
            ("bowl", {"color": "pink"}), ("rack", {}), ("box", {"has_items": False}),
            ("mat", {"free": True}), ("cup", {"color": "blue"}), ("table", {"color": "brown"}))]
        sources = json.loads(args.scene.read_text(encoding="utf-8"))["sources"]
        by_id = {s["source_id"]: s for s in sources}
        require(len(by_id) == len(sources), "Duplicate inventory")
        for source in sources:
            if source["source_kind"] != "manual_reference":
                report["inventories"].append(check_source(source, queries))
        require(report["inventories"], "No usable inventories")
        if "F11" in by_id:
            report["missing_mat"] = compare_missing_mat(by_id["F11"])
        report["cup_trials"] = {}
        for k in ("A", "B"):
            start, end = by_id.get(f"phone_{k}_departure"), by_id.get(f"phone_{k}_final")
            report["cup_trials"][k] = (reobserve_cup(start, end) if start and end
                                       else {"status": "missing_window"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(replay["status"], len(replay["comparisons"]), "queries,", len(report["inventories"]), "sources")


if __name__ == "__main__":
    main()
