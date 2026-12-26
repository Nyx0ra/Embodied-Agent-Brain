"""Create and reopen reviewed 619 sessions with the host's own registry and journal."""
from copy import deepcopy
from dataclasses import asdict

from .action_evidence import _id
from .topagent_handoff import _latest
from .topagent_story import _rules
from .v6_log import _require, digest


def goal_configuration(options):
    """Keep task parameters immutable. The issuer's later reply has its own audit link."""
    opts = dict(options or {})
    opts.pop("clarification", None)
    return digest(opts)


def _context(number, registry, action_names, ports, include_hume):
    from agent_v1.object_binding import SOURCE_SHA256

    catalog = []
    for name in sorted(action_names):
        spec = registry.get(name)
        _require(spec is not None and spec.role == "action", "unregistered_story_action")
        catalog.append(dict(name=name, version=spec.version, parameters=spec.parameters,
                            approval=spec.requires_approval, meta=spec.meta))
    return dict(number=number, actions=digest(catalog), selector=SOURCE_SHA256, hume=include_hume,
                goal=goal_configuration(ports["options_for"]() if ports.get("options_for") else None),
                catalog=digest(ports.get("catalog")), stations=digest(ports.get("stations")),
                view_budget=ports.get("view_budget", 1))


def connect_story(instruction, *, number, run_id, task_id, evidence, registry_for, action_names,
                  client, limits, scene_version=0, checkpoint=None, include_hume=False, **host_options):
    """Use planning.start_story for a new task. Never copy a bound registry on restore.

    evidence is the same dict of trusted callbacks passed to start_story. Supply only
    the host actions actually enabled for this task. The caller owns the original
    registry, external controller lease, raw evidence and pending-call reconciliation.
    No tool, transport or client is invoked here.
    """
    from agent_v1 import integration, object_binding, observation
    from agent_v1.scene_bridge import continuation, planning

    _rules(number)
    _require(_id(run_id) and _id(task_id) and type(include_hume) is bool, "explicit_story_context_required")
    ports = dict(evidence)
    for key in ("stations", "catalog"):
        if key in ports:
            ports[key] = deepcopy(ports[key])
    _require(not set(ports).intersection({"actions", "bindings", "native_registry", "session_for",
                                         "provider", "number"}), "reserved_evidence_port")
    _require(isinstance(action_names, (tuple, list)) and action_names and
             all(map(_id, action_names)) and len(set(action_names)) == len(action_names),
             "explicit_story_actions_required")
    if checkpoint is None:
        host = planning.start_story(instruction, number=number, run_id=run_id, task_id=task_id,
                                    client=client, limits=limits, scene_version=scene_version,
                                    evidence=ports, registry_for=registry_for, action_names=action_names,
                                    include_hume=include_hume,
                                    **host_options)
        host.state["story_context"] = _context(number, host.registry, action_names, ports, include_hume)
        return host

    saved = checkpoint["state"]
    _require(saved["integration"] is True and (saved["run_id"], saved["task_id"], saved["instruction"]) ==
             (run_id, task_id, instruction), "different_story_session")
    _require(saved.get("story_context", {}).get("number") == number, "different_story")
    _require(asdict(limits) == checkpoint["limits"], "changed_session_limits")
    provider = object_binding.load_provider()
    host = None

    def session_for():
        _require(host is not None, "no_session_during_restore")
        return host

    original = registry_for(provider, session_for)
    _require(all(original.get(name) and original.get(name).role == "action" for name in action_names),
             "unregistered_story_action")
    registry = continuation.story_registry(
        provider, number, actions=[original.get(name) for name in action_names],
        native_registry=original, session_for=session_for, **ports)
    if include_hume:
        search = original.get(observation.HUME)
        _require(search and search.role == "observe", "missing_external_observe_hume")
        registry.register(search)
    planning._describe(registry, number)
    _require(not integration.problems(registry) and
             _context(number, registry, action_names, ports, include_hume) == saved["story_context"],
             "changed_story_registry")
    # agent_v1 forces require_action for every integration, including when its
    # caller passed False. Restore uses the resulting state, not the argument.
    host_options.pop("require_action", None)
    _require(saved["require_action"] is True, "changed_story_requirement")
    host = continuation.reviewed_session_class().restore(
        checkpoint, client=client, registry=registry, **host_options)
    # No old observation (even a pending approval) can drive a new handoff.
    # A pending external/unknown call is still owned by the original host.
    host.state["story_restart_seq"] = host.state["seq"]
    return host


def story_progress(host):
    """Read the host's last decision, preserving even exhausted or unresolved work."""
    from agent_v1.scene_bridge.budget import planning_budget

    state = host.state
    last = _latest(state["observations"])
    pending = host.pending or {}
    active = next((s for s in state["steps"] or () if s["role"] == "action"
                   and s.get("call_id") not in state["verified_actions"]), None)
    query = pending.get("kind") in ("external", "unknown_outcome")
    actions = [c for c in state["calls"].values() if c["role"] == "action"]
    action = next((c for c in reversed(actions) if c.get("preflight")), {})
    recommendation = next((e for e in reversed(host.audit)
                           if e.get("stage") == "story_recommendation" and e["event"] == "skill_io"), {})
    budget = planning_budget(host)
    reason = recommendation.get("reason")
    decision = recommendation.get("decision", "observe")
    if host.status == "completed":
        decision, reason = "complete", recommendation.get("reason")
    elif query:
        decision, reason = "wait", "query_original_call"
    elif pending.get("kind") == "user":
        decision, reason = "clarify", pending.get("question")
    elif budget["planning_blockers"] and (not pending or pending["kind"] == "missing"):
        decision, reason = "pause", budget["planning_blockers"][0]
    elif pending.get("kind") == "missing":
        decision, reason = "pause", pending["missing"]
    elif last and last["seq"] <= state.get("story_restart_seq", -1):
        decision, reason = "observe", "observe_after_restart"
    elif pending:
        decision, reason = "wait", pending["kind"]
    elif active and active.get("state") in ("failed", "denied"):
        decision, reason = "report", active["state"]
    elif active and active.get("state") in ("executed", "uncertain"):
        decision, reason = "observe", "verify_original_action"
    elif last and recommendation.get("reviewed_observation_id", recommendation.get("observation_id")) != last["observation_id"]:
        decision, reason = "review", "review_latest_observation"
    elif decision == "review_action" and not active and state["plan_version"] and budget["replan_blockers"]:
        decision, reason = "pause", budget["replan_blockers"][0]
    judgments = {e["target"]: e for e in host.audit if e["event"] == "verification"}
    unresolved = []
    for call in actions:
        cid = call["call_id"]
        if not call.get("attempted") or cid in state["verified_actions"]:
            continue
        verdict = judgments.get(cid, {})
        unresolved.append(dict(call_id=cid, step_id=call["step_id"], skill=call["skill"],
                               status=call["status"], verdict=verdict.get("verdict"),
                               reason=verdict.get("reason"), evidence=deepcopy(verdict.get("evidence", []))))
    verified = [dict(call_id=cid, step_id=state["calls"][cid]["step_id"],
                     skill=state["calls"][cid]["skill"], plan_version=state["calls"][cid]["plan_version"],
                     verify_call_id=judgments[cid]["call_id"], effect=judgments[cid]["reason"],
                     evidence=deepcopy(judgments[cid]["evidence"]))
                for cid in state["verified_actions"]]
    return dict(story=state.get("story_context", {}).get("number"), run_id=host.run_id,
                task_id=host.task_id, status=host.status, plan_version=state["plan_version"],
                scene_version=state["scene_version"], budget=budget,
                observation_id=last["observation_id"] if last else None,
                step_id=active["id"] if active else None, verified_calls=list(state["verified_actions"]),
                verified_steps=verified, unverified_attempts=unresolved,
                station_id=last["data"].get("robot_station") if last else None,
                requested_station=recommendation.get("station_id"),
                navigation_issue=deepcopy(recommendation.get("navigation_issue")),
                approval_id=pending.get("approval_id"), skill=active.get("skill") if active else None,
                next_skill=recommendation.get("next_skill") if decision == "review_action" else None,
                required_skill=recommendation.get("required_skill"),
                operation_view=deepcopy(recommendation.get("operation_view")),
                sources=deepcopy(recommendation.get("sources", {})),
                last_preflight=deepcopy(action.get("preflight")), last_preflight_call=action.get("call_id"),
                pending_call=pending.get("call_id"),
                query_original_only=query, resend=False, decision=decision, reason=reason,
                missing=([pending["missing"]] if pending.get("kind") == "missing"
                         else deepcopy(recommendation.get("missing", []))),
                assisted=recommendation.get("assisted"), execution_authorized=False)
