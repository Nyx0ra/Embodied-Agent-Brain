"""Real v1.2.5 return, observation and recovery control flow with local fixtures."""
from collections import deque
from copy import deepcopy
from dataclasses import replace

import pytest

from scene_memory.topagent_binding import binding_specs
from scene_memory.topagent_cycle import (
    attach_native_returns, capture_reviewed_return, control_problem, cycle_advice,
    handoff_problem, original_receipt,
)
from scripts.check_619_topagent import client_for


def pending_action(*, native=True, capture=True, verdict="success"):
    pytest.importorskip("agent_v1.external")
    from agent_v1.external import ControllerLease, build_registry
    from agent_v1.orchestrator import AgentSession
    from agent_v1.tools import SkillSpec, ToolRegistry
    from agent_v1.whole_body import WHOLE_BODY

    class CapturedSession(AgentSession):
        def deliver(self, reply):
            with capture_reviewed_return(self, reply):
                return super().deliver(reply)

    views, recovery, submissions = [], [], []
    lease = ControllerLease()
    skill = "push_chair"
    task, step, _, _ = WHOLE_BODY[skill]
    prepared = dict(task=task, step=step, artifact_id="fixture-preparation")
    objects = {"chair": dict(noun="chair", pushable=True), "table": dict(noun="table")}
    args = dict(chair_id="chair", table_id="table")
    lookup_reply = {}

    def lookup(run_id, task_id, call_id):
        assert (run_id, task_id, call_id) == (host.run_id, host.task_id, submissions[0][2])
        return lookup_reply

    def observe(_, ctx):
        target = ctx.target
        data = dict(run_id=ctx.run_id, task_id=ctx.task_id, scene_version=ctx.scene_version,
                    observation_call_id=ctx.call_id, evidence_ref="frame-" + ctx.call_id,
                    after_call_id=target["call_id"] if target else None, synthetic=False,
                    source_kind="coral", source_id="fixture-camera", clock_id="controller",
                    exposure_ns=50 if target else 1,
                    robot_station="workbench", pose_id="fixture-pose", objects=objects)
        if target:
            call = target["call_id"]
            before_audit = not any(row["event"] == "receipt" and row["call_id"] == call
                                   for row in host.audit)
            original = original_receipt(host, target, lookup)
            problem = handoff_problem(original, before_ns=1, clock_id="controller", exposure_ns=50)
            views.append((before_audit, problem))
            if problem:
                return dict(status="rejected", data=dict(reason=problem))
        return dict(status="ok", observations=[dict(subject="world", data=data)])

    def verify(_, ctx):
        return dict(status="ok", conclusion=verdict, reason="Independent test observation",
                    evidence=[ctx.observations[-1]["observation_id"]] if verdict != "uncertain" else [])

    def recover(packet):
        recovery.append(packet)
        return {**{k: packet[k] for k in ("run_id", "task_id", "call_id")}, "options": []}

    native_registry = build_registry(provider=None, observe=observe, verify_effect=verify,
                                     still_current=lambda *_: True, active_controllers=list,
                                     submit=lambda _: pytest.fail("No external dispatch"),
                                     recovery=recover, lease=lease)

    def begin(_, ctx):
        key = (ctx.run_id, ctx.task_id, ctx.call_id)
        submissions.append(key)
        if native:
            lease.claim(key)
        return dict(status="pending", data=dict(handoff=prepared))

    registered = native_registry.get(skill)
    spec = replace(registered, handler=begin, meta=dict(registered.meta, native_return=native))
    registry = ToolRegistry((*binding_specs(), spec))
    schema = dict(type="object", properties={}, additionalProperties=False)
    for name, role, handler in (("observe", "observe", observe), ("verify_effect", "verify", verify)):
        registry.register(SkillSpec(name, "Fixture evidence", schema, handler, role=role,
                                    meta=dict(provider="external")))
    attach_native_returns(registry, native_registry if native else None)
    turns = deque([("observe", {}), ("decompose", dict(goals=[dict(id="g", goal="test return")])),
                   ("bind_object", dict(target_label="chair")), ("bind_object", dict(target_label="table")),
                   ("bind_skills", dict(steps=[dict(id="s", goal="g", skill=skill, args=args)])),
                   (skill, dict(args, step_id="s"))])
    session = CapturedSession if capture else AgentSession
    host = session("Observe and review a prepared return", client=client_for(turns), registry=registry,
                   integration=True, scene_version=1, run_id="run", task_id="task")
    assert host.run(len(turns))["status"] == "waiting_approval", host.audit[-5:]
    host.approve(host.pending["approval_id"], True, operator="operator")
    assert host.status == "waiting_external" and len(submissions) == 1
    run_id, task_id, call_id = submissions[0]
    control = dict(prepared, control_returned=True, clock_id="controller", operation_start_ns=10,
                   execution_ended_ns=20, control_release_ns=40, standstill_ns=35,
                   private_receipt_note="fixture archive detail")
    stamps = dict(control_accepted=5, StopMove=25, BalanceStand=35, receiver_accepted=40)
    control["control_events"] = {kind: dict(run_id=run_id, task_id=task_id, call_id=call_id,
                                            kind=kind, status="completed", source_ref=kind + "-record",
                                            clock_id="controller", at_ns=at_ns)
                                 for kind, at_ns in stamps.items()}
    reply = dict(run_id=run_id, task_id=task_id, call_id=call_id, scene_version=host.pending["scene_version"],
                 result=dict(status="ok", data=control))
    lookup_reply.update(deepcopy(reply))
    return host, reply, lookup, lookup_reply, views, recovery, lease


def test_native_delegate_accepts_original_before_auto_observation_and_restores():
    CorrelationError = pytest.importorskip("agent_v1.orchestrator").CorrelationError

    host, reply, lookup, lookup_reply, views, _, lease = pending_action(capture=False)
    call = reply["call_id"]
    bad = deepcopy(reply)
    bad["result"]["data"]["artifact_id"] = "foreign"
    with pytest.raises(CorrelationError):
        host.deliver(bad)
    assert lease.owner == (reply["run_id"], reply["task_id"], call)
    assert not views and host.pending["call_id"] == call

    accepted = host.deliver(reply)
    assert views == [(True, None)] and lease.owner is None
    assert accepted["verification"]["verdict"] == "success" and host.state["verified_actions"] == [call]
    assert set(accepted["data"]) == {"task", "step", "artifact_id", "control_returned", "native_return_sha256"}
    restored = type(host).restore(host.checkpoint(), client=host.client, registry=host.registry)
    action = restored.state["calls"][call]
    assert original_receipt(restored, action, lookup) == reply
    for field in ("step_id", "skill"):
        assert original_receipt(restored, dict(action, **{field: "different"}), lookup) is None
    assert cycle_advice(restored, "s", receipt_for=lookup)["reported_control"]["standstill_ns"] == 35
    with pytest.raises(CorrelationError):
        host.deliver(reply)
    lookup_reply["result"]["data"].pop("private_receipt_note")
    assert original_receipt(restored, action, lookup) is None


@pytest.mark.parametrize("field", ["run_id", "task_id", "call_id", "scene_version", "result"])
def test_native_lookup_change_is_refused_even_before_audit(field):
    host, reply, _, lookup_reply, views, _, lease = pending_action()
    if field == "result":
        lookup_reply[field]["data"]["standstill_ns"] += 1
    elif field == "scene_version":
        lookup_reply[field] += 1
    else:
        lookup_reply[field] = "wrong"
    assert host.deliver(reply)["verification"]["verdict"] == "observation_failed"
    assert views == [(True, "missing_control_receipt")]
    assert lease.owner is None and not host.state["verified_actions"]


@pytest.mark.parametrize(("status", "conclusion", "expected"), [
    ("failed", "success", "conflict"), ("rejected", "failure", "failure"),
])
def test_native_attempted_failure_can_be_reviewed_and_cannot_succeed(status, conclusion, expected):
    host, reply, lookup, lookup_reply, views, recovery, lease = pending_action(verdict=conclusion)
    reply["result"]["status"] = lookup_reply["result"]["status"] = status
    out = host.deliver(reply)
    assert views == [(True, None)] and lease.owner is None
    assert out["verification"]["verdict"] == expected and not host.state["verified_actions"]
    assert control_problem(reply) == "execution_result_required"
    assert cycle_advice(host, "s", receipt_for=lookup)["decision"] == "report_failure"
    assert len(recovery) == (1 if expected == "failure" else 0)
    if recovery:
        assert recovery[0]["outcome"]["executor_status"] == status


def test_declined_native_action_leaves_lease_until_attempted_return():
    CorrelationError = pytest.importorskip("agent_v1.orchestrator").CorrelationError
    host, reply, _, lookup_reply, views, _, lease = pending_action()
    bad = deepcopy(reply)
    bad["result"]["status"] = "rejected"
    bad["result"]["data"]["sent"] = False
    lookup_reply.update(bad)
    with pytest.raises(CorrelationError):
        host.deliver(bad)
    assert host.pending["call_id"] == reply["call_id"] and not views and lease.owner is not None


@pytest.mark.parametrize(("captured", "modified", "expected"), [
    (False, False, "observation_failed"), (True, False, "success"),
    (True, True, "observation_failed"),
])
def test_ordinary_return_keeps_legacy_match_and_requires_exact_live_envelope(captured, modified, expected):
    host, reply, lookup, lookup_reply, views, _, _ = pending_action(native=False, capture=captured)
    if modified:
        # TopAgent's public trace removes this field. Comparing trace projections
        # could accept the post-hoc substitute during the automatic observation.
        lookup_reply["result"]["data"].pop("private_receipt_note")
    out = host.deliver(reply)
    assert out["verification"]["verdict"] == expected and views[0][0] is True
    action = host.state["calls"][reply["call_id"]]
    assert original_receipt(host, action, lookup) == (None if modified else reply)
