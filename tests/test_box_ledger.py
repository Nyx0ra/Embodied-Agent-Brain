"""Synthetic whole-box outcomes through the ordinary TaskAwareAgent dispatch path."""
import asyncio
from dataclasses import replace
from time import time

import pytest
from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolResult, ToolSpec
from scene_memory.box_outcome import BOX_CHECKS
from scene_memory.brain_skills import SUMMARIZE_ATTEMPT_TOOL, register_brain_skills
from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract
from test_host_task_chain import fixture_geometry, register
from test_ledger_effects import EffectVerifier


def write_box_config(agent, session, item_id, floor_zone, *, configuration_ref,
                     rule_ref="box-v1", scene_version=None, timestamp=None):
    if scene_version is None:
        scene_version = agent.ledgers[session.id].view()["scene_version"]
    config = dict(task_kind="box_to_floor", object_id=item_id, floor_zone=floor_zone,
                  rule_ref=rule_ref, configuration_ref=configuration_ref, scene_version=scene_version,
                  terminal_predicate="placed", receptacle_id=floor_zone)
    agent.memory.write(Record(session.id, session.task_id, "fixture.setup", Domain.STATE,
                              "attempt_config", "recorded", {"attempt_config": config},
                              timestamp=time() - 1 if timestamp is None else timestamp))
    return config


async def publish_box_checks(agent, session, execution_call_id, config, *, overrides=None, resource=None):
    """Fixture-only independent judgements, published after the actual execution record."""
    end = next(r for r in agent.memory.search(filters={"session_id": session.id, "call_id": execution_call_id})
               if r.event_type == "tool_finished")
    async with asyncio.timeout(2):
        while time() <= end.timestamp:
            await asyncio.sleep(0.001)
    rows = []
    for check in BOX_CHECKS:
        ref = resource or agent.memory.put_resource(check.encode(), "application/octet-stream", "fixture")
        observation = dict(config, execution_call_id=execution_call_id, check=check,
                           value=(overrides or {}).get(check, True), source="human_review", verifier="reviewer")
        rows.append(await agent.observations.publish(
            session_id=session.id, task_id=session.task_id, source="fixture.independent-review",
            payload={"related_call_id": execution_call_id, "scene_version": config["scene_version"],
                     "attempt_observation": observation}, resource_refs=(ref,)))
    return rows


class BoxFixture:
    async def execute(self, arguments, context):
        # Ensure a strictly ordered lifecycle on coarse Windows clocks.
        await asyncio.sleep(0.025)
        return ToolResult({})

    async def cancel(self, context):
        return True


@pytest.mark.parametrize(("exit_mode", "tipped"), [
    ("error", True), ("timeout", True), ("error", False), ("reported_timeout", False)])
def test_abnormal_box_exit_retains_physical_result_and_controls_recovery(tmp_path, exit_mode, tipped):
    class AbortingBox(BoxFixture):
        async def execute(self, arguments, context):
            if exit_mode == "timeout":
                await asyncio.Event().wait()
            await asyncio.sleep(0.025)
            if exit_mode == "reported_timeout":
                return ToolResult({"status": "timeout"})
            raise ToolError(Failure.EXECUTION, "controller aborted")

    async def run():
        service = build_task_service(None, tmp_path)
        agent = service.agent
        try:
            session = agent.create_session("recover box", "fixture", "fixture")
            scene = fixture_geometry()
            item, zone = sorted(scene.objects)[:2]
            register_brain_skills(agent)
            schema = {"type": "object"}
            agent.registry.register(ToolSpec("box", Domain.EXECUTION, "fixture", schema, schema, "fixture",
                                             timeout=0.1, execution_mode="async"), AbortingBox())
            register(agent, session, "recover", Domain.EXECUTION)
            agent.bind_task(session.id, scene, item_ids=(item,), receptacle_id=zone,
                            execution_contracts=(ExecutionContract("box", "place"), ExecutionContract("recover", "recover")),
                            verification_tools=(SUMMARIZE_ATTEMPT_TOOL,))
            config = write_box_config(agent, session, item, zone, configuration_ref="box-fixture")
            async def call(name, args):
                return await agent._dispatch(session, Decision("call_tool", {"name": name, "arguments": args}), 0, 10)
            args = dict(item_id=item, receptacle_id=zone, configuration_ref="box-fixture")
            result = await call("box", args)
            native_call = agent.router.calls[result["call_id"]]
            await asyncio.wait_for(native_call.done.wait(), timeout=3)
            assert native_call.status == ("completed" if exit_mode == "reported_timeout" else "failed")
            if exit_mode != "reported_timeout":
                assert native_call.error.kind == (Failure.TIMEOUT if exit_mode == "timeout" else Failure.EXECUTION)
            rows = await publish_box_checks(agent, session, result["call_id"], config,
                                            overrides={"stable_on_floor": not tipped})
            verified = (await call(SUMMARIZE_ATTEMPT_TOOL, {"task_kind": "box_to_floor",
                             "execution_call_id": result["call_id"]}))["result"]
            summary = verified["payload"]
            assert "effect" not in summary
            assert not agent.ledgers[session.id].complete()
            execution = agent.ledgers[session.id].view()["executions"][-1]
            assert execution["status"] == native_call.status
            if tipped:
                assert (summary["outcome"], verified["verification"]["conclusion"]) == ("failed", "failure")
                assert set(summary["scanned_observation_record_ids"]) == {r.id for r in rows}
                assert agent.ledgers[session.id].active_goals()[0].status == "failed_needs_recovery"
                assert (await call("recover", args))["status"] == "completed"
            else:
                expected_status = "timeout" if exit_mode == "reported_timeout" else "failed"
                assert summary["outcome"] == "unknown" and expected_status in summary["reason"]
                with pytest.raises(ToolError) as blocked:
                    await call("recover", args)
                assert blocked.value.kind == Failure.PRECONDITION
        finally:
            await service.close()
    asyncio.run(run())


@pytest.mark.parametrize("branch", ["success", "async_success", "late_conflict", "missing_zone", "conflict",
                                     "tipped", "wrong_scene", "wrong_checkpoint"])
def test_box_effect_decides_continuation_on_one_bound_goal(tmp_path, branch):
    async def run():
        scene = fixture_geometry()
        item, zone = sorted(scene.objects)[:2]   # Synthetic role bindings on archived scene geometry.
        service = build_task_service(None, tmp_path)
        agent = service.agent
        session = agent.create_session("fixture: move box from table to floor zone", "fixture", "fixture")
        register_brain_skills(agent)
        name = "execution.fixture.whole_box"
        schema = {"type": "object"}
        agent.registry.register(ToolSpec(name, Domain.EXECUTION, "fixture", schema, schema, "fixture",
                                execution_mode="async" if branch == "async_success" else "sync"), BoxFixture())
        agent.bind_task(session.id, scene, item_ids=(item,), receptacle_id=zone,
                        execution_contracts=(ExecutionContract(name, "place"),),
                        verification_tools=(SUMMARIZE_ATTEMPT_TOOL,))
        ledger = agent.ledgers[session.id]
        config = write_box_config(agent, session, item, None if branch == "missing_zone" else zone,
                                  configuration_ref="fixture-whole-box",
                                  scene_version="wrong" if branch == "wrong_scene" else scene.snapshot.map_version)
        async def dispatch(decision):
            return await agent._dispatch(session, decision, 0, 10)
        carry = Decision("call_tool", {"name": name, "arguments": {
            "item_id": item, "receptacle_id": zone,
            "configuration_ref": "different" if branch == "wrong_checkpoint" else config["configuration_ref"]}})
        call_id = (await dispatch(carry))["call_id"]
        if branch == "async_success":
            async with asyncio.timeout(3):
                while agent.router.calls[call_id].status == "running":
                    await asyncio.sleep(0.005)
        observations = await publish_box_checks(agent, session, call_id, config,
            overrides={"stable_on_floor": False} if branch == "tipped" else {})
        if branch == "conflict":
            row = observations[-1]
            payload = dict(row.payload, attempt_observation=dict(row.payload["attempt_observation"], value=False))
            agent.memory.write(replace(row, id="counter", payload=payload))
        verify = Decision("call_tool", {"name": SUMMARIZE_ATTEMPT_TOOL, "arguments": {
            "task_kind": "box_to_floor", "execution_call_id": call_id}})
        await dispatch(verify)
        native = agent.memory.search(filters={"session_id": session.id, "event_type": "verification"})[0]
        result = native.payload["result"]
        finish = Decision("finish", {"outcome": "success", "message": "fixture"})
        if branch in ("success", "async_success", "late_conflict"):
            claim = result["payload"]["effect"]
            assert claim["value"] is True and claim["predicate"] == "placed"
            assert set(claim["observation_record_ids"]) == {r.id for r in observations}
            assert ledger.complete()
            assert (await dispatch(carry))["call_id"] == call_id
            assert {e["call_id"] for e in ledger.view()["executions"] if e["call_id"]} == {call_id}
            if branch == "late_conflict":
                row = observations[-1]
                payload = dict(row.payload, attempt_observation=dict(row.payload["attempt_observation"], value=False))
                agent.memory.write(replace(row, id="late-counter", timestamp=time(), payload=payload))
                with pytest.raises(ValueError, match="full observation journal"):
                    agent.record_effect(session.id, native.id)
                with pytest.raises(ToolError) as stale:
                    await dispatch(finish)
                assert stale.value.kind == Failure.PRECONDITION
                await dispatch(verify)
                assert not ledger.complete()
            else:
                assert (await dispatch(finish))["status"] == "completed"
        else:
            assert not ledger.complete()
            with pytest.raises(ToolError) as incomplete:
                await dispatch(finish)
            assert incomplete.value.kind == Failure.PRECONDITION
            if branch in ("missing_zone", "conflict", "tipped"):
                assert "effect" not in result["payload"]
                assert result["verification"]["conclusion"] == ("failure" if branch == "tipped" else "uncertain")
                if branch == "tipped":
                    assert ledger.active_goals()[0].status == "failed_needs_recovery"
                    assert native.resource_refs
                assert (await dispatch(carry))["call_id"] == call_id
                assert not ledger.complete()
            if branch == "wrong_checkpoint":
                assert "effect" not in result["payload"]
                assert result["verification"]["conclusion"] == "uncertain"
            await dispatch(Decision("ask_user", {"question": "Check floor evidence or authorize recovery?"}))
            assert session.status == "waiting_user"
        await service.close()
    asyncio.run(run())


def test_gated_execution_rejects_generic_placed_and_unreviewed_followup(tmp_path):
    class FixtureGate:
        attempt_config_record_id = "different-config"

        async def check(self, agent, session, arguments):
            pass

    async def run():
        service = build_task_service(None, tmp_path)
        agent = service.agent
        session = agent.create_session("fixture", "fixture", "fixture")
        scene = fixture_geometry()
        item, zone, other = sorted(scene.objects)[:3]
        register_brain_skills(agent)
        gate = FixtureGate()
        name = "execution.fixture.whole_box"
        schema = {"type": "object"}
        agent.registry.register(ToolSpec(name, Domain.EXECUTION, "fixture", schema, schema, "fixture"), BoxFixture())
        register(agent, session, "other", Domain.EXECUTION)
        register(agent, session, "legacy", Domain.VERIFICATION)
        verifier = EffectVerifier(agent, session)
        verifier.predicate = "placed"
        agent.registry.register(ToolSpec("generic", Domain.VERIFICATION, "fixture", schema, schema, "fixture"), verifier)
        agent.bind_task(session.id, scene, item_ids=(item, other), receptacle_id=zone,
                        execution_contracts=(ExecutionContract(name, "place", box_handoff_gate=gate),
                                             ExecutionContract("other", "place")),
                        verification_tools=("legacy", "generic", SUMMARIZE_ATTEMPT_TOOL))
        config = write_box_config(agent, session, item, zone, configuration_ref="box-fixture")
        pinned_id = agent.memory.search(filters={"event_type": "attempt_config"})[0].id
        gate.attempt_config_record_id = pinned_id
        args = dict(item_id=item, receptacle_id=zone, configuration_ref=config["configuration_ref"])
        async def call(tool, arguments):
            return await agent._dispatch(session, Decision("call_tool", {"name": tool, "arguments": arguments}), 0, 10)
        call_id = (await call(name, args))["call_id"]
        gate.attempt_config_record_id = "different-config"
        for tool in ("legacy", "generic"):
            await call(tool, args)
            assert agent.ledgers[session.id].active_goals()[0].status == "in_progress"
            with pytest.raises(ToolError) as blocked:
                await call("other", dict(item_id=other, receptacle_id=zone))
            assert blocked.value.kind == Failure.PRECONDITION
        await publish_box_checks(agent, session, call_id, config)
        summary = {"task_kind": "box_to_floor", "execution_call_id": call_id}
        await call(SUMMARIZE_ATTEMPT_TOOL, summary)
        assert agent.ledgers[session.id].active_goals()[0].status == "in_progress"
        assert not agent.ledgers[session.id].view()["effects"]
        gate.attempt_config_record_id = pinned_id
        await call(SUMMARIZE_ATTEMPT_TOOL, summary)
        assert agent.ledgers[session.id].active_goals()[0].status == "verified_done"
        await call("other", dict(item_id=other, receptacle_id=zone))
        await service.close()
    asyncio.run(run())
