"""Offline host dispatch only. All poses, tolerances, tools and judgements here are fixtures."""
import asyncio
from dataclasses import replace
from time import time
from unittest.mock import patch
from uuid import uuid4

import pytest
from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolResult, ToolSpec
from scene_memory import SceneMemory
from scene_memory.box_handoff import BoxHandoffGate
from scene_memory.brain_skills import (
    AttemptImageContract, SELECT_IMAGES_TOOL, SUMMARIZE_ATTEMPT_TOOL, register_brain_skills,
)
from scene_memory.handoff_review import HandoffScope
from scene_memory.host_bridge import build_task_service
from scene_memory.nav_handoff_adapter import (
    NavigationCorrelation, write_handoff_confirmation, write_navigation_snapshot,
)
from scene_memory.working_memory import ExecutionContract
from test_box_ledger import publish_box_checks, write_box_config
from test_brain_skills import _sample_adapter_spec, _sample_handoff_profile, _write_adapter_evidence
from test_fused_memory import fused_payload


class FixtureProvider:
    """A local tool that returns the supplied result and never contacts a platform."""
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def execute(self, arguments, context):
        self.calls.append(context.call_id)
        # The Windows host may timestamp two successive journal events at the same tick.
        await asyncio.sleep(0.025)
        return self.result

    async def cancel(self, context):
        return True


NAV = "execution.g1.navigate_to_station"
BOX = "execution.fixture.whole_box"
OBSERVE = "state.fixture.box_camera"


@pytest.mark.parametrize(("site", "adaptation", "terminal_role"), [
    ("803", "native", "post_attempt_observe"), ("619", "verified", "post_attempt_observe"),
    ("619", "missing-check", "post_attempt_observe"), ("619", "missing-spec", "post_attempt_observe"),
    ("803", "native", "unassigned"),
    ("803", "wrong-map", "post_attempt_observe"),
    ("803", "wrong-zone", "post_attempt_observe"), ("803", "missing-config", "post_attempt_observe"),
])
def test_box_chain_requires_site_handoff_and_verified_placement(tmp_path, site, adaptation, terminal_role):
    async def run():
        service = build_task_service(None, tmp_path / site)
        agent = service.agent
        try:
            await run_chain(agent, site, adaptation, terminal_role)
        finally:
            await service.close()
    asyncio.run(run())


async def run_chain(agent, site, adaptation, terminal_role):
    session = agent.create_session("Table-to-floor box fixture", f"fixture-{site}", "fixture")
    payload = fused_payload()
    payload.update(map_version=f"fixture-{site}-map", region_id=f"fixture-{site}-table")
    for obj, label in zip(payload["objects"], ("box", "floor zone"), strict=True):
        obj["label"] = label
    scene = SceneMemory.from_fused_snapshot(payload, facts=[], relations=[])
    item, zone = tuple(scene.objects)
    spec = _sample_adapter_spec()
    trained = spec.configuration.trained_end_effector
    deployed = trained if site == "803" else spec.configuration.deployed_end_effector
    profile = replace(_sample_handoff_profile(), profile_id=f"fixture-{site}-station",
                      end_effector=deployed, map_version="fixture-other-map" if adaptation == "wrong-map" else scene.snapshot.map_version,
                      reference_point="radar_imu", adapter_spec=spec if adaptation in ("verified", "missing-check") else None)

    def image(role):
        ref = agent.memory.put_resource(role.encode(), "image/jpeg", "synthetic camera bytes")
        ref = replace(ref, metadata=dict(camera="head", width=8, height=8, role=role))
        agent.memory.register_resource(ref)
        return ref

    before, after, terminal = (image(role) for role in ("before", "after", terminal_role))
    def session_aliases(current):
        # This legacy host needs an alias provider. Bind each image to its own journal record.
        records = agent.memory.search(filters={"session_id": current.id, "task_id": current.task_id,
                                               "event_type": "tool_finished"}, limit=100)
        return {f"fixture-{ref.id}": {"resource_id": ref.id, "record_id": r.id}
                for r in records if r.source in (BOX, OBSERVE) for ref in r.resource_refs}

    register_brain_skills(agent, profiles={profile.profile_id: profile},
                          box_execution_tools=(BOX,),
                          image_references_provider=session_aliases,
                          image_contracts={BOX: AttemptImageContract(BOX, OBSERVE, post_observe_role="post_attempt_observe")})
    def register(name, domain, result):
        provider = FixtureProvider(result)
        schema = {"type": "object"}
        agent.registry.register(ToolSpec(name, domain, "offline fixture", schema, schema, "fixture"), provider)
        return provider

    async def call(name, args):
        return await agent._dispatch(session, Decision("call_tool", {"name": name, "arguments": args}), 0, 30)

    goal_uuid = str(uuid4())
    request = dict(type="navigate", request_id="fixture-req", source_action_id="fixture-node",
                   coordinate_frame=profile.frame_id, goal=dict(g_x=1.0, g_y=0.0, g_yaw=0.0))
    pose = {"header": {"frame_id": profile.frame_id, "stamp": {"sec": 10, "nanosec": 1}},
            "pose": {"position": {"x": 1.0, "y": 0.0, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}}
    response = dict(type="result", request_id="fixture-req", data=dict(
        ros_goal_status=4, result=dict(success=True, reason="arrived", final_pose=pose)))
    register(NAV, Domain.EXECUTION, ToolResult(response))
    box = register(BOX, Domain.EXECUTION, ToolResult({}, resource_refs=(before, after)))
    register(OBSERVE, Domain.STATE, ToolResult({}, resource_refs=(terminal,)))
    with pytest.raises(ToolError) as unbound:
        await call(BOX, {})
    assert unbound.value.kind == Failure.PRECONDITION and not box.calls
    agent.bind_task(session.id, scene, item_ids=(item,), receptacle_id=zone,
                    execution_contracts=(ExecutionContract(NAV, "navigate"),))
    request = dict(request, item_id=item)
    nav = await call(NAV, request)
    assert nav["status"] == "completed"
    nav_id = nav["call_id"]
    scope = HandoffScope(session.task_id, nav_id, goal_uuid, profile.profile_id, "snapshot-1")
    correlation = NavigationCorrelation(nav_id, "fixture-node", "fixture-req", goal_uuid, "fixture-correlation")
    write_navigation_snapshot(agent.memory, session_id=session.id, scope=scope, map_version=profile.map_version,
                              request=request, response=nav["result"]["payload"], correlation=correlation)

    config_ref = f"fixture-{site}-box-config"
    config = write_box_config(agent, session, item, item if adaptation == "wrong-zone" else zone,
                              configuration_ref=config_ref, scene_version=scene.snapshot.map_version, timestamp=time())
    cfg_record = agent.memory.search(filters={"session_id": session.id, "event_type": "attempt_config"})[0]
    gate = BoxHandoffGate(scope, spec.configuration.checkpoint_id, trained, config_ref,
                          "unregistered-config" if adaptation == "missing-config" else cfg_record.id)
    other = agent.create_session("Independently bound task", f"fixture-other-{site}", "fixture")
    agent.bind_task(other.id, scene, item_ids=(item,), receptacle_id=zone,
                    execution_contracts=(ExecutionContract(BOX, "place"),))
    with pytest.raises(ToolError) as wrong_contract:
        await agent._dispatch(other, Decision("call_tool", {"name": BOX, "arguments": {
            "item_id": item, "receptacle_id": zone, "configuration_ref": config_ref}}), 0, 30)
    assert wrong_contract.value.kind == Failure.PRECONDITION and not box.calls
    agent.bind_task(session.id, scene, item_ids=(item,), receptacle_id=zone,
                    execution_contracts=(ExecutionContract(BOX, "place", box_handoff_gate=gate),),
                    verification_tools=(SUMMARIZE_ATTEMPT_TOOL,))
    box_args = dict(item_id=item, receptacle_id=zone, configuration_ref=config_ref)
    # A planner can ask for the tool immediately after "arrived"; the provider must not run.
    with pytest.raises(ToolError) as no_handoff:
        await call(BOX, box_args)
    assert no_handoff.value.kind == Failure.PRECONDITION and not box.calls

    checks = dict(standstill=True, control_released=True, handoff_accepted=True, manually_aligned=False,
                  end_effector=deployed, posture=profile.posture, load=profile.load)
    for check, value in checks.items():
        write_handoff_confirmation(agent.memory, session_id=session.id, scope=scope, check=check, value=value,
                                   origin="human", source_ref=f"fixture-{site}-{check}")
    if profile.adapter_spec:
        skip = ("action_order",) if adaptation == "missing-check" else ()
        _write_adapter_evidence(agent.memory, session.id, session.task_id, spec, skip=skip)
    if adaptation.startswith(("missing", "wrong")):
        with pytest.raises(ToolError) as no_adapter:
            await call(BOX, box_args)
        assert no_adapter.value.kind == Failure.PRECONDITION and not box.calls
        assert not agent.ledgers[session.id].complete()
        return

    # Both configurations existed when the coarse host clock recorded tool_started.
    # Only the gate's immutable choice identifies the attempt being dispatched.
    agent.memory.write(replace(cfg_record, id=str(uuid4()), payload={
        "attempt_config": dict(config, rule_ref="different-rule")}))
    def coarse_clock_record(**kwargs):
        if kwargs["event_type"] == "tool_started" and kwargs["source"] == BOX:
            kwargs["timestamp"] = cfg_record.timestamp
        return Record(**kwargs)
    with patch("primitive_vla.tools.router.Record", coarse_clock_record):
        moved = await call(BOX, box_args)
    assert moved["status"] == "completed" and box.calls == [moved["call_id"]]
    start, = agent.memory.search(filters={"session_id": session.id, "event_type": "tool_started", "call_id": moved["call_id"]})
    assert start.payload.get("attempt_config_record_id") == cfg_record.id and start.payload["arguments"] == box_args
    proof = agent.memory.search(filters={"session_id": session.id, "event_type": "box_handoff_review"}, limit=10)
    assert any(r.payload["current_release_eligible"] and r.payload["assistance"] == "human_confirmed" for r in proof)
    await asyncio.sleep(0.025)
    observed = await call(OBSERVE, {})
    pair = (await call(SELECT_IMAGES_TOOL, {"call_id": moved["call_id"]}))["result"]["payload"]
    if terminal_role != "post_attempt_observe":
        assert pair["status"] == "unknown" and "post-attempt" in pair["reason"]
        assert not agent.ledgers[session.id].complete()
        return
    assert pair["status"] == "paired"
    assert (pair["before"]["resource_id"], pair["before"]["call_id"]) == (before.id, moved["call_id"])
    assert (pair["terminal"]["resource_id"], pair["terminal"]["call_id"]) == (terminal.id, observed["call_id"])
    await publish_box_checks(agent, session, moved["call_id"], config, resource=terminal)
    verification = await call(SUMMARIZE_ATTEMPT_TOOL, dict(task_kind="box_to_floor", execution_call_id=moved["call_id"]))
    summary = verification["result"]["payload"]
    assert summary["outcome"] == "success" and len(summary["checks"]) == 4
    assert summary["effect"]["receptacle_id"] == zone and agent.ledgers[session.id].complete()
    done = await agent._dispatch(session, Decision("finish", {"outcome": "success", "message": "offline fixture"}), 0, 30)
    assert done["status"] == "completed"
