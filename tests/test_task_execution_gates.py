"""Offline regressions for physical dispatch, native receipts and recovery."""
import asyncio

import pytest
from primitive_vla.contracts import Domain, Record, ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolResult, ToolSpec, Verification
from primitive_vla.tools.execution import ResourceManager
from primitive_vla.tools.registry import ToolRegistry

from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract
from test_host_task_chain import Scripted, fixture_geometry


class Provider:
    def __init__(self, *, wait=False):
        self.calls = []
        self.cancelled = []
        self.release = asyncio.Event()
        if not wait:
            self.release.set()
        self.stop_confirmed = False

    async def execute(self, arguments, context):
        self.calls.append(context.call_id)
        await self.release.wait()
        return ToolResult({"offline": True})

    async def cancel(self, context):
        self.cancelled.append(context.call_id)
        return self.stop_confirmed


def tool(registry, name, provider, *, domain=Domain.EXECUTION, mode="sync", resources=()):
    schema = {"type": "object"}
    registry.register(ToolSpec(name, domain, "offline fixture", schema, schema, "fixture",
                               required_resources=resources, execution_mode=mode), provider)


def decision(name, **arguments):
    return Decision("call_tool", {"name": name, "arguments": arguments})


def bind(agent, session, scene, *contracts, verifiers=()):
    item, zone = sorted(scene.objects)[:2]
    agent.bind_task(session.id, scene, item_ids=(item,), receptacle_id=zone,
                    execution_contracts=contracts, verification_tools=verifiers)
    return {"item_id": item, "receptacle_id": zone}


def test_unbound_execution_from_start_and_reopen_invokes_no_provider(tmp_path):
    async def run():
        work = decision("place")
        end = Decision("ask_user", {"question": "Which scene?"})
        provider = Provider()
        service = build_task_service(Scripted([work, end]), tmp_path)
        tool(service.agent.registry, "place", provider)
        session = service.start("place the item", "g1", "fixture")
        await service.tasks[session.id]
        await service.close()

        reopened = build_task_service(Scripted([work, end]), tmp_path)
        tool(reopened.agent.registry, "place", provider)
        loaded = reopened.agent.load_session(session.id)
        await reopened.respond(loaded.id, "Continue")
        assert provider.calls == []
        assert not any(r.event_type == "tool_started" for r in reopened.agent.memory.history(loaded.id))
        await reopened.close()

    asyncio.run(run())


def test_same_robot_navigation_quarantines_other_motion_but_allows_read_and_stop(tmp_path):
    class ReadOnlyVerifier(Provider):
        async def execute(self, arguments, context):
            self.calls.append(context.call_id)
            return ToolResult(verification=Verification("station", "uncertain", "no independent evidence"))

    async def run():
        service = build_task_service(None, tmp_path)
        agent = service.agent
        agent.router.resources.define_robot("g1", {"base", "arm"})
        scene = fixture_geometry()
        nav, arm, state, verify = Provider(wait=True), Provider(), Provider(), ReadOnlyVerifier()
        tool(agent.registry, "nav", nav, mode="async", resources=("base",))
        tool(agent.registry, "arm", arm, resources=("arm",))
        tool(agent.registry, "observe", state, domain=Domain.STATE)
        tool(agent.registry, "verify", verify, domain=Domain.VERIFICATION)
        first = agent.create_session("nav", "g1", "fixture")
        second = agent.create_session("place", "g1", "fixture")
        args = bind(agent, first, scene, ExecutionContract("nav", "navigate"))
        bind(agent, second, scene, ExecutionContract("arm", "place"))
        call = await agent._dispatch(first, decision("nav", **args), 0, 5)
        call_id = call["call_id"]
        cancel = Decision("cancel_tool", {"call_id": call_id})
        try:
            with pytest.raises(ToolError):
                await agent._dispatch(second, decision("arm", **args), 0, 5)
            assert (await agent._dispatch(first, cancel, 0, 5))["status"] == "stop_unconfirmed"
            with pytest.raises(ToolError):
                await agent._dispatch(second, decision("arm", **args), 0, 5)
            assert arm.calls == []
            assert (await agent._dispatch(second, decision("observe"), 0, 5))["status"] == "completed"
            review = await agent._dispatch(second, decision("verify"), 0, 5)
            assert review["status"] == "completed" and verify.calls == [review["call_id"]]
            nav.stop_confirmed = True
            assert (await agent._dispatch(first, cancel, 0, 5))["status"] == "cancelled"
            assert (await agent._dispatch(second, decision("arm", **args), 0, 5))["status"] == "completed"
            assert agent.ledgers[first.id].view()["executions"][-1]["call_id"] == call_id
        finally:
            nav.stop_confirmed = True
            await service.close()

    asyncio.run(run())


def test_managed_async_receipt_deduplicates_and_only_host_authorizes_retry(tmp_path):
    async def run():
        service = build_task_service(None, tmp_path)
        agent = service.agent
        session = agent.create_session("place", "g1", "fixture")
        provider = Provider(wait=True)
        tool(agent.registry, "place", provider, mode="async")
        args = bind(agent, session, fixture_geometry(), ExecutionContract("place", "place"))
        async def call(attempt, command_id="order-1"):
            return await agent._dispatch(session, decision("place", command_id=command_id,
                                                           attempt=attempt, **args), 0, 5)
        try:
            initial = await call(1)
            assert (await call(1))["call_id"] == initial["call_id"]
            provider.release.set()
            await asyncio.wait_for(agent.router.calls[initial["call_id"]].supervisor, 2)
            ledger = agent.ledgers[session.id]
            assert ledger.view()["executions"][-1]["status"] == "completed"
            assert not ledger.complete()
            receipt = await call(1)
            assert receipt["call_id"] == initial["call_id"] and receipt["status"] == "completed"
            with pytest.raises(ToolError):
                await call(2)
            with pytest.raises(ToolError):
                await call(1, command_id="changed-to-bypass")
            agent.authorize_execution_retry(session.id, "order-1", 2)
            retried = await call(2)
            assert retried["call_id"] != initial["call_id"]
            await asyncio.wait_for(agent.router.calls[retried["call_id"]].supervisor, 2)
            assert provider.calls == [initial["call_id"], retried["call_id"]]
        finally:
            provider.release.set()
            await service.close()

    asyncio.run(run())


def test_late_old_provider_receipt_cannot_release_new_unconfirmed_attempt(tmp_path):
    class LateProvider(Provider):
        def __init__(self):
            super().__init__(wait=True)
            self.old_waiting = asyncio.Event()
            self.old_reply = asyncio.Event()

        async def execute(self, arguments, context):
            self.calls.append(context.call_id)
            if len(self.calls) == 1:
                self.old_waiting.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    await self.old_reply.wait()
                await context.progress({"late_reply": True})
            else:
                await self.release.wait()
            return ToolResult({"offline": True})

    async def run():
        service = build_task_service(None, tmp_path)
        agent = service.agent
        agent.router.resources.define_robot("g1", {"base", "arm"})
        nav, arm = LateProvider(), Provider()
        tool(agent.registry, "nav", nav, mode="async", resources=("base",))
        tool(agent.registry, "arm", arm, resources=("arm",))
        scene = fixture_geometry()
        task = agent.create_session("park", "g1", "fixture")
        other = agent.create_session("place", "g1", "fixture")
        args = bind(agent, task, scene, ExecutionContract("nav", "navigate"))
        bind(agent, other, scene, ExecutionContract("arm", "place"))
        async def launch(attempt):
            result = await agent._dispatch(task, decision("nav", command_id="park", attempt=attempt, **args), 0, 5)
            return agent.router.calls[result["call_id"]]

        async def cancel(call):
            return await agent._dispatch(task, Decision("cancel_tool", {"call_id": call.id}), 0, 5)

        try:
            first = await launch(1)
            await asyncio.wait_for(nav.old_waiting.wait(), 2)
            nav.stop_confirmed = True
            assert (await cancel(first))["status"] == "cancelled"
            agent.authorize_execution_retry(task.id, "park", 2)
            second = await launch(2)
            nav.stop_confirmed = False
            assert (await cancel(second))["status"] == "stop_unconfirmed"
            nav.old_reply.set()
            await asyncio.wait_for(first.supervisor, 2)
            assert agent.router.resources.occupied("g1") == {"base": second.id}
            assert (await launch(1)).id == first.id and nav.calls == [first.id, second.id]
            states = {e["call_id"]: e["status"] for e in agent.ledgers[task.id].view()["executions"]}
            assert states == {first.id: "cancelled", second.id: "stop_unconfirmed"}
            with pytest.raises(ToolError):
                await agent._dispatch(other, decision("arm", **args), 0, 5)
            assert arm.calls == []
        finally:
            nav.old_reply.set()
            nav.stop_confirmed = True
            await service.close()

    asyncio.run(run())


def test_reopen_uses_raw_journal_after_projection_failure_without_replay(tmp_path, monkeypatch):
    async def run():
        import primitive_vla.memory.store as store

        scene = fixture_geometry()
        contract = ExecutionContract("nav", "navigate")
        registry, resources = ToolRegistry(), ResourceManager()
        resources.define_robot("g1", {"base"})
        provider = Provider(wait=True)
        tool(registry, "nav", provider, mode="async", resources=("base",))
        service = build_task_service(None, tmp_path, registry=registry, resources=resources)
        agent = service.agent
        session = agent.create_session("park", "g1", "fixture")
        args = bind(agent, session, scene, contract)
        original = store.write_text
        failed_projections = []

        def fail_ledger_projection(path, content):
            if path.parent.name == "long" and "task_working_memory" in content:
                failed_projections.append(path)
                raise OSError("injected projection failure")
            original(path, content)

        with monkeypatch.context() as fault:
            fault.setattr(store, "write_text", fail_ledger_projection)
            receipt = await agent._dispatch(session, decision("nav", **args), 0, 5)
            async with asyncio.timeout(2):
                while not provider.calls:
                    await asyncio.sleep(0)
        call_id = receipt["call_id"]
        assert failed_projections and not failed_projections[-1].exists()
        durable = agent.memory.evidence(failed_projections[-1].stem)
        assert durable.payload["executions"][-1]["call_id"] == call_id
        new_registry, new_resources = ToolRegistry(), ResourceManager()
        new_resources.define_robot("g1", {"base"})
        recovered_provider = Provider()
        recovered_provider.stop_confirmed = True
        tool(new_registry, "nav", recovered_provider, mode="async", resources=("base",))
        reopened = build_task_service(None, tmp_path, registry=new_registry, resources=new_resources)
        try:
            loaded = reopened.agent.load_session(session.id)
            bind(reopened.agent, loaded, scene, contract)
            entry = reopened.agent.ledgers[loaded.id].view()["executions"][-1]
            assert loaded.status == "paused"
            assert (entry["call_id"], entry["status"]) == (call_id, "stop_unconfirmed")
            assert new_resources.occupied("g1") == {"base": call_id}
            duplicate = await reopened.agent._dispatch(loaded, decision("nav", **args), 0, 5)
            assert duplicate["call_id"] == call_id and recovered_provider.calls == []
            await reopened.agent.reconcile(loaded.id)
            assert recovered_provider.cancelled == [call_id]
            assert reopened.agent.ledgers[loaded.id].view()["executions"][-1]["status"] == "cancelled"
        finally:
            await reopened.close()
            # The old in-memory process is a fixture. Discard its suspended worker
            # without writing a second terminal receipt in the restarted journal.
            native = agent.router.calls[call_id]
            for task in (native.worker, native.supervisor):
                task.cancel()
            await asyncio.gather(native.worker, native.supervisor, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("original_terminal", [True, False])
def test_legacy_start_placeholder_requires_its_original_terminal_before_next_step(tmp_path, original_terminal):
    """Old ledgers stored a null start marker followed by the same native call."""
    async def run():
        scene = fixture_geometry()
        nav, place = Provider(), Provider()
        registry = ToolRegistry()
        tool(registry, "pick", nav)
        tool(registry, "place", place)
        contracts = (ExecutionContract("pick", "pick"), ExecutionContract("place", "place"))
        service = build_task_service(None, tmp_path, registry=registry)
        agent = service.agent
        session = agent.create_session("pick then place", "g1", "fixture")
        args = bind(agent, session, scene, *contracts)
        ledger = agent.ledgers[session.id]
        ledger.execution(args["item_id"], None, False, "pick")
        call_id = "original-pick"
        agent.memory.write(Record(session.id, session.task_id, "pick", Domain.EXECUTION,
                                  "tool_started", "running",
                                  {"arguments": args, "robot_id": "g1", "required_resources": []},
                                  call_id=call_id))
        if original_terminal:
            agent.memory.write(Record(session.id, session.task_id, "pick", Domain.EXECUTION,
                                     "tool_finished", "completed",
                                     {"call_id": call_id, "name": "pick", "status": "completed",
                                      "result": None, "error": None}, call_id=call_id))
        ledger.execution(args["item_id"], call_id, False, "pick",
                         status="completed" if original_terminal else "running")
        await service.close()

        reopened = build_task_service(None, tmp_path, registry=registry)
        try:
            loaded = reopened.agent.load_session(session.id)
            bind(reopened.agent, loaded, scene, *contracts)
            if original_terminal:
                receipt = await reopened.agent._dispatch(loaded, decision("place", **args), 0, 5)
                assert receipt["status"] == "completed" and place.calls == [receipt["call_id"]]
            else:
                assert reopened.agent.router.calls[call_id].status == "stop_unconfirmed"
                with pytest.raises(ToolError):
                    await reopened.agent._dispatch(loaded, decision("place", **args), 0, 5)
                assert not place.calls
        finally:
            nav.stop_confirmed = True
            await reopened.close()

    asyncio.run(run())
