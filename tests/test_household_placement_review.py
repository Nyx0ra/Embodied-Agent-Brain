"""Verify household effects with a native router and synthetic execution journal."""
import asyncio

import pytest
from primitive_vla.contracts import Domain, Record
from primitive_vla.events import EventBus
from primitive_vla.memory import Memory
from primitive_vla.tools.contracts import ToolResult
from primitive_vla.tools.execution import ResourceManager
from primitive_vla.tools.hooks import Hooks
from primitive_vla.tools.registry import ToolRegistry
from primitive_vla.tools.router import ToolRouter

from scene_memory.household_first_chain import HouseholdChain


CHAIN = HouseholdChain("table", "box", "zone", "v1", "map", (1, 2, 0), 0.05, 0.1,
                       (0.5, 0.7), "fixture", "1" * 64, 1)


def placement(memory, session="s", call="op", **control):
    memory.write(Record(session, "task", CHAIN.operation_tool, Domain.EXECUTION,
                        "tool_started", "running", {"robot_id": "g1",
                        "task_execution": {"household": CHAIN.configuration_id}}, call_id=call))
    payload = {"control_ended": True, "stop_confirmed": True, **control}
    memory.write(Record(session, "task", CHAIN.operation_tool, Domain.EXECUTION,
                        "tool_finished", "completed", {"name": CHAIN.operation_tool, "call_id": call,
                        "result": {"payload": payload}}, call_id=call))


def motion(memory, robot_id="g1"):
    memory.write(Record("another-session", "other-task", "move", Domain.EXECUTION,
                        "tool_started", "running", {"robot_id": robot_id}, call_id="move"))


async def review(memory, *, session="s", call="op", during=None):
    class Effect:
        async def execute(self, identity, context):
            await asyncio.sleep(0)
            if during:
                during(identity)
            ref = memory.put_resource(b"same raw outcome with a new resource ID", "application/json")
            return ToolResult({**identity, "post_execution_verified": True,
                               "released": True, "stable": True, "in_goal_zone": True}, (ref,))

    registry = ToolRegistry()
    CHAIN.register(registry, memory, navigation=object(), standstill=object(),
                   camera=object(), whole_body=object(), effect=Effect())
    router = ToolRouter(registry, ResourceManager(), Hooks(memory, EventBus()))
    invocation = await router.invoke(CHAIN.verifier_tool, {"execution_call_id": call},
                                     session_id=session, task_id="task", robot_id="g1", robot_type="fixture")
    await router.close()
    assert invocation.status == "completed"
    return invocation.result


@pytest.mark.parametrize("during", [False, True])
def test_later_motion_can_never_verify_earlier_placement(tmp_path, during):
    memory = Memory(tmp_path)
    placement(memory)
    if not during:
        motion(memory)
    result = asyncio.run(review(memory, during=(lambda _: motion(memory)) if during else None))
    assert result.verification.conclusion == "uncertain"
    assert "effect" not in result.payload
    assert not any(row.event_type == "observation" for row in memory.history("s"))


@pytest.mark.parametrize("session", ["s", "other-session"])
def test_identical_bytes_can_be_rechecked_only_for_same_execution(tmp_path, session):
    memory = Memory(tmp_path)
    placement(memory)
    motion(memory, "g2")
    assert asyncio.run(review(memory)).verification.conclusion == "success"
    assert asyncio.run(review(Memory(tmp_path))).verification.conclusion == "success"
    placement(memory, session=session, call="second")
    result = asyncio.run(review(memory, session=session, call="second"))
    assert result.verification.conclusion == "uncertain"
    assert "effect" not in result.payload


@pytest.mark.parametrize("control", [
    {"provider_dispatched": False}, {"status": "failed"}, {"status": "cancelled"},
    {"status": "timeout"}, {"control_released": False},
])
def test_router_completion_cannot_override_negative_controller_receipt(tmp_path, control):
    memory = Memory(tmp_path)
    placement(memory, **control)
    result = asyncio.run(review(memory))
    assert result.verification.conclusion == "uncertain"
    assert "effect" not in result.payload


def test_observer_cannot_mutate_expected_identity(tmp_path):
    memory = Memory(tmp_path)
    placement(memory)
    result = asyncio.run(review(memory, during=lambda request: request.update(item_id="other")))
    assert result.verification.conclusion == "uncertain"
    assert "effect" not in result.payload
