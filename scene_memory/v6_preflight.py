"""Read-only checks for an offline 619 exchange. No callback is invoked."""
import json

from sgtp.v6.long_task.contracts import OPS, PRECEDENCE, from_instruction

from .v6_exchange import V6Exchange
from .v6_log import GOALS, digest
from .v6_observation import observation_needs, source_groups


def check_plan(task, instruction, plan):
    """Match the original utterance, local guards and host skill vocabulary."""
    contract = from_instruction(instruction)
    goals = GOALS[task]
    expected = {k: v for k, v in vars(contract).items() if k != "goals" and v}
    if (contract.goals != tuple(goals) or plan.get("execution_authorized") is not False
            or digest(plan.get("contract")) != digest(expected)):
        raise ValueError("instruction or protected constraints differ from the plan")
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(goals):
        raise ValueError("incomplete plan")
    prior = set()
    for node, (goal, skills) in zip(nodes, goals.items()):
        if (not isinstance(node, dict) or node.get("key") != goal or node.get("skills") != list(skills)
                or OPS[goal].skills != skills):
            raise ValueError("unexpected skill or goal")
        parents = node.get("depends_on")
        parents = [] if parents is None else parents
        required = {a for a, b, *_ in PRECEDENCE if b == goal and a in goals}
        if (not isinstance(parents, list) or not all(isinstance(p, str) for p in parents)
                or len(set(parents)) != len(parents) or not required <= set(parents) <= prior):
            raise ValueError("invalid or missing dependency")
        prior.add(goal)


# Inventory by consumer. A registered handler is not a measurement, a
# successful health probe, or permission to send the associated command.
_MEMORY = {"memory.save", "memory.load"}
_EXTRA = {
    ("01", "seats"): {"identity", "history"},
    ("01", "water"): {"identity", "history"},
    ("02", "layout"): {"history", "identity"},
    ("02", "clear"): {"history", "identity"},
    ("03", "discard"): {"execution", "identity", "navigation", "history"},
    ("03", "box"): {"execution", "navigation", "identity", "history"},
    ("04", "retrieve"): {"permission", "navigation", "identity", "history"},
    ("04", "demo"): {"identity", "history"},
    ("05", "shelf"): {"geometry", "identity"},
    ("05", "box"): {"execution", "navigation"},
    ("05", "stage"): {"geometry", "identity", "execution", "navigation", "history"},
}


def preflight(port, instruction, *, services=None):
    """Probe a serialized clone. Return the actual next decision and unmet inputs.

    services maps names to local callables, scoped to this run. A pending
    call can only be queried, including after recovery. No retries here.
    """
    services = {} if services is None else services
    task, plan = port.run.task, port.run.plan
    check_plan(task, instruction, plan)
    saved = port.checkpoint()
    copy = V6Exchange.resume(plan, json.loads(json.dumps(saved, allow_nan=False)),
                             run_id=port.run_id, latest_sha256=saved["sha256"])
    if copy.checkpoint() != saved:
        raise ValueError("inconsistent memory round trip")
    packet = copy.next()
    req = packet["request"]
    kind = req["kind"]
    needs = observation_needs(copy)
    current = set()
    if kind == "query_call":
        current.add("query_call")
    elif kind in ("observe", "verify_effect"):
        current.update(needs["sources"].keys() - {"host"})
        if task == "01":
            current.add("identity")
            if kind == "verify_effect":
                current.add("history")
        if needs["prerequisites"]:
            current.add("geometry")
    elif kind == "skill_preview":
        current.add("control." + req["skill"])
    elif kind == "paused" and packet["reply_schema"]:
        current.add(packet["reply_schema"]["properties"]["reply"]["properties"]["kind"]["const"])
    if current:
        current.update(_MEMORY)
    prerequisites = list(needs["prerequisites"]) if needs else []
    if (task == "05" and kind == "skill_preview"
            and not copy.run.state["guard_config"]["placement_policy"]):
        prerequisites.append("recover_pre_action_reference")

    def inventory(names):
        return dict(required=sorted(names), missing=sorted(k for k in names if not callable(services.get(k))))

    actions = []
    for goal, skills in GOALS[task].items():
        op = OPS[goal]
        sources = source_groups((*op.requires, *op.checks)).keys() - {"host"}
        for skill in skills:
            required = _MEMORY | {"observation", "control." + skill} | sources | _EXTRA.get((task, goal), set())
            actions.append(dict(goal=goal, skill=skill, **inventory(required)))
    active = inventory(current)
    if kind in ("paused", "query_call", "simulation_complete"):
        decision = kind
    elif prerequisites:
        decision = "need_reference"
    elif active["missing"]:
        decision = "unregistered_inputs"
    elif kind == "skill_preview":
        decision = "preview_only"
    else:
        decision = "await_observation"
    return dict(task=task, memory_roundtrip=True, request=req, observation=needs, current=active,
                decision=decision, prerequisites=prerequisites,
                actions=actions, scope="offline_interface_inventory", execution_authorized=False,
                physical_result_verified=False)
