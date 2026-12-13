"""Host-owned navigation handoff binding for one whole-body box execution contract."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from math import isfinite
from time import time
from uuid import uuid4

from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.tools.contracts import CallContext

from .brain_skills import REVIEW_HANDOFF_TOOL, ReviewHandoffTool, _is_valid_host_record
from .handoff_review import HandoffScope


async def _no_progress(*_):
    raise RuntimeError("handoff review must finish before box dispatch")


@dataclass(frozen=True)
class BoxHandoffGate:
    scope: HandoffScope
    checkpoint_id: str
    trained_end_effector: str
    configuration_ref: str
    attempt_config_record_id: str

    async def check(self, agent, session, arguments):
        """Re-read the active snapshot on the common host immediately before dispatch."""
        reviewer = agent.registry.get(REVIEW_HANDOFF_TOOL).provider
        if not isinstance(reviewer, ReviewHandoffTool) or reviewer.agent is not agent:
            raise ToolError(Failure.PRECONDITION, "box handoff requires the bound host reviewer")
        profile = reviewer.profiles.get(self.scope.profile_id)
        state = agent.ledgers[session.id].view()
        if (profile is None or profile.profile_id != self.scope.profile_id
                or session.task_id != self.scope.task_id
                or (state["base_map_version"] or state["scene_version"]) != profile.map_version
                or not all(isinstance(s, str) and s.strip() for s in (
                    self.checkpoint_id, self.trained_end_effector, self.configuration_ref, self.attempt_config_record_id))
                or arguments.get("configuration_ref") != self.configuration_ref):
            raise ToolError(Failure.PRECONDITION, "box configuration or handoff scope differs")
        if "floor_zone" in arguments and arguments["floor_zone"] != arguments.get("receptacle_id"):
            raise ToolError(Failure.PRECONDITION, "box floor zone differs from bound destination")
        spec = profile.adapter_spec
        if spec is None:
            if self.trained_end_effector != profile.end_effector:
                raise ToolError(Failure.PRECONDITION, "cross-hand box skill requires an adapter specification")
        elif (spec.configuration.checkpoint_id != self.checkpoint_id
              or spec.configuration.trained_end_effector != self.trained_end_effector
              or spec.configuration.deployed_end_effector != profile.end_effector):
            raise ToolError(Failure.PRECONDITION, "box checkpoint or end effector differs from adapter specification")

        scope = asdict(self.scope)
        context = CallContext(str(uuid4()), session.id, session.task_id, session.robot_id,
                              asyncio.Event(), _no_progress)
        try:
            config_record = agent.memory.evidence(self.attempt_config_record_id)
        except KeyError as exc:
            raise ToolError(Failure.PRECONDITION, "whole-box attempt configuration missing") from exc
        expected = dict(task_kind="box_to_floor", scene_version=state["scene_version"],
                        object_id=arguments["item_id"], receptacle_id=arguments["receptacle_id"],
                        floor_zone=arguments["receptacle_id"], configuration_ref=self.configuration_ref,
                        terminal_predicate="placed")
        cfg = config_record.payload.get("attempt_config")
        if (not _is_valid_host_record(agent.memory, config_record, context, allowed_domains=(Domain.STATE,),
                                      allowed_event_types=("attempt_config",))
                or type(config_record.timestamp) not in (float, int) or not isfinite(config_record.timestamp)
                or config_record.timestamp > time()
                or config_record.status != "recorded" or not isinstance(cfg, dict)
                or cfg.get("execution_call_id") is not None
                or not isinstance(cfg.get("rule_ref"), str) or not cfg["rule_ref"].strip()
                or any(cfg.get(key) != value for key, value in expected.items())):
            raise ToolError(Failure.PRECONDITION, "whole-box attempt configuration differs from bound task")
        result = await reviewer.execute(
            {k: v for k, v in scope.items() if k != "task_id"} | {"mode": "navigation_handoff"},
            context,
        )
        report = result.payload
        agent.memory.write(Record(
            session.id, session.task_id, "host.box_handoff", Domain.STATE, "box_handoff_review",
            "recorded", {"scope": scope, "configuration_ref": self.configuration_ref,
                         "attempt_config_record_id": self.attempt_config_record_id, **report},
        ))
        if report["current_release_eligible"] is not True:
            raise ToolError(Failure.PRECONDITION, report["reason"])
