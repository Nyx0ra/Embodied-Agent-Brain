"""Fixed-site parking and whole-body placement for the first household chain."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import pi
import time

from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.tools.contracts import ToolResult, ToolSpec, Verification

from .brain_skills import ReviewHouseholdStationTool, _task_journal
from .nav_handoff_adapter import _number, check_station_image, review_household_station, verified_blob
from .search_handoff import check_continuation, link_pin
from .station_frame import normalize_coral_frame

SOURCE = "host.household_first_chain"


def _text(value):
    return type(value) is str and bool(value.strip())


def _payload(record):
    return (record.payload.get("result") or {}).get("payload", {})


def _require(valid, reason, failure=Failure.PRECONDITION):
    if not valid:
        raise ToolError(failure, reason)


@dataclass(frozen=True)
class HouseholdChain:
    """One table, one object, one zone and one fixed-version whole-body skill."""

    table_id: str
    item_id: str
    zone_id: str
    scene_version: str
    coordinate_frame: str
    parking_pose: tuple[float, float, float]
    position_tolerance_m: float
    yaw_tolerance_rad: float
    stand_off_range_m: tuple[float, float]
    skill_version: str
    v4_scene_sha256: str
    v4_target_id: int
    navigate_tool: str = "household.park"
    operation_tool: str = "household.whole_body_place"
    standstill_tool: str = "household.standstill"
    camera_tool: str = "household.station_frame"
    review_tool: str = "household.review_station"
    verifier_tool: str = "household.verify_placement"
    item_argument: str = "item_id"
    zone_argument: str = "receptacle_id"
    takeover_tool: str = "household.confirm_takeover"

    def __post_init__(self):
        names = (self.navigate_tool, self.operation_tool, self.standstill_tool,
                 self.camera_tool, self.review_tool, self.verifier_tool, self.takeover_tool)
        roles = (self.item_argument, self.zone_argument)
        if (not all(_text(value) for value in (*names, *roles, self.table_id, self.item_id, self.zone_id,
                 self.scene_version, self.coordinate_frame, self.skill_version))
                or self.item_id in (self.table_id, self.zone_id) or len(set(names)) != len(names)
                or self.item_argument == self.zone_argument
                or {"command_id", "attempt", "proposal_record_id", "handoff_record_id", "scene_version",
                    "nav_request_id", "table_id", "map_version", "coordinate_frame", "parking_goal",
                    "skill_version", "station", "protected_object_ids"}.intersection(roles)
                or type(self.v4_target_id) is not int or self.v4_target_id < 0
                or type(self.v4_scene_sha256) is not str or len(self.v4_scene_sha256) != 64
                or set(self.v4_scene_sha256) - set("0123456789abcdef")
                or len(self.parking_pose) != 3 or not all(_number(v) for v in self.parking_pose)
                or abs(self.parking_pose[2]) > pi or not _number(self.position_tolerance_m)
                or not _number(self.yaw_tolerance_rad) or self.position_tolerance_m <= 0
                or not 0 < self.yaw_tolerance_rad <= pi
                or len(self.stand_off_range_m) != 2 or not all(_number(v) for v in self.stand_off_range_m)
                or not 0 < self.stand_off_range_m[0] < self.stand_off_range_m[1]):
            raise ValueError("invalid fixed household station, bindings or explicit parking tolerances")

    @property
    def parking_goal(self):
        return dict(zip(("x", "y", "yaw"), self.parking_pose, strict=True))

    @property
    def configuration_id(self):
        config = asdict(self)
        config.pop("takeover_tool")  # Existing proposal identity describes the physical station and skill.
        return sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def activate(self, agent):
        runtime = agent.registry.get(self.operation_tool).provider.runtime
        runtime.host_epoch = agent.household_epoch

    def bind(self, agent, session, scene, *, protected_object_ids=(), constraints=()):
        from .working_memory import ExecutionContract

        agent.bind_task(session.id, scene, item_ids=(self.item_id,), receptacle_id=self.zone_id,
                        protected_object_ids=protected_object_ids, constraints=constraints,
                        execution_contracts=(ExecutionContract(self.navigate_tool, "navigate", household=self),
                                             ExecutionContract(self.operation_tool, "place", household=self)),
                        verification_tools=(self.verifier_tool,))

    def check_task_binding(self, scene, item_ids, zone_id, protected, verifier_tools, contracts,
                           required_action, predicate):
        if (scene.snapshot.map_version != self.scene_version
                or scene.snapshot.coordinate_frame != self.coordinate_frame or self.table_id not in scene.objects
                or item_ids != (self.item_id,) or zone_id != self.zone_id or self.table_id in protected
                or set(verifier_tools) != {self.verifier_tool} or required_action != "place" or predicate != "placed"
                or {name: c.action for name, c in contracts.items()}
                   != {self.navigate_tool: "navigate", self.operation_tool: "place"}
                or any(c.household != self or c.prerequisite_only or c.box_handoff_gate is not None
                       for c in contracts.values())):
            raise ValueError("household contracts must bind one fixed station, both motion tools and independent verifier")

    def record_proposal(self, agent, session, proposal):
        """Record the V4 original and the host's bounded admission decision."""
        contracts = agent.execution_contracts.get(session.id, {})
        contract = contracts.get(self.navigate_tool)
        _require(contract is not None and contract.household == self, "host must bind the household chain first")
        command = proposal.get("command", {})
        task_id, command_id, attempt = (command.get(k) for k in ("task_id", "command_id", "attempt"))
        _require(_text(task_id) and _text(command_id) and type(attempt) is int and attempt >= 1,
                 "V4 proposal requires task, command and positive attempt identity")
        prior = _v4_proposals(agent.memory, task_id)
        owner = _v4_owner(prior)
        existing = next((r for r in prior if _proposal_key(r) == (command_id, attempt)), None)
        if existing:
            _require(existing.payload["proposal"] == proposal
                     and existing.payload["configuration_id"] == self.configuration_id
                     and existing.payload["robot_id"] == session.robot_id,
                     "V4 attempt identity already pinned to another proposal")
            return existing
        approved = False
        try:
            step, = command["steps"]
            target = step["arguments"]["target"]
            approved = (proposal["version"] == "room_recursive_node_loop_v4"
                        and proposal["artifact_completeness"] == "complete"
                        and command["real_dispatch_authorized"] is True
                        and command["scene_sha256"] == self.v4_scene_sha256
                        and _text(command["task_id"]) and _text(command["node_id"])
                        and _text(command["visit_event_id"])
                        and proposal["plan"]["ordered_steps"] == command["steps"]
                        and step["skill_id"] == "navigate_to_object" and target["kind"] == "scene_object"
                        and target["basis"] == "locked_global_binding" and target["role_kind"] == "visit_target"
                        and type(target["object_id"]) is int and target["object_id"] == self.v4_target_id)
        except (KeyError, TypeError, ValueError):
            pass
        if approved:
            _require(owner in (None, (session.id, session.task_id)), "V4 task already owned by another host task",
                     Failure.PERMISSION)
            owned = _task_journal(agent.memory, session.id, session.task_id)
            _require(all(r.payload["proposal"]["command"]["task_id"] == task_id for r in owned
                         if r.source == SOURCE and r.event_type == "proposal_accepted"),
                     "host task already bound to a different V4 task", Failure.PERMISSION)
        if approved and attempt > 1:
            from .working_memory import SOURCE as LEDGER_SOURCE

            rows = _task_journal(agent.memory, session.id, session.task_id)
            _require(any(r.event_type == "proposal_accepted" and _proposal_key(r) == (command_id, 1) for r in prior)
                     and any(r.source == LEDGER_SOURCE and r.event_type == "retry_authorized"
                             and r.payload.get("command_id") == command_id and r.payload.get("attempt") == attempt
                             and r.payload.get("scene_version") == self.scene_version for r in rows),
                     "new V4 attempt requires explicit host retry authorization", Failure.PERMISSION)
        payload = {"proposal": proposal, "external_task_id": task_id, "command_id": command_id, "attempt": attempt,
                   "navigation_command_id": command_id, "operation_command_id": command_id + ":operation",
                   "table_id": self.table_id,
                   "scene_version": self.scene_version, "robot_id": session.robot_id,
                   "configuration_id": self.configuration_id}
        if approved and (pin := link_pin(owned, self)):
            payload["sighting"] = pin
        return agent.memory.write(Record(session.id, session.task_id, SOURCE, Domain.PLANNING,
                                         "proposal_accepted" if approved else "proposal_rejected",
                                         "recorded", payload, lifetime="long"))

    def check_proposal(self, memory, session, name, arguments, command_id):
        accepted = memory.evidence(arguments["proposal_record_id"])
        expected = (session.id, session.task_id, SOURCE, Domain.PLANNING, "proposal_accepted", "recorded",
                    self.table_id, self.scene_version, session.robot_id, self.configuration_id)
        actual = (accepted.session_id, accepted.task_id, accepted.source, accepted.domain,
                  accepted.event_type, accepted.status,
                  accepted.payload.get("table_id"), accepted.payload.get("scene_version"),
                  accepted.payload.get("robot_id"), accepted.payload.get("configuration_id"))
        _require(actual == expected, "no matching authorized V4 household proposal", Failure.PERMISSION)
        command = accepted.payload["proposal"]["command"]
        suffix = "" if name == self.navigate_tool else ":operation"
        _require(command["real_dispatch_authorized"] is True
                 and command_id == command["command_id"] + suffix
                 and _v4_owner(_v4_proposals(memory, command["task_id"])) == (session.id, session.task_id),
                 "no matching authorized V4 household proposal", Failure.PERMISSION)
        return accepted

    def check_dispatch(self, agent, session, name, arguments, binding, accepted):
        memory = agent.memory
        command = accepted.payload["proposal"]["command"]
        runtime = agent.registry.get(name).provider.runtime
        generation = runtime.current(session.robot_id)
        _require(generation["host_epoch"] == agent.household_epoch, "household registry belongs to another host")
        binding["household_generation"] = generation
        binding["v4"] = {"task_id": command["task_id"], "command_id": command["command_id"],
                         "attempt": command["attempt"], "proposal_record_id": accepted.id}
        if name == self.navigate_tool:
            _require(command["attempt"] in (1, binding["attempt"]), "V4 and native navigation attempts differ")
            binding["v4"]["attempt"] = binding["attempt"]
        handoff = None if name == self.navigate_tool else memory.evidence(arguments["handoff_record_id"])
        fresh = self.current_handoff(memory, session, handoff, accepted, runtime) if handoff else None
        try:
            check_continuation(memory, session, self, accepted, binding, handoff)
        except (KeyError, ValueError, OSError, TypeError) as error:
            raise ToolError(Failure.PRECONDITION, f"search handoff: {error}") from error
        return fresh

    def current_handoff(self, memory, session, handoff, accepted, runtime):
        _require((handoff.session_id, handoff.task_id, handoff.source, handoff.event_type, handoff.status)
                 == (session.id, session.task_id, self.review_tool, "station_review", "recorded")
                 and handoff.payload["status"] == "ready"
                 and handoff.payload["proposal_record_id"] == accepted.id,
                 "operation requires a ready same-proposal station review")
        fresh, _ = self.station_review(memory, session.id, session.task_id, session.robot_id,
                                       handoff.payload["navigation_call_id"], runtime)
        pinned = {k: v for k, v in handoff.payload.items() if k != "handoff_record_id"}
        _require(fresh == pinned and fresh["status"] == "ready", "station evidence changed or has been superseded")
        return fresh

    def navigation(self, memory, session_id, task_id, robot_id, call_id):
        records = _task_journal(memory, session_id, task_id)
        start, end = _lifecycle(records, Domain.EXECUTION, self.navigate_tool, call_id)
        _require(start.payload["robot_id"] == robot_id
                 and start.payload["task_execution"]["household"] == self.configuration_id,
                 "same-robot managed navigation required")
        request = _request_id(start.payload["task_execution"], start.call_id)
        scope = {"robot_id": robot_id, "nav_request_id": request, "map_version": self.scene_version,
                 "coordinate_frame": self.coordinate_frame}
        return records, start, end, scope

    def station_review(self, memory, session_id, task_id, robot_id, navigation_call_id, runtime, *, receiver_required=True):
        report = {"status": "uncertain", "candidate_retained": True, "table_id": self.table_id,
                  "item_id": self.item_id, "navigation_call_id": navigation_call_id}
        refs = ()
        try:
            rows, start, end, scope = self.navigation(memory, session_id, task_id, robot_id, navigation_call_id)
            if sighting := start.payload["task_execution"].get("sighting_record_id"):
                report.update(sighting_record_id=sighting, independent_identity_review_required=True)
            report.update(navigation_record_id=end.id, nav_request_id=scope["nav_request_id"],
                          proposal_record_id=start.payload["arguments"]["proposal_record_id"])
            stop = _latest_state(rows, self.standstill_tool, navigation_call_id)
            frame = _latest_state(rows, self.camera_tool, navigation_call_id)
            report.update(stop_record_id=stop.id, frame_record_id=frame.id,
                          freshness_evidence_level=_payload(frame).get("freshness_evidence_level"))
            generation = runtime.current(robot_id)
            _require(all(_payload(row).get("generation") == generation for row in (stop, frame)),
                     "station evidence belongs to an earlier host or control session")
            report["generation"] = generation
            refs = tuple(r for r in frame.resource_refs if verified_blob(memory, r))
            report.update(review_household_station(memory, self, rows, end, stop, frame, scope))
            if receiver_required:
                ack = _latest_state(rows, self.takeover_tool, navigation_call_id)
                report["takeover_record_id"] = ack.id
                reply = _payload(ack)
                receipt = _takeover_scope(report, robot_id)
                _require(reply.get("status") == "accepted" and reply.get("scope") == receipt
                         and ack.resource_refs and all(verified_blob(memory, ref) for ref in ack.resource_refs),
                         "receiving controller acceptance missing, declined or out of scope")
        except (KeyError, ValueError, OSError, OverflowError, TypeError, ToolError) as error:
            return {**report, "reason": str(error)}, ()
        return {**report, "status": "ready", "reason": "current station and control handoff confirmed"}, refs

    def register(self, registry, memory, *, navigation, standstill, camera, whole_body, effect,
                 takeover=None, control_session=None):
        """Assemble native specs before restore using the same local journal.

        control_session returns a non-secret, non-reused device generation ID.
        takeover is the receiving controller's read-only acknowledgement port.
        """
        if (navigation is whole_body or standstill is navigation or effect is whole_body or effect is navigation):
            raise ValueError("household control and independent evidence providers must be separately owned")
        if takeover is not None and any(takeover is p for p in (navigation, standstill, camera)):
            raise ValueError("takeover must come from the receiving controller")
        runtime = _StationGeneration(control_session)
        roles = (self.item_argument, self.zone_argument, "proposal_record_id", "command_id", "attempt")
        tools = (
            (self.navigate_tool, Domain.EXECUTION, roles, ("base",),
             _Control(self, memory, navigation, self.navigate_tool, runtime), "Park using an admitted V4 proposal"),
            (self.operation_tool, Domain.EXECUTION, (*roles, "handoff_record_id"), ("base", "arm"),
             _Control(self, memory, whole_body, self.operation_tool, runtime), "Place using a current accepted handoff"),
            (self.standstill_tool, Domain.STATE, ("navigation_call_id",), (),
             _StationEvidence(self, memory, standstill, runtime, camera=False), "Independent same-call standstill"),
            (self.camera_tool, Domain.STATE, ("navigation_call_id",), (),
             _StationEvidence(self, memory, camera, runtime, camera=True), "Collect same-call station frame"),
            (self.takeover_tool, Domain.STATE, ("navigation_call_id",), (),
             _Takeover(self, memory, takeover, runtime), "Read the receiving controller's same-station acceptance"),
            (self.review_tool, Domain.STATE, ("navigation_call_id",), (),
             ReviewHouseholdStationTool(self, memory, runtime), "Review station and retain uncertain candidates"),
            (self.verifier_tool, Domain.VERIFICATION, ("execution_call_id",), (),
             _VerifyPlacement(self, memory, effect), "Verify the independent same-call placement effect"),
        )
        for name, domain, fields, resources, provider, description in tools:
            motion_fields = {self.item_argument: {"const": self.item_id}, self.zone_argument: {"const": self.zone_id},
                             "command_id": {"type": "string", "minLength": 1,
                                            "description": "Use the admitted proposal's navigation_command_id or operation_command_id."},
                             "attempt": {"type": "integer", "minimum": 1,
                                         "description": "Start at 1. Further attempts require explicit host authorization."},
                             "proposal_record_id": {"type": "string", "minLength": 1,
                                                    "description": "Journal ID of the host-admitted V4 proposal."},
                             "handoff_record_id": {"type": "string", "minLength": 1,
                                                   "description": "Current ready station review's handoff_record_id."}}
            if domain != Domain.EXECUTION:
                motion_fields = {}
            schema = {"type": "object", "properties": {k: motion_fields.get(k, {"type": "string", "minLength": 1})
                                                      for k in fields},
                      "required": list(fields), "additionalProperties": False}
            registry.register(ToolSpec(name, domain, description, schema, {"type": "object"},
                                       SOURCE, required_resources=resources), provider)


def _v4_proposals(memory, task_id):
    rows = (memory.evidence(path.stem) for path in memory.journal.glob("*.json"))
    return [r for r in rows if r.source == SOURCE and r.domain == Domain.PLANNING
            and r.event_type in ("proposal_accepted", "proposal_rejected")
            and r.payload["proposal"]["command"].get("task_id") == task_id]


def _proposal_key(record):
    command = record.payload["proposal"]["command"]
    return command["command_id"], command["attempt"]


def _v4_owner(proposals):
    owners = {(r.session_id, r.task_id) for r in proposals if r.event_type == "proposal_accepted"}
    _require(len(owners) <= 1, "V4 task has multiple journal owners", Failure.PERMISSION)
    return next(iter(owners), None)


def v4_call_receipts(memory, external_task_id, command_id, attempt):
    """Read canonical native receipts for one external attempt, including after restart."""
    proposals = _v4_proposals(memory, external_task_id)
    owner = _v4_owner(proposals)
    if owner is None:
        return ()
    session_id, task_id = owner
    rows = _task_journal(memory, session_id, task_id)
    accepted = {r.id: r for r in proposals if r.event_type == "proposal_accepted"}
    receipts = []
    for start in rows:
        binding = start.payload.get("task_execution", {})
        external = binding.get("v4")
        if external is None:
            proposal = accepted.get(start.payload.get("arguments", {}).get("proposal_record_id"))
            if proposal is None or not binding.get("household"):
                continue
            original_id, original_attempt = _proposal_key(proposal)
            external = {"task_id": external_task_id, "command_id": original_id,
                        "attempt": binding["attempt"] if binding["action"] == "navigate" else original_attempt}
        if (start.event_type != "tool_started" or start.domain != Domain.EXECUTION
                or (external.get("task_id"), external.get("command_id"), external.get("attempt"))
                   != (external_task_id, command_id, attempt)):
            continue
        latest = next((r for r in reversed(rows) if r.call_id == start.call_id
                       and r.event_type in ("tool_finished", "stop_unconfirmed")), start)
        result = latest.payload.get("result")
        dispatched = (result or {}).get("payload", {}).get("provider_dispatched")
        status = "uncertain" if latest is start or dispatched is False else latest.status
        receipts.append({"session_id": session_id, "task_id": task_id, "call_id": start.call_id, "tool": start.source,
                         "host_attempt": binding["attempt"], "status": status, "record_id": latest.id,
                         "native_status": latest.status, "result": result})
    return tuple(receipts)


class _StationGeneration:
    def __init__(self, control_session):
        self.host_epoch = None
        self.control_session = control_session

    def current(self, robot_id):
        token = self.control_session(robot_id) if self.control_session is not None else None
        _require(_text(self.host_epoch) and _text(token), "current host and device control session required")
        return {"host_epoch": self.host_epoch, "control_session": token}


def _takeover_scope(report, robot_id):
    return {"robot_id": robot_id, "navigation_call_id": report["navigation_call_id"],
            "nav_request_id": report["nav_request_id"], "stop_record_id": report["stop_record_id"],
            "frame_record_id": report["frame_record_id"], "table_id": report["table_id"], **report["generation"]}


def _request_id(binding, call_id):
    return f"{binding['command_id']}#{binding['attempt']}@{call_id}"


def _lifecycle(rows, domain, tool, call_id):
    start, = [r for r in rows if r.source == tool and r.domain == domain
              and r.call_id == call_id and r.event_type == "tool_started"]
    end, = [r for r in rows if r.source == tool and r.domain == domain
            and r.call_id == call_id and r.event_type == "tool_finished"]
    _require(start.timestamp <= end.timestamp and bool(call_id), "ordered same-call native lifecycle required")
    return start, end


def _latest_state(rows, tool, navigation_call_id):
    latest = next((r for r in reversed(rows) if r.source == tool and r.domain == Domain.STATE
                   and r.event_type == "tool_started"
                   and r.payload["arguments"].get("navigation_call_id") == navigation_call_id), None)
    _require(latest is not None, "station evidence lifecycle missing")
    _, end = _lifecycle(rows, Domain.STATE, tool, latest.call_id)
    _require(end.status == "completed", "latest station evidence tool did not complete")
    return end


class _Control:
    def __init__(self, chain, memory, provider, name, runtime):
        self.chain, self.memory, self.provider, self.name = chain, memory, provider, name
        self.runtime = runtime

    async def execute(self, arguments, context):
        rows = _task_journal(self.memory, context.session_id, context.task_id)
        start, = [r for r in rows if r.call_id == context.call_id and r.source == self.name
                  and r.event_type == "tool_started" and r.domain == Domain.EXECUTION]
        binding = start.payload["task_execution"]
        config = self.chain
        _require(binding.get("household") == config.configuration_id, "fixed household contract is missing")
        try:
            _require(binding["household_generation"] == self.runtime.current(context.robot_id),
                     "control session changed before provider dispatch")
        except ToolError as error:
            # No underlying operation was started. Preserve the distinction in the receipt.
            return ToolResult({"status": "uncertain", "provider_dispatched": False, "reason": str(error)})
        args = {**arguments, "table_id": config.table_id, "map_version": config.scene_version,
                "coordinate_frame": config.coordinate_frame}
        parking = self.name == config.navigate_tool
        if parking:
            args.update(parking_goal=config.parking_goal, nav_request_id=_request_id(binding, context.call_id))
        else:
            args["skill_version"] = config.skill_version
            args["station"] = self.memory.evidence(arguments["handoff_record_id"]).payload
            args["protected_object_ids"] = binding["protected_object_ids"]
        result = await self.provider.execute(args, context)
        # The native Router treats a returned Provider result as stopped. Preserve
        # stop uncertainty until its explicit cancel/stop path obtains confirmation.
        _require(result.payload.get("stop_confirmed") is True
                 and (parking or result.payload.get("control_ended") is True),
                 "controller end/stop unconfirmed", Failure.EXECUTION)
        return result

    async def cancel(self, context):
        return (await self.provider.cancel(context)) is True


def coral_station_result(memory, request, *, rgb, meta, expected_session, alignment,
                         exposure=None, previous_frame_id=None):
    """Adapt one existing get_frame_meta reply in the trusted camera Provider.

    The camera owner supplies the pinned session. The station reviewer must
    identify the same request and JPEG independently of the planner.
    """
    evidence = normalize_coral_frame(
        rgb, meta, stop_record_id=request["stop_record_id"], expected_session=expected_session,
        previous_frame_id=previous_frame_id, exposure=exposure)
    scope = {key: request[key] for key in ("robot_id", "navigation_call_id", "nav_request_id",
             "map_version", "coordinate_frame", "control_session", "host_epoch", "stop_record_id")}
    matched = (isinstance(alignment, dict) and _text(alignment.get("source_ref"))
               and all(alignment.get(key) == value for key, value in scope.items())
               and alignment.get("image_sha256") == evidence["image_sha256"])
    identity = {k: alignment.get(k) for k in ("table_id", "item_id", "table_correspondence_verified",
                                             "target_centered", "source_ref")} if matched else {}
    image = memory.put_resource(rgb, "image/jpeg", "CORAL station RGB")
    return ToolResult({**scope, **evidence, **identity}, resource_refs=(image,))


class _StationEvidence:
    def __init__(self, chain, memory, provider, runtime, *, camera):
        self.chain, self.memory, self.provider, self.runtime = chain, memory, provider, runtime
        self.camera = camera

    async def execute(self, arguments, context):
        nav_id = arguments["navigation_call_id"]
        rows, _, _, scope = self.chain.navigation(self.memory, context.session_id, context.task_id,
                                                  context.robot_id, nav_id)
        generation = self.runtime.current(context.robot_id)
        driver_args = {**arguments, **scope, **generation}
        if self.camera:
            stop = _latest_state(rows, self.chain.standstill_tool, nav_id)
            _require(_payload(stop).get("generation") == generation, "current-generation standstill required")
            driver_args["stop_record_id"] = stop.id
        requested = time.monotonic_ns()
        result = await self.provider.execute(driver_args, context)
        timing = {"host_requested_ns": requested} if self.camera else {"host_received_ns": time.monotonic_ns()}
        if self.camera:
            timing["host_stop_record_id"] = stop.id
        _require(generation == self.runtime.current(context.robot_id)
                 and all(result.payload.get(k) == v for k, v in generation.items()),
                 "observation was not confirmed by the current controller session")
        if self.camera:
            # A malformed image cannot be sent to a multimodal planner, even
            # transiently before the review tool is called. Keep its raw bytes.
            try:
                check_station_image(self.memory, result.resource_refs, result.payload)
            except (ValueError, OSError, KeyError) as error:
                return ToolResult({**timing, "generation": generation, "status": "uncertain",
                                   "reason": str(error), "rejected_resources": [r.id for r in result.resource_refs]})
        return replace(result, payload={**result.payload, **timing, "generation": generation})

    async def cancel(self, context):
        return await self.provider.cancel(context)


class _Takeover:
    """The planner can request a receipt, but only the configured receiver can accept."""

    def __init__(self, chain, memory, provider, runtime):
        self.chain, self.memory, self.provider, self.runtime = chain, memory, provider, runtime

    async def execute(self, arguments, context):
        status, reason = "uncertain", "receiving controller unavailable"
        refs, result = (), None
        report, _ = self.chain.station_review(self.memory, context.session_id, context.task_id,
                                               context.robot_id, arguments["navigation_call_id"],
                                               self.runtime, receiver_required=False)
        scope = {}
        if report["status"] != "ready":
            reason = report["reason"]
        elif self.provider is not None:
            scope = _takeover_scope(report, context.robot_id)
            try:
                raw = await self.provider.execute(dict(scope), context)
                result = raw.payload
                refs = tuple(ref for ref in raw.resource_refs if verified_blob(self.memory, ref))
                if (all(result.get(k) == v for k, v in scope.items()) and refs
                        and len(refs) == len(raw.resource_refs)
                        and report["generation"] == self.runtime.current(context.robot_id)):
                    status = {True: "accepted", False: "declined"}.get(
                        result["accepted"]) if type(result.get("accepted")) is bool else "uncertain"
                reason = "receiver reported its decision" if status != "uncertain" else "receiver receipt out of scope"
            except (ToolError, OSError, ValueError, TypeError) as error:
                reason = str(error)
        return ToolResult({"status": status, "reason": reason, "scope": scope, "receiver_receipt": result},
                          resource_refs=refs)

    async def cancel(self, context):
        return True if self.provider is None else await self.provider.cancel(context)


class _VerifyPlacement:
    def __init__(self, chain, memory, provider):
        self.chain, self.memory, self.provider = chain, memory, provider

    def _check_observation(self, start, end, refs):
        """After the provider yields, check all sessions before publishing the observation."""
        blobs = {ref.uri for ref in refs}
        for path in self.memory.journal.glob("*.json"):
            row = self.memory.evidence(path.stem)
            if (row.domain == Domain.EXECUTION and row.event_type == "tool_started"
                    and row.id != start.id and row.payload.get("robot_id") == start.payload["robot_id"]):
                _require(row.timestamp < end.timestamp, "another motion superseded this placement")
            if blobs.isdisjoint(ref.uri for ref in row.resource_refs):
                continue
            # The same observation may be read again, including after a restart.
            # A new resource ID for the same bytes does not make a new observation.
            related = None
            if row.domain == Domain.STATE and row.event_type == "observation":
                related = row.payload.get("related_call_id")
            elif row.domain == Domain.VERIFICATION and row.event_type == "verification":
                related = row.payload["result"]["verification"]["related_call_id"]
            _require(row.timestamp > end.timestamp and row.source == self.chain.verifier_tool
                     and (row.session_id, row.task_id, related) == (end.session_id, end.task_id, end.call_id),
                     "effect evidence reused outside this placement")

    async def execute(self, arguments, context):
        config = self.chain
        call_id = arguments["execution_call_id"]
        rows = _task_journal(self.memory, context.session_id, context.task_id)
        conclusion, reason = "uncertain", "original whole-body completion or independent evidence unavailable"
        refs, effect = (), {}
        try:
            start, end = _lifecycle(rows, Domain.EXECUTION, config.operation_tool, call_id)
            control = _payload(end)
            _require(start.payload["robot_id"] == context.robot_id
                     and start.payload["task_execution"]["household"] == config.configuration_id
                     and end.status == "completed" and control.get("control_ended") is True
                     and control.get("stop_confirmed") is True, "same-call controller end not established")
            _require(control.get("status", "completed") == "completed"
                     and control.get("provider_dispatched", True) is True
                     and control.get("control_released", True) is True,
                     "controller receipt contradicts placement completion or release")
            identity = {"execution_call_id": call_id, "robot_id": context.robot_id, "item_id": config.item_id,
                        "zone_id": config.zone_id, "skill_version": config.skill_version,
                        "scene_version": config.scene_version}
            result = await self.provider.execute(dict(identity), context)
            _require(all(result.payload.get(k) == v for k, v in identity.items()) and result.resource_refs
                     and result.payload.get("post_execution_verified") is True
                     and all(verified_blob(self.memory, ref) for ref in result.resource_refs),
                     "independent evidence scope or raw resource differs")
            self._check_observation(start, end, result.resource_refs)
            obs = Record(context.session_id, context.task_id, config.verifier_tool, Domain.STATE,
                         "observation", "observed", {**result.payload, "related_call_id": call_id},
                         result.resource_refs, call_id=context.call_id)
            _require(obs.timestamp > end.timestamp, "independent observation is not after controller end")
            self.memory.write(obs)
            checks = [result.payload.get(k) for k in ("in_goal_zone", "stable", "released")]
            value = False if any(v is False for v in checks) else True if all(v is True for v in checks) else None
            conclusion = {True: "success", False: "failure", None: "uncertain"}[value]
            reason = "independent placement, stability and release checks"
            refs = result.resource_refs
            effect = {"effect": {"predicate": "placed", "subject_id": config.item_id,
                                 "receptacle_id": config.zone_id, "value": value,
                                 "observation_record_ids": [obs.id]}}
        except (KeyError, OSError, ValueError, TypeError, ToolError) as error:
            reason = str(error)
        return ToolResult({"scene_version": config.scene_version, **effect},
                          verification=Verification(config.item_id, conclusion, reason, refs, call_id))

    async def cancel(self, context):
        return await self.provider.cancel(context)
