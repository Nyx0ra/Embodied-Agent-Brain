"""V4 proposal and one independently scored household chain, all offline."""
import asyncio
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
import pytest
from jsonschema import Draft202012Validator
from primitive_vla.contracts import Domain, ToolError
from primitive_vla.memory import Memory
from primitive_vla.planning import Decision, ModelPlanner
from primitive_vla.tools.contracts import ToolResult
from primitive_vla.tools.execution import ResourceManager
from primitive_vla.tools.registry import ToolRegistry
from primitive_vla.vlm import FunctionCall, VLMResponse

from scene_memory.host_bridge import build_task_service
from test_host_task_chain import ROOT, fixture_geometry


ARCHIVED_V4 = next((ROOT / "docs/evidence/2026-12-10").rglob("02_engineering_plan_example-*.json"), None)
POSE = {"x": 1.01, "y": 2.02, "yaw": 0.06}


def v4_fixture():
    if ARCHIVED_V4 is not None:
        return json.loads(ARCHIVED_V4.read_text(encoding="utf-8"))
    # Keep the offline gate executable in checkouts without the meeting archive.
    step = {"skill_id": "navigate_to_object",
            "arguments": {"target": {"kind": "scene_object", "basis": "locked_global_binding",
                                     "role_kind": "visit_target", "object_id": 165}}}
    return {"version": "room_recursive_node_loop_v4", "artifact_completeness": "complete",
            "plan": {"ordered_steps": [step]},
            "command": {"task_id": "synthetic-v4", "command_id": "synthetic-v4:station", "attempt": 1,
                        "node_id": "node", "visit_event_id": "visit", "scene_sha256": "1" * 64,
                        "real_dispatch_authorized": False, "steps": [step]}}


class FixtureProvider:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def execute(self, arguments, context):
        self.calls.append(context.call_id)
        return self.result(arguments, context)

    async def cancel(self, context):
        return True


@pytest.mark.parametrize(("fault", "expected"), [
    ("host_order_only", "uncertain"), ("wrong_map", "uncertain"), ("outside_yaw", "uncertain"),
    ("no_standstill", "uncertain"), ("control_held", "uncertain"), ("target_off_center", "uncertain"),
    ("wrong_request", "uncertain"), ("unsafe_distance", "uncertain"),
    ("receiver_missing", "uncertain"), ("receiver_refused", "uncertain"),
    ("receiver_old_call", "uncertain"), ("receiver_old_control", "uncertain"),
    ("effect_failure", "failure"), ("none", "success"), ("coral", "success"),
    ("coral_no_proof", "uncertain"), ("coral_wrong_alignment", "uncertain"),
    ("coral_swapped", "uncertain"), ("bad_rgb", "uncertain"),
], ids=["negative-host-order-only", "wrong-map", "outside-yaw", "no-standstill", "control-held",
        "target-off-center", "wrong-request", "unsafe-distance", "receiver-missing", "receiver-refused",
        "receiver-old-call", "receiver-old-control", "synthetic-effect-failure", "positive",
        "coral", "coral-no-proof", "coral-wrong-alignment", "coral-swapped", "bad-rgb"])
def test_first_chain_through_normal_host(tmp_path, fault, expected):
    run_first_chain(tmp_path, fault, expected)


def run_first_chain(tmp_path, fault, expected, *, wire=False, shelf_factory=None, link_factory=None):
    from scene_memory.household_first_chain import HouseholdChain

    async def run():
        scene = fixture_geometry()
        item, zone, desk, protected = sorted(scene.objects)[:4]
        map_version, frame = scene.snapshot.map_version, scene.snapshot.coordinate_frame
        archived = v4_fixture()
        approved = deepcopy(archived)
        approved["command"].update(command_id="offline-household:first-station", real_dispatch_authorized=True)
        chain = HouseholdChain(
            table_id=desk, item_id=item, zone_id=zone, scene_version=map_version,
            coordinate_frame=frame, parking_pose=(1.0, 2.0, 0.0), position_tolerance_m=0.05,
            yaw_tolerance_rad=0.10, skill_version="fixture/checkpoint-1",
            stand_off_range_m=(0.55, 0.75),
            v4_scene_sha256=archived["command"]["scene_sha256"], v4_target_id=165,
            navigate_tool="fixture.park", operation_tool="fixture.whole_body",
            item_argument="target_object", zone_argument="target_zone",
        )
        actions = []
        observed = {}
        requests = []

        def consume(data):
            index = len(actions)
            actions.append(data)
            return steps[index](data)

        class LocalDecisionConsumer:
            async def generate(self, request):
                action, args = consume(json.loads(request.text))
                return VLMResponse((FunctionCall(action, args),))

        if wire:
            import httpx
            from primitive_vla.vlm.gpt import GPTVLM

            def transport(req):
                assert req.url.host == "offline.invalid" and req.url.path == "/v1/responses"
                body = json.loads(req.content)
                requests.append(body)
                action, args = consume({"last_result": wire_feedback(body)})
                reply = {"action": action, "arguments": args}
                return httpx.Response(200, json={"status": "completed", "output": [
                    {"type": "function_call", "name": "decide", "arguments": json.dumps(reply)}]})

            adapter = GPTVLM("offline-placeholder", model="offline-placeholder",
                             base_url="https://offline.invalid/v1", transport=httpx.MockTransport(transport))
        else:
            adapter = LocalDecisionConsumer()
        planner = ModelPlanner(adapter)
        service = build_task_service(planner, tmp_path, allow_model_planner=True)
        agent = service.agent
        agent.router.resources.define_robot("fixture-g1", {"base", "arm"})
        memory = agent.memory
        planner.read_resource = memory.read_resource

        def same_station(args, context):
            return {"robot_id": context.robot_id, "nav_request_id": args["nav_request_id"],
                    "map_version": map_version, "coordinate_frame": frame,
                    **{key: args[key] for key in ("host_epoch", "control_session") if key in args}}

        def parked(args, context):
            assert args["parking_goal"] == {"x": 1.0, "y": 2.0, "yaw": 0.0}
            result = same_station(args, context)
            if fault == "wrong_map":
                result["map_version"] = "different-map"
            return ToolResult({**result, "status": "arrived", "stop_confirmed": True,
                               "control_released": fault != "control_held",
                               "final_pose": {**POSE, "yaw": 0.4} if fault == "outside_yaw" else POSE})

        def stopped(args, context):
            return ToolResult({**same_station(args, context), "navigation_call_id": args["navigation_call_id"],
                               "standstill": fault != "no_standstill", "table_id": desk, "final_pose": POSE,
                               "stand_off_m": 0.32 if fault == "unsafe_distance" else 0.63},
                              resource_refs=(memory.put_resource(b"independent stop fixture", "application/json"),))

        def captured(args, context):
            station = same_station(args, context)
            if fault == "wrong_request":
                station["nav_request_id"] = "another-request"
            png = BytesIO()
            Image.new("RGB", (20, 16), (20, 120, 130)).save(png, format="PNG")
            if fault.startswith("coral"):
                from scene_memory.household_first_chain import coral_station_result
                jpg = BytesIO()
                Image.new("RGB", (20, 16), (15, 160, 180)).save(jpg, format="JPEG")
                digest = sha256(jpg.getvalue()).hexdigest()
                alignment = {**args, "source_ref": "fixture-view", "table_id": desk, "item_id": item,
                             "table_correspondence_verified": True, "target_centered": True,
                             "image_sha256": "wrong" if fault == "coral_wrong_alignment" else digest}
                exposure = {"session": "rgb-1", "frame_id": 1, "clock_id": "fixture", "stop_clock_id": "fixture",
                            "stop_record_id": args["stop_record_id"], "image_sha256": digest, "buffer_refreshed": True,
                            "settled_by_ms": 1, "exposure_start_ms": 2, "source_ref": "fixture-exposure"}
                result = coral_station_result(memory, args, rgb=jpg.getvalue(), expected_session="rgb-1",
                    meta={"session": "rgb-1", "frame_id": 1, "producer_age_s": 0.01, "device_timestamp_ms": 2},
                    alignment=alignment, exposure=None if fault == "coral_no_proof" else exposure)
                if fault == "coral_swapped":
                    result = ToolResult(result.payload, (memory.put_resource(png.getvalue(), "image/png"),))
                observed["image_id"] = result.resource_refs[0].id
                return result
            image = memory.put_resource(b"invalid" if fault == "bad_rgb" else png.getvalue(), "image/png")
            if fault == "reused_search_frame":
                prior, = [r for r in (memory.evidence(p.stem) for p in memory.journal.glob("*.json"))
                          if r.event_type == "table_review"]
                image = prior.resource_refs[1]
            observed["image_id"] = image.id
            return ToolResult({**station, "navigation_call_id": args["navigation_call_id"],
                "freshness_evidence_level": ("host_order_and_dedup_only" if fault == "host_order_only"
                                             else "provider_post_settled_verified"),
                "provider_frame_proof": {"frame_seq": 42, "frame_seq_scope": "head/fixture",
                    "timestamp_source": "fixture-exposure-clock", "captured_at": 15.0,
                    "stop_record_id": args["stop_record_id"],
                    "buffer_refreshed": True, "post_settled_verified": True},
                "table_id": desk, "item_id": item, "table_correspondence_verified": True,
                "target_centered": fault != "target_off_center"}, resource_refs=(image,))

        def moved(args, context):
            assert args["skill_version"] == "fixture/checkpoint-1"
            assert args["target_object"] == item and args["target_zone"] == zone
            assert args["protected_object_ids"] == [protected]
            assert args["station"]["final_pose"] == POSE
            assert args["station"]["camera_resource_id"] == observed["image_id"]
            assert agent.router.resources.occupied(context.robot_id) == {"base": context.call_id, "arm": context.call_id}
            return ToolResult({"control_ended": True, "stop_confirmed": True, "effect": "unverified",
                               **control_extra})

        def handover(args, context):
            receipt = {**args, "accepted": fault != "receiver_refused"}
            if fault == "receiver_old_call":
                receipt["navigation_call_id"] = "old-call"
            if fault == "receiver_old_control":
                receipt["control_session"] = "old-control"
            return ToolResult(receipt, resource_refs=(memory.put_resource(b"independent receiver acknowledgement",
                                                                          "application/json"),))

        def effect(args, context):
            return ToolResult({"execution_call_id": args["execution_call_id"], "robot_id": context.robot_id,
                "scene_version": map_version, "skill_version": chain.skill_version,
                "item_id": item, "zone_id": zone, "in_goal_zone": fault != "effect_failure",
                "released": True, "stable": True, "post_execution_verified": True},
                resource_refs=(memory.put_resource(b"independent post-motion fixture", "application/json"),))

        nav, standstill, camera, operation, verifier = map(FixtureProvider, (parked, stopped, captured, moved, effect))
        control_extra = {}
        if shelf_factory is not None:
            verifier, control_extra = shelf_factory(chain, memory)
        receiver = None if fault == "receiver_missing" else FixtureProvider(handover)
        chain.register(agent.registry, memory, navigation=nav, standstill=standstill,
                       camera=camera, whole_body=operation, effect=verifier, takeover=receiver,
                       control_session=lambda robot_id: "fixture-control/current")
        session = service.start("place the target without touching the protected object", "fixture-g1", "fixture")
        chain.bind(agent, session, scene, protected_object_ids=(protected,))
        identity = link_factory(agent, session, chain) if link_factory else None
        rejected = chain.record_proposal(agent, session, archived)
        accepted = chain.record_proposal(agent, session, approved)

        def invoke(name, **args):
            return "call_tool", {"name": name, "arguments": args}

        def parking(proposal, command):
            return invoke(chain.navigate_tool, proposal_record_id=proposal.id,
                          command_id=command["command_id"], attempt=command["attempt"],
                          target_object=item, target_zone=zone)

        def after_denied(data):
            assert data["last_result"]["kind"] == "permission_denied"
            assert not nav.calls
            return parking(accepted, approved["command"])

        def after_parking(data):
            call = data["last_result"]
            observed["nav_id"] = call["call_id"]
            return invoke(chain.standstill_tool, navigation_call_id=call["call_id"])

        def picture(_):
            return invoke(chain.camera_tool, navigation_call_id=observed["nav_id"])

        def review(_):
            return invoke(chain.review_tool, navigation_call_id=observed["nav_id"])

        def confirm(_):
            return invoke(chain.takeover_tool, navigation_call_id=observed["nav_id"])

        def after_review(data):
            report = data["last_result"]["result"]["payload"]
            observed["report"] = report
            observed["review_record_id"] = report["handoff_record_id"]
            if identity:
                assert report["status"] == "ready" and report["independent_identity_review_required"]
                identity(agent, session, report)
            elif expected == "uncertain":
                assert report["status"] == "uncertain" and report["candidate_retained"] is True
            else:
                assert report["status"] == "ready"
            return move(data)

        def move(_):
            return invoke(chain.operation_tool, proposal_record_id=accepted.id,
                          command_id=approved["command"]["command_id"] + ":operation", attempt=1,
                          handoff_record_id=observed["review_record_id"], target_object=item, target_zone=zone)

        def verify(data):
            call = data["last_result"]
            assert call["result"]["payload"]["control_ended"] is True
            assert not agent.ledgers[session.id].complete()
            return invoke(chain.verifier_tool, execution_call_id=call["call_id"])

        def end(data):
            if expected == "uncertain":
                assert data["last_result"]["kind"] == "skill_condition"
            if expected == "success":
                assert data["last_result"]["result"]["resource_refs"] == []
                assert data["last_result"]["result"]["payload"]["status"] == "uncertain"
                assert data["last_result"]["result"]["payload"]["reason"] == "station superseded by motion"
                return "finish", {"outcome": "success", "message": "Offline independently verified"}
            if expected == "failure":
                assert data["last_result"]["result"]["verification"]["conclusion"] == "failure"
            if expected == "effect_unknown":
                assert data["last_result"]["result"]["verification"]["conclusion"] == "uncertain"
            return "ask_user", {"question": "Keep candidate pending?"}

        steps = [lambda _: parking(rejected, archived["command"]), after_denied, after_parking,
                 picture, confirm, review, after_review]
        steps += ([move, end] if expected == "uncertain" else [verify, review, end]
                  if expected == "success" else [verify, end])
        await service.tasks[session.id]
        assert len(actions) == len(steps), session.last_result
        events = memory.history(session.id)
        assert rejected.event_type == "proposal_rejected" and rejected.payload["proposal"] == archived
        assert archived["command"]["real_dispatch_authorized"] is False
        assert len(nav.calls) == 1 and len(operation.calls) == int(expected != "uncertain")
        if receiver is not None:
            assert len(receiver.calls) == int(identity is not None or expected != "uncertain" or fault.startswith("receiver"))
        assert agent.ledgers[session.id].complete() == (expected == "success")
        assert session.status == ("completed" if expected == "success" else "waiting_user")
        start = next(r for r in events if r.call_id == nav.calls[0] and r.event_type == "tool_started")
        assert start.payload["arguments"]["proposal_record_id"] == accepted.id
        report = observed["report"]
        review_record = memory.evidence(report["handoff_record_id"])
        assert review_record.domain == Domain.STATE and review_record.payload == report
        frame_record = memory.evidence(report["frame_record_id"])
        if fault in ("bad_rgb", "coral_swapped"):
            assert not frame_record.resource_refs
            assert frame_record.payload["result"]["payload"]["rejected_resources"] == [observed["image_id"]]
        else:
            assert frame_record.resource_refs[0].id == observed["image_id"]
            assert sha256(memory.read_resource(observed["image_id"])).hexdigest() == frame_record.resource_refs[0].uri[5:]
        assert memory.evidence(report["navigation_record_id"]).call_id == nav.calls[0]
        if fault.startswith("receiver"):
            receipt = memory.evidence(report["takeover_record_id"])
            assert receipt.payload["result"]["payload"]["status"] != "accepted"
        if expected == "uncertain":
            assert sum(r.event_type == "decision" and r.payload["arguments"].get("name") == chain.operation_tool
                       for r in events) == 2
        else:
            operation_start = next(r for r in events if r.call_id == operation.calls[0]
                                   and r.event_type == "tool_started")
            assert operation_start.payload["arguments"]["handoff_record_id"] == review_record.id
            assert operation_start.payload["task_execution"]["invalidated_camera_resource_id"] == observed["image_id"]
            if identity:
                task = operation_start.payload["task_execution"]
                assert task["sighting_record_id"] == start.payload["task_execution"]["sighting_record_id"]
                assert memory.evidence(task["identity_record_id"]).payload["verdict"] == "same"
            effect_record = next(r for r in events if r.event_type == "verification")
            assert effect_record.payload["result"]["verification"]["related_call_id"] == operation.calls[0]
        source = "archived V4" if ARCHIVED_V4 else "synthetic V4"
        print(f"{fault}: source={source}; V4 real_dispatch_authorized=false rejected; "
              f"station={report['status']}; navigation={len(nav.calls)}; "
              f"operation={len(operation.calls)}; independent={expected}; task={session.status}")
        if wire:
            turn = next(i for i, data in enumerate(actions, 1)
                        if (data["last_result"].get("result") or {}).get("payload") == report)
            print(json.dumps({"planner": "8ec3816 Responses/MockTransport", "requests": len(requests),
                              "review_consumed_on_request": turn, "station": report["status"],
                              "candidate_retained": report["candidate_retained"],
                              "review_record_id": report["handoff_record_id"], "frame_record_id": report["frame_record_id"],
                              "navigation_call_id": report["navigation_call_id"], "operation_calls": operation.calls}))
        await service.close()

    asyncio.run(run())


def wire_feedback(body):
    """Read the last action result from the serialized conversation."""
    results = []
    for turn in body["input"]:
        if turn.get("type") == "function_call_output":
            output = turn["output"]
            text = output if isinstance(output, str) else next(p["text"] for p in output if p["type"] == "input_text")
            results.append(json.loads(text))
        elif turn.get("role") == "user":
            for part in turn.get("content", []):
                if isinstance(part, dict) and part.get("text", "").startswith("Runtime update"):
                    results.append(json.loads(part["text"].partition("\n")[2]))
    if not results:
        return {}
    row = results[-1]
    if "call_id" not in row:
        return row
    return {**row, "result": {"payload": row.get("output", {}),
                              "verification": row.get("verification"),
                              "resource_refs": row.get("images", [])}}


@pytest.mark.parametrize("transition", ["restart", "device_reconnect", "missing_pose", "outside_pose"])
def test_current_generation_and_external_owner_survive_host_handoff(tmp_path, transition):
    run_handoff_recovery(tmp_path, transition)


def run_handoff_recovery(tmp_path, transition, *, link_factory=None):
    from scene_memory.household_first_chain import HouseholdChain, v4_call_receipts

    async def run():
        scene = fixture_geometry()
        item, zone, desk = sorted(scene.objects)[:3]
        proposal = v4_fixture()
        proposal["command"].update(command_id="generation-check", real_dispatch_authorized=True)
        external_task = proposal["command"]["task_id"]
        chain = HouseholdChain(desk, item, zone, scene.snapshot.map_version, scene.snapshot.coordinate_frame,
                               (1.0, 2.0, 0.0), 0.05, 0.10, (0.55, 0.75), "fixture/checkpoint-1",
                               proposal["command"]["scene_sha256"], 165)
        control = {"token": "device-1", "pose": POSE}
        count = {"frames": 0}
        calls = {"nav": [], "operation": []}

        class Planner:
            def __init__(self):
                self.start_steps([])

            def start_steps(self, steps):
                self.steps = iter(steps)
                self.arrived = asyncio.Event()
                self.feedback = []

            async def decide(self, context):
                result = context.data["last_result"]
                self.feedback.append(result)
                step = next(self.steps, None)
                if step is not None:
                    return step(result)
                self.arrived.set()
                await asyncio.Event().wait()

        def assemble():
            planner, registry, resources, memory = Planner(), ToolRegistry(), ResourceManager(), Memory(tmp_path)
            resources.define_robot("g1", {"base", "arm"})

            def nav(args, context):
                calls["nav"].append(context.call_id)
                return ToolResult({"robot_id": context.robot_id, "nav_request_id": args["nav_request_id"],
                                   "map_version": chain.scene_version, "coordinate_frame": chain.coordinate_frame,
                                   "final_pose": POSE, "status": "arrived", "stop_confirmed": True,
                                   "control_released": True})

            def still(args, context):
                return ToolResult({**args, "standstill": True, "table_id": desk, "stand_off_m": 0.63,
                                   **({"final_pose": control["pose"]} if control["pose"] is not None else {})},
                                  (memory.put_resource(b"standstill", "application/json"),))

            def camera(args, context):
                count["frames"] += 1
                png = BytesIO()
                Image.new("RGB", (16, 16), (10, count["frames"], 30)).save(png, format="PNG")
                return ToolResult({**args, "table_id": desk, "item_id": item,
                                  "table_correspondence_verified": True, "target_centered": True,
                                  "freshness_evidence_level": "provider_post_settled_verified",
                                  "provider_frame_proof": {"frame_seq": count["frames"], "frame_seq_scope": control["token"],
                                      "timestamp_source": "fixture", "captured_at": float(count["frames"]),
                                      "stop_record_id": args["stop_record_id"], "buffer_refreshed": True,
                                      "post_settled_verified": True}},
                                  (memory.put_resource(png.getvalue(), "image/png"),))

            def takeover(args, context):
                return ToolResult({**args, "accepted": True},
                                  (memory.put_resource(b"receiver acceptance", "application/json"),))

            def operation(args, context):
                calls["operation"].append(context.call_id)
                return ToolResult({"control_ended": True, "stop_confirmed": True})

            chain.register(registry, memory, navigation=FixtureProvider(nav), standstill=FixtureProvider(still),
                           camera=FixtureProvider(camera), takeover=FixtureProvider(takeover),
                           whole_body=FixtureProvider(operation), effect=FixtureProvider(lambda *_: ToolResult()),
                           control_session=lambda _: control["token"])
            return build_task_service(planner, tmp_path, registry=registry, resources=resources), planner

        def invoke(name, **args):
            return Decision("call_tool", {"name": name, "arguments": args})

        def inspect(name):
            return Decision("inspect_tool", {"name": name})

        def submit_from_schema(spec, name, references):
            assert spec["name"] == name
            schema = spec["input_schema"]
            args = {key: props["const"] if "const" in props else references[key]
                    for key, props in schema["properties"].items() if key in schema["required"]}
            Draft202012Validator(schema).validate(args)
            assert args["command_id"] and args["attempt"] == references["attempt"]
            return invoke(name, **args)

        async def wait_and_pause(service, planner, session):
            async with asyncio.timeout(5):
                done, _ = await asyncio.wait([service.tasks[session.id], asyncio.create_task(planner.arrived.wait())],
                                             return_when=asyncio.FIRST_COMPLETED)
                if service.tasks[session.id] in done:
                    pytest.fail(f"runner ended before pause: {session.status}, {session.last_result}")
                await service.pause(session.id)

        def report(result):
            return result["result"]["payload"]

        old, planner = assemble()
        session = old.start("one fixed placement", "g1", "fixture")
        chain.bind(old.agent, session, scene)
        identity = link_factory(old.agent, session, chain) if link_factory else None
        admitted = chain.record_proposal(old.agent, session, proposal)
        nav_args = {"proposal_record_id": admitted.id, "command_id": admitted.payload["navigation_command_id"],
                    "attempt": 1}
        known = {}

        def station_step(name):
            return lambda _: invoke(name, navigation_call_id=known["nav_id"])

        def after_nav(result):
            known["nav_id"] = result["call_id"]
            return station_step(chain.standstill_tool)(result)

        def op_decision(spec, handoff_id):
            return submit_from_schema(spec, chain.operation_tool, {
                "proposal_record_id": admitted.id, "handoff_record_id": handoff_id, "attempt": 1,
                "command_id": admitted.payload["operation_command_id"]})

        planner.start_steps([lambda _: inspect(chain.navigate_tool),
                             lambda spec: submit_from_schema(spec, chain.navigate_tool, nav_args),
                             after_nav, station_step(chain.camera_tool), station_step(chain.takeover_tool),
                             station_step(chain.review_tool)])
        await wait_and_pause(old, planner, session)
        initial = report(planner.feedback[-1])
        assert initial["status"] == "ready"
        assert initial["generation"]["host_epoch"] == old.agent.household_epoch
        assert calls == {"nav": [known["nav_id"]], "operation": []}
        if identity:
            identity(old.agent, session, initial)

        if transition == "device_reconnect":
            active = old
            control["token"] = "device-2"
        else:
            await old.close()
            active, planner = assemble()
            session = active.agent.load_session(session.id)
            chain.bind(active.agent, session, scene)
            assert active.agent.household_epoch != initial["generation"]["host_epoch"]
        if transition == "missing_pose":
            control["pose"] = None
        if transition == "outside_pose":
            control["pose"] = {**POSE, "x": 1.36}

        def stale_rejected(result):
            assert result["kind"] == "skill_condition" and calls["operation"] == []
            return station_step(chain.review_tool)(result)

        def reread_stale(result):
            assert report(result)["status"] == "uncertain"
            return station_step(chain.standstill_tool)(result)

        def reread_fresh(result):
            fresh = report(result)
            known["new"] = fresh
            assert fresh["generation"] != initial["generation"] and fresh["frame_record_id"] != initial["frame_record_id"]
            expected = "uncertain" if transition in ("missing_pose", "outside_pose") else "ready"
            assert fresh["status"] == expected
            return inspect(chain.operation_tool)

        planner.start_steps([lambda _: inspect(chain.operation_tool),
                             lambda spec: op_decision(spec, initial["handoff_record_id"]),
                             stale_rejected, reread_stale, station_step(chain.camera_tool),
                             station_step(chain.takeover_tool), station_step(chain.review_tool), reread_fresh,
                             lambda spec: op_decision(spec, known["new"]["handoff_record_id"])])
        active.resume(session.id)
        await wait_and_pause(active, planner, session)
        if identity:
            assert planner.feedback[-1]["kind"] == "skill_condition" and not calls["operation"]
            identity(active.agent, session, known["new"])
            planner.start_steps([lambda _: inspect(chain.operation_tool),
                                 lambda spec: op_decision(spec, known["new"]["handoff_record_id"])])
            active.resume(session.id)
            await wait_and_pause(active, planner, session)
        expected_operation = int(transition in ("restart", "device_reconnect"))
        if not identity:
            assert planner.feedback[6]["result"]["payload"]["status"] == (
                "accepted" if expected_operation else "uncertain")
        assert len(calls["operation"]) == expected_operation
        if expected_operation:
            assert planner.feedback[-1]["call_id"] == calls["operation"][0]
        else:
            assert planner.feedback[-1]["kind"] == "skill_condition"
        assert len(calls["nav"]) == 1

        outsider = active.agent.create_session("same V4 delivery in another session", "g1", "fixture")
        chain.bind(active.agent, outsider, scene)
        assert chain.record_proposal(active.agent, outsider, proposal).id == admitted.id
        alternative = deepcopy(proposal)
        alternative["command"]["command_id"] += ":other"
        with pytest.raises(ToolError, match="owned"):
            chain.record_proposal(active.agent, outsider, alternative)
        specs = active.agent.registry
        repeated_nav = submit_from_schema(specs.get(chain.navigate_tool).spec.to_dict(), chain.navigate_tool, nav_args)
        repeated_op = op_decision(specs.get(chain.operation_tool).spec.to_dict(), known["new"]["handoff_record_id"])
        if identity:
            assert (await active.agent._dispatch(session, deepcopy(repeated_op), 0, 5))["call_id"] == calls["operation"][0]
            assert len(calls["operation"]) == 1 and len(calls["nav"]) == 1
        for action in (repeated_nav, repeated_op):
            with pytest.raises(ToolError, match="same|matching"):
                await active.agent._dispatch(outsider, action, 0, 5)
        receipts = v4_call_receipts(active.agent.memory, external_task, "generation-check", 1)
        assert {r["call_id"] for r in receipts} == {*calls["nav"], *calls["operation"]}
        assert all((r["session_id"], r["task_id"]) == (session.id, session.task_id) for r in receipts)
        second = deepcopy(proposal)
        second["command"]["attempt"] = 2
        with pytest.raises(ToolError, match="authorization"):
            chain.record_proposal(active.agent, session, second)
        if not expected_operation:
            active.agent.authorize_execution_retry(session.id, "generation-check", 2)
            retry = chain.record_proposal(active.agent, session, second)
            assert retry.event_type == "proposal_accepted" and retry.payload["attempt"] == 2
            next_call = submit_from_schema(specs.get(chain.navigate_tool).spec.to_dict(), chain.navigate_tool,
                                           {**nav_args, "proposal_record_id": retry.id, "attempt": 2})
            new = await active.agent._dispatch(session, next_call, 0, 5)
            assert new["call_id"] != receipts[0]["call_id"] and new["status"] == "completed"
            next_receipt, = v4_call_receipts(active.agent.memory, external_task, "generation-check", 2)
            assert next_receipt["call_id"] == new["call_id"] and next_receipt["host_attempt"] == 2
            assert chain.record_proposal(active.agent, outsider, second).id == retry.id
            with pytest.raises(ToolError, match="matching"):
                await active.agent._dispatch(outsider, next_call, 0, 5)
            assert calls["nav"] == [known["nav_id"], new["call_id"]]
        print(f"{transition}: stale ready blocked, current takeover accepted, "
              f"station={known['new']['status']}, operation={len(calls['operation'])}, duplicate cross-session=0")
        await active.close()

    asyncio.run(run())
