"""Closed TopAgent opening and checkpoint replay for the five original instructions."""
from collections import deque
from copy import deepcopy
import json

from scene_memory.topagent_entry import client_for, reviewed_bridge
from scene_memory.topagent_skills import compare_catalog
from scene_memory.topagent_story import _rules
from scene_memory.topagent_story_host import _usable
from scene_memory.v6_log import _require


class NoSend:
    """A closed transport boundary. No successful selection or receipt can be produced."""
    transport = "offline_619_no_send"

    def __init__(self):
        self.requests = []

    def select(self, task, step):
        self.requests.append(dict(kind="selection", task=task, step=step, sent=False))
        raise ValueError("offline_stop_before_selection")

    def submit(self, request):
        self.requests.append(dict(kind="handoff", request=deepcopy(request), sent=False))
        return False

    def boundary(self, session):
        """Correlate the intercepted request with the native preflight, not a planned ID."""
        request, = self.requests
        stage = "operator_handoff" if request["kind"] == "handoff" else "selection_request"
        event, = [e for e in session.audit if e["event"] == "skill_io" and e.get("stage") == stage]
        call = session.state["calls"][event["call_id"]]
        _require(call.get("approved_by") and call.get("preflight"), "missing_native_approval")
        scope = {k: call[k] for k in ("skill", "args", "call_id", "step_id", "plan_version", "scene_version")}
        return dict(request, host=dict(scope, run_id=session.run_id, task_id=session.task_id,
                    observation_id=call["preflight"]["observation_id"], status=call["status"]))

    def registry(self, folder, ports, *, active_controllers, dexhand_execute=False, lease=None):
        from agent_v1.external import build_registry
        from agent_v1.selection import SelectionLedger
        from scene_memory.topagent_native_slot import native_slot_placement

        def unbound(*_):
            raise ValueError("use_reviewed_observation_and_effect_ports")

        def factory(provider, session_for):
            shelf = {k: ports[k] for k in ("catalog", "frame_for", "inventory_for_frame", "receipt_for",
                                            "effect_for", "still_current")}
            self.native = build_registry(
                provider=provider, observe=unbound, verify_effect=unbound, shelf=shelf, lease=lease,
                still_current=ports["still_current"], active_controllers=active_controllers,
                submit=self.submit, selector=self, ledger=SelectionLedger(folder, transport=self.transport),
                placement_for=native_slot_placement(session_for), dexhand_execute=dexhand_execute)
            return self.native
        return factory


def open_story(number, text, folder, limits, shelf_instruction):
    from agent_v1.whole_body import RELEASE, WHOLE_BODY

    run, task = "offline619-" + number, "story" + number
    bridge, entry = reviewed_bridge()
    evidence = bridge.story_evidence(run, task)
    ports = dict(evidence.ports(), catalog=compare_catalog(RELEASE, WHOLE_BODY, shelf_instruction))
    wire = NoSend()
    turns = deque([("review_story", {}), ("observe", {})])
    client = client_for(turns)
    client.max_calls = limits.max_calls
    # Whole native registry is visible for inspection only. No live ports or approvals.
    factory = wire.registry(folder, ports, active_controllers=lambda: None)
    config = dict(number=number, run_id=run, task_id=task, limits=limits, evidence=ports,
                  registry_for=factory, action_names=[*WHOLE_BODY, "dexhand_grasp", "navigate"])
    session = bridge.connect_story(text, client=client, **config)
    session.run(2)
    _require(not turns and not wire.requests, "unexpected_probe_path")
    results = [e["result"] for e in session.audit if e["event"] == "tool_result"]
    checkpoint = json.loads(json.dumps(session.checkpoint(), allow_nan=False))
    resumed_client = client_for(deque())
    resumed_client.max_calls = limits.max_calls
    resumed = bridge.connect_story(text, client=resumed_client, checkpoint=checkpoint, **config)
    _require(session.state["calls"] == resumed.state["calls"] and
             session.state["plan_version"] == resumed.state["plan_version"], "lost_host_history")
    _require(results[0].get("data", {}).get("decision") == "observe" and
             evidence.last_issue and evidence.last_issue["reason"] == "current_camera_packet_required"
             and not session.state["verified_actions"], "unexpected_host_observation")
    navigation = wire.native.get("navigate")
    _require(navigation and _usable(navigation), "unexpected_navigation_registry")
    progress = bridge.story_progress(resumed)
    _require(progress["story"] == number and not progress["execution_authorized"]
             and not progress["resend"] and not progress["verified_calls"]
             and not wire.requests, "unexpected_story_progress")
    return dict(number=number, instruction=text, status="external_inputs_required",
                camera_issue=evidence.last_issue, field_booking=False, human_interventions=None,
                first_blocker=_rules(number)([])["reason"], live_observation="missing",
                host_tools=results, progress=progress, restored=True, host_entry=entry,
                navigation_registration=dict(schema=navigation.parameters, provider=navigation.meta["provider"],
                    implementation=navigation.handler.__module__, navigation_for_configured=False,
                    story_role="consume_original_station_handoff_only", sent=False),
                proposed_requests=wire.requests, sent=False, physical_verified=False), wire.native, resumed.registry
