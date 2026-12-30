"""Opt-in TopAgent query for 02-A, with host-owned evidence and no action port."""
from collections import deque
from copy import deepcopy
import re

from .action_evidence import _id
from .cup_autonomy import SAMPLE, SOURCE, check_reference, strategy
from .single_cup import CLOSED, INSTRUCTION, SLOTS, review_opening
from .station_frame import same_camera_service
from .topagent_effect import _coral
from .topagent_entry import client_for, reviewed_bridge
from .topagent_handoff import _latest
from .v6_log import _matches, _require, digest


def check_sample(sample):
    _require(_matches(sample, table="A", noun="cup") and sample.get("source") in (SAMPLE, "operator_visual_review")
             and sample.get("side") in ("left", "right") and _id(sample.get("operator"))
             and isinstance(sample.get("image_sha256"), str)
             and re.fullmatch("[0-9a-f]{64}", sample["image_sha256"]), "reviewed_cup_sample_required")
    if sample["source"] == SAMPLE:
        check_reference(sample)


def _review_matches(sample, current, data):
    if sample["source"] != SAMPLE:
        return current.get("review_source") == "operator_visual_review"
    evidence = current.get("cup_detection", {})
    if not (_matches(current, review_source=SOURCE)
            and _matches(evidence, image_sha256=data["image_sha256"], frame_id=data["frame_id"],
                         web_frame_id=data["web_frame_id"], slot=current.get("participant_slot"),
                         session=data["camera_session"])):
        return False
    strategy(sample, evidence)
    return True


def cup_position_decision(side, slot):
    """A participant-relative decision is never an action ticket."""
    _require(side in ("left", "right") and slot in SLOTS, "unconfirmed_cup_position")
    if slot == side:
        reason, message = "same_side", "杯已在样板同侧，无需移放。"
    elif slot == "center":
        target = "左" if side == "left" else "右"
        reason, message = "needs_transfer", f"杯在中间，目标在体验者{target}侧。实动需另批。"
    else:
        reason, message = "outside_single_step", "杯在样板反侧，超出本次单步范围，暂停。"
    return dict(CLOSED, same_side=slot == side, reason=reason, message=message)


def compare_fixed_cup(sample, observations, *, run_id):
    """Check two live reviews in this host, independently of the observation-only tool."""
    check_sample(sample)
    _require(_id(run_id) and len(observations) == 2, "two_cup_observations_required")
    previous = slot = None
    for version, obs in enumerate(observations, 1):
        data = obs["data"]
        objects = data["objects"]
        _require(_matches(obs, subject="world", target_call_id=None, scene_version=version,
                          after_call=data["observation_call_id"]) and _id(obs["observation_id"])
                 and _id(obs["after_call"]) and _id(data.get("map_version"))
                 and _matches(data, run_id=run_id, task_id="fixed", scene_version=version,
                              source_kind="dexhand", synthetic=False, held=None, robot_station="table")
                 and _coral(data) and data["image_sha256"] != sample["image_sha256"]
                 and len(objects) == 1, "separate_reviewed_cup_view_required")
        current = next(iter(objects.values()))
        _require(_matches(current, noun="cup", reviewed_table="B", operator=sample["operator"])
                 and _review_matches(sample, current, data)
                 and current.get("participant_slot") in SLOTS, "reviewed_table_b_cup_required")
        if previous:
            _require(_matches(data, **{k: previous[k] for k in ("source_id", "camera_session", "map_version")})
                     and same_camera_service(previous, data) and data["frame_id"] > previous["frame_id"]
                     and data["device_timestamp_ms"] > previous["device_timestamp_ms"]
                     and data["image_sha256"] != previous["image_sha256"]
                     and obs["observation_id"] != observations[0]["observation_id"]
                     and obs["after_call"] != observations[0]["after_call"], "cup_view_not_advanced")
            _require(slot == current["participant_slot"], "cup_slot_changed_before_approval")
        previous, slot = data, current["participant_slot"]
    return dict(run_id=run_id, sample_side=sample["side"], current_slot=slot, source=sample["source"],
                sample_sha256=sample["image_sha256"], current_observation=obs["observation_id"],
                current_sha256=data["image_sha256"], **cup_position_decision(sample["side"], slot))


def cup_context_spec(sample):
    """Expose reviewed A and current B facts to a native planner, without an action or an answer key.

    Keep calibrated and operator observations distinct. No map registration
    or exposure claim.
    """
    from agent_v1.tools import SkillSpec
    check_sample(sample)
    reference = deepcopy(sample)

    def compare(_, ctx):
        obs = _latest(ctx.observations)
        data = obs["data"] if obs else {}
        objects = data.get("objects", {})
        current = next(iter(objects.values()), {})
        if (not _matches(data, run_id=ctx.run_id, task_id=ctx.task_id, scene_version=ctx.scene_version,
                         source_kind="dexhand", synthetic=False, held=None, robot_station="table")
                or not _matches(obs, after_call=data.get("observation_call_id"), target_call_id=None)
                or len(objects) != 1 or not _matches(current, noun="cup", reviewed_table="B",
                    operator=reference["operator"]) or not _review_matches(reference, current, data)
                or current.get("participant_slot") not in SLOTS
                or not re.fullmatch("[0-9a-f]{64}", data.get("image_sha256", ""))
                or data["image_sha256"] == reference["image_sha256"]):
            return dict(status="rejected", data=dict(CLOSED, reason="separate_reviewed_cup_view_required"))
        facts = dict(sample_side=reference["side"], current_slot=current["participant_slot"],
                     sample_sha256=reference["image_sha256"], current_sha256=data["image_sha256"],
                     current_observation=obs["observation_id"], source=reference["source"])
        ctx.emit("cup_context", **facts)
        return dict(status="ok", data=dict(CLOSED, **facts))

    return SkillSpec("cup_context", "Read the sample and current cup slots from the participant's viewpoint.",
                     dict(type="object", properties={}, additionalProperties=False, required=[]),
                     compare, role="query", meta=dict(discovery=True, provider="external"))


def evaluate(inputs):
    """Walk only as far as the original recorded evidence permits."""
    from .single_cup_transfer import propose_child, review_finish

    report = review_opening(**inputs["opening"])
    stage = report["status"]
    if stage not in ("already_aligned", "review_fixed_transfer"):
        return report
    if stage == "already_aligned" and any(k in inputs for k in ("grasp", "held", "place", "link", "returned")):
        return dict(report, status="paused", reason="unexpected_transfer")
    if "returned" in inputs and "final" not in inputs:
        return dict(report, status="paused", reason="missing_final_review")
    if "held" in inputs and "grasp" not in inputs:
        return dict(report, status="paused", reason="missing_grasp_preview")
    previews = []
    if stage == "review_fixed_transfer":
        for name in ("grasp", "place"):
            if name not in inputs:
                break
            packet = inputs[name]
            _require(packet["action"] == name, "wrong_child_order")
            item = propose_child(report, link=inputs["link"], packet=packet,
                                 previous=previews[0] if previews else None,
                                 held=inputs.get("held") if previews else None)
            if item["status"] != "preview":
                return dict(report, status="paused", reason=item["reason"], child_review=item)
            previews.append(item)
        if "place" in inputs and len(previews) != 2:
            return dict(report, status="paused", reason="missing_grasp_preview")
        if previews:
            report = dict(report, status="grasp_preview" if len(previews) == 1 else "pair_preview",
                          proposals=previews)
    if "final" not in inputs:
        return report
    evidence = {k: inputs["opening"][k] for k in ("plan", "candidate", "arrival")}
    effect = review_finish(dict(report, status=stage), **evidence, final=inputs["final"],
                           proposals=previews or None, returned=inputs.get("returned"),
                           folder=inputs.get("folder"))
    return dict(report, status=effect["status"], effect=effect)


def review_in_host(inputs, *, checkpoint=None):
    """Advance a real AgentSession by one recorded query. Only compact advice
    enters model-visible history. No transport URLs, frame bytes or fixture
    answers are accepted as tool arguments. A pending action is never resumed.
    """
    from agent_v1.orchestrator import AgentSession
    from agent_v1.tools import SkillSpec, ToolRegistry

    _, entry = reviewed_bridge()
    opening = inputs["opening"]
    plan = opening["plan"]
    identity = {k:plan[k] for k in ("run_id","task_id")}
    immutable = digest({k:opening[k] for k in ("sample","candidate","plan")})
    arrival = opening.get("arrival")
    arrival = arrival if isinstance(arrival, dict) else {}
    phases = arrival.get("handoff")
    phases = phases if isinstance(phases, dict) else {}
    # Only later evidence may be appended. A checkpoint cannot replace a stop or a frame.
    stop = digest([arrival.get("capture"), {k:v for k,v in phases.items()
                                           if k != "control_events"}])
    seen = digest(dict(opening, arrival={k:v for k,v in arrival.items() if k != "backend_exit"}))
    outputs = []
    prior = []

    def query(_, ctx):
        _require(_matches(vars(ctx), **identity), "different_host_task")
        report = evaluate(inputs)
        if prior and report["status"] != "query_original_only":
            last = prior[-1]
            if last["status"] == "stop_confirmed":
                _require(last["stop_digest"] == stop, "changed_stop")
            elif last["status"] == "await_navigation_exit":
                _require(last["seen_digest"] == seen, "changed_arrival")
            elif last["status"] not in ("planned", "review_adjustment"):
                _require(last["arrival_digest"] == digest(opening), "changed_arrival")
            for i, fingerprint in enumerate(last["children"]):
                _require(len(report.get("proposals", [])) > i and
                         digest(report["proposals"][i]) == fingerprint, "changed_child")
        ctx.emit("cup_opening_review", opening_digest=immutable, report_sha256=digest(report),
                 sample_digest=digest(opening["sample"]), stop_digest=stop, seen_digest=seen,
                 arrival_digest=digest(opening), children=[digest(p) for p in report.get("proposals", [])],
                 status=report["status"])
        outputs.append(report)
        return dict(status="ok", data=dict(CLOSED, status=report["status"],
            reason=report.get("reason"), observed_sample=report.get("memory",{}).get("side"),
            destination=report.get("destination"), next_skill=report.get("skill")))

    registry = ToolRegistry([SkillSpec("review_cup_opening", "Review the single-cup sample and current evidence.",
        dict(type="object", properties={}, additionalProperties=False, required=[]), query,
        role="query", meta=dict(discovery=True))])
    turns = deque([("review_cup_opening", {})])
    client = client_for(turns)
    if checkpoint is None:
        session = AgentSession(INSTRUCTION, registry=registry, client=client, **identity)
    else:
        session = AgentSession.restore(deepcopy(checkpoint), registry=registry, client=client)
        prior = [e for e in session.audit if e.get("stage") == "cup_opening_review"]
        _require(_matches(session.state, **identity, instruction=INSTRUCTION, status="ready", pending=None)
                 and prior and all(e["sample_digest"] == digest(opening["sample"]) for e in prior)
                 and (prior[-1]["opening_digest"] == immutable or
                      (prior[-1]["status"] == "review_adjustment"
                       and digest((opening.get("previous_move") or {}).get("advice")) == prior[-1]["report_sha256"])),
                 "different_opening_checkpoint")
        next_input = {"review_fixed_transfer":"grasp", "grasp_preview":"place",
                      "pair_preview":"final", "already_aligned":"final"}
        last_status = prior[-1]["status"]
        _require((last_status == "planned" and opening.get("arrival") is not None)
                 or (last_status == "stop_confirmed" and arrival.get("inventory") is not None)
                 or (last_status == "await_navigation_exit" and arrival.get("backend_exit") is not None)
                 or (last_status == "review_adjustment" and opening.get("previous_move") is not None)
                 or (last_status in next_input and inputs.get(next_input[last_status]) is not None)
                 or opening.get("unresolved") is not None, "reopen_original_only")
    session.run(1)
    _require(not turns and len(outputs) == 1 and not session.state["verified_actions"]
             and session.status == "ready", "native_cup_review_incomplete")
    return dict(CLOSED, host_entry=entry, report=outputs[0], checkpoint=session.checkpoint(),
                restored=checkpoint is not None, model_requests=0, external_sends=0, device_reads=0)
