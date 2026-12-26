"""Offline contract fixtures only. No physical or image-recognition conclusions."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("example_shelf_catalog")
from primitive_vla.contracts import ResourceRef
from primitive_vla.tools.contracts import ToolResult

from scene_memory.topagent_effect import shelf_control_returned, shelf_verdict
from scene_memory.topagent_skills import SHELF


@pytest.fixture
def sample():
    fields = dict(task=SHELF, step=40000, control_returned=True)
    action = dict(role="action", skill="shelve_bowl", status="ok", step_id="s1", seq=3, settled_seq=4,
                  scene_version=1, call_id="action", return_fields=fields,
                  args=dict(bowl_id="b", rack_id="r", layer=2))
    receipt = dict(run_id="run", task_id="task", call_id="action", scene_version=1,
                   result=dict(status="ok", data=fields.copy()))
    data = dict(run_id="run", task_id="task", after_call_id="action", observation_call_id="look",
                scene_version=2, map_version="map-A", source_kind="coral", synthetic=False,
                source_id="device", evidence_ref="coral:device:cam:41", image_sha256="d"*64,
                camera_session="cam", frame_id=41, device_timestamp_ms=3400.0)
    obs = dict(subject="world", observation_id="world2", target_call_id="action", after_call="look",
               seq=7, scene_version=2, data=data)
    prior = dict(subject="world", observation_id="world1", scene_version=1, seq=2,
                 data=dict(data, scene_version=1, evidence_ref="coral:device:cam:20", image_sha256="e"*64,
                           observation_call_id="initial", after_call_id=None, frame_id=20, device_timestamp_ms=1200))
    ctx = SimpleNamespace(run_id="run", task_id="task", step_id="s1", call_id="verify", skill="verify_effect",
                          scene_version=2, target=action, observations=(prior, obs))
    scope = dict(session_id="run", task_id="task", execution_call_id="action", item_id="b", zone_id="r",
                 scene_version="map-A", stop_record_id="stop", end_record_id="end")
    rows = [dict(exposure_ns=500000000*i, detection=dict(profile_id="test-profile", image_sha256=k*64))
            for i, k in enumerate("abcd")]
    review = dict(scope=scope, view=dict(level=2, camera_session="cam", zone_id="r", scene_version="map-A"),
                  checks=dict(stable=True, released=True, in_goal_zone=True), observations=rows)
    return ctx, receipt, review


def evidence(review):
    raw = json.dumps(review).encode()
    checksum = sha256(raw).hexdigest()
    resource = ResourceRef(uri="blob:" + checksum, media_type="application/json")
    stamp = dict(first_ns=500000000, last_ns=1500000000, review_sha256=checksum,
                 interrupted=not all(review["checks"].values()))
    payload = dict(execution_call_id=review["scope"]["execution_call_id"], item_id="b", zone_id="r", scene_version="map-A",
                   shelf_window=stamp, review_resource_id=resource.id, post_execution_verified=True,
                   evidence_mode="independently_annotated_fixed_view", **review["checks"])
    return dict(effect=ToolResult(payload, resource_refs=(resource,)), review_bytes=raw)


@pytest.mark.parametrize("skill,step,expected", [
    ("observe", None, True), ("observe", "s1", True), ("observe", "s2", False),
    ("verify_effect", None, False), ("verify_effect", "s1", True), ("verify_effect", "s2", False),
    ("shelve_bowl", "s1", False),
])
def test_control_step(sample, skill, step, expected):
    ctx, receipt, _ = sample
    ctx.skill, ctx.step_id = skill, step
    assert shelf_control_returned(ctx, receipt) is expected
    ctx.target = None
    assert shelf_control_returned(ctx, receipt) is False


def test_control_and_single_frame_never_suffice(sample):
    ctx, receipt, review = sample
    receipt["result"]["data"]["success"] = True
    assert shelf_verdict(ctx, receipt=receipt)["conclusion"] == "uncertain"
    assert shelf_verdict(ctx, **evidence(review))["conclusion"] == "uncertain"
    review["observations"] = review["observations"][-1:]
    assert shelf_verdict(ctx, receipt=receipt, **evidence(review))["conclusion"] == "uncertain"


@pytest.mark.parametrize("field,value", [("control_returned", False), ("control_returned", 1),
                                         ("task", "other"), ("step", 40000.0), ("simulated", True)])
def test_control_gate(sample, field, value):
    ctx, receipt, review = sample
    receipt["result"]["data"][field] = value
    assert shelf_verdict(ctx, receipt=receipt, **evidence(review))["conclusion"] == "uncertain"


@pytest.mark.parametrize("location,key,value", [
    ("action", "status", "unknown"), ("action", "settled_seq", 7), ("action", "call_id", "other"),
    ("receipt", "scene_version", 2), ("receipt", "run_id", "other"), ("receipt", "call_id", "other"),
    ("obs", "target_call_id", "other"), ("obs", "scene_version", 1), ("obs", "seq", 2),
    ("data", "synthetic", True), ("data", "archived", True), ("data", "map_version", "map-B"),
    ("data", "before_control_return", True), ("view", "source_kind", "executor"),
    ("scope", "independent_of_executor", False),
    ("data", "map_version", None), ("data", "image_sha256", "e"*64), ("data", "after_call_id", "other"),
    ("data", "device_timestamp_ms", 1200), ("data", "camera_session", "other"), ("data", "frame_id", 42),
    ("before", "device_timestamp_ms", float("nan")),
    ("scope", "item_id", "another-bowl"), ("scope", "execution_call_id", "another-action"),
    ("scope", "task_id", "other"), ("scope", "session_id", "other"),
    ("before", "map_version", "map-B"), ("before", "scene_version", 2),
    ("view", "level", 1), ("view", "camera_session", "another"),
])
def test_foreign_input(sample, location, key, value):
    ctx, receipt, review = sample
    obs = ctx.observations[-1]
    dict(action=ctx.target, receipt=receipt, obs=obs, data=obs["data"], before=ctx.observations[0]["data"],
         scope=review["scope"], view=review["view"])[location][key] = value
    result = shelf_verdict(ctx, receipt=receipt, **evidence(review))
    assert result["conclusion"] == "uncertain" and not result["evidence"]


def test_latest_only(sample):
    ctx, receipt, review = sample
    prior, current = ctx.observations
    stale = deepcopy(prior)
    stale["data"].update(image_sha256="e"*64, evidence_ref="coral:device:cam:42", frame_id=42)
    for ctx.observations in ((stale, current), (prior, current, stale), (current,), ()):
        assert shelf_verdict(ctx, receipt=receipt, **evidence(review))["conclusion"] == "uncertain"


def test_bound_independent_bundle(sample):
    ctx, receipt, review = sample
    args = evidence(review)
    args["review_bytes"] += b" "
    assert shelf_verdict(ctx, receipt=receipt, **args)["conclusion"] == "uncertain"
    for stable, expected in ((True, "success"), (False, "failure"), (None, "uncertain")):
        review["checks"]["stable"] = stable
        result = shelf_verdict(ctx, receipt=receipt, **evidence(review))
        assert result["conclusion"] == expected
        assert result["evidence"] == ([] if stable is None else ["world2"])


def test_host_accepts_current_evidence(sample):
    pytest.importorskip("agent_v1")
    from agent_v1.orchestrator import AgentSession
    from agent_v1.tools import CallContext, ToolRegistry

    ctx, receipt, review = sample
    host = AgentSession("Contract only", run_id=ctx.run_id, task_id=ctx.task_id,
                        client=SimpleNamespace(complete=pytest.fail), registry=ToolRegistry(),
                        scene_version=ctx.scene_version)
    host.state["observations"] = list(ctx.observations)
    result = shelf_verdict(CallContext(**vars(ctx)), receipt=receipt, **evidence(review))
    normalized = host._normalise(result, "verify")
    assert normalized["conclusion"] == "success"
    assert host._evidence_problem(normalized["evidence"], ctx.target) is None


@pytest.mark.parametrize("case", ["independent", "no_evidence", "expired", "disabled",
                                  "missing_layer", "stale_layer", "foreign_return", "lost_ack", "refresh"])
def test_host_handoff_observe_and_judge(sample, case):
    """Drive the unchanged host. Submission is only an in-memory list in this fixture."""
    from collections import deque
    from io import BytesIO
    from PIL import Image
    pytest.importorskip("agent_v1.workstation")
    from agent_v1.integration import start
    from scene_memory.topagent_handoff import review_shelf_step, shelf_registry
    from scene_memory.topagent_relations import review_relations
    from scripts.check_619_topagent import client_for

    _, receipt, review = sample
    objects = {"b": dict(noun="bowl", color="pink"),
               "r": dict(noun="rack"), "t": dict(noun="table")}
    requests, frames = [], []
    catalog = {SHELF: dict(configured=True, instruction_matches=True,
                           release_step=40000, simulation_tools=["shelve_bowl"])}

    def frame(ctx):
        after = ctx.target is not None
        seq = 41 if after else 20 + len(frames)
        frames.append(seq)
        buf = BytesIO()
        Image.new("RGB", (640, 480), (seq, 2, 3)).save(buf, "JPEG")
        jpeg = buf.getvalue()
        digest = sha256(jpeg).hexdigest()
        meta = dict(serial="device", session="cam", frame_id=seq, baseline_frame_id=seq-1,
                    device_timestamp_ms=seq*100, baseline_timestamp_ms=seq*100-20, producer_age_s=.02,
                    image_size=[640, 480], sha256=digest, map_version="map-A", run_id=ctx.run_id,
                    task_id=ctx.task_id, observation_call_id=ctx.call_id)
        if after:
            meta["after_call_id"] = ctx.target["call_id"]
            review["observations"][-1]["detection"]["image_sha256"] = digest
        return meta, jpeg

    def inventory(jpeg, data):
        link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id",
                                      "image_sha256", "evidence_ref")}
        layers = [dict(rack_id="r", layer=2, boundaries_visible=True, fully_visible=True,
                       occupancy="free")]
        review = dict(link, source_kind="visual_review", synthetic=False, receipt_sha256="a"*64,
                      support=[dict(object_id="b", table_id="t", direct=True, contact_visible=True)],
                      layers=[] if case in ("missing_layer", "stale_layer") else layers)
        result = review_relations(dict(data, objects=objects, receipt_sha256="a"*64,
                                       relation_evidence=review))
        if case == "stale_layer":
            result["objects"]["r"]["free_layers"] = [2]
        return result

    def submit(request):
        requests.append(request)
        if case == "lost_ack":
            raise TimeoutError
        return True

    def lookup(run, task, call):
        assert (run, task, call) == ("run", "task", requests[0]["call_id"])
        return dict(receipt, call_id="foreign") if case == "foreign_return" else receipt

    def effect(ctx):
        if case != "no_evidence":
            bundle = evidence(review)
            return bundle["effect"], bundle["review_bytes"]

    registry = shelf_registry(catalog, frame_for=frame, inventory_for_frame=inventory,
                              receipt_for=lookup, effect_for=effect,
                              still_current=lambda ctx, obs: case != "expired",
                              submit=None if case == "disabled" else submit)
    assert "carry_box" not in registry.names()
    args = dict(bowl_id="b", rack_id="r", layer=2)
    turns = deque([("observe", {}), ("decompose", dict(goals=[dict(id="g", goal="check shelf")])),
                   ("bind_object", dict(target_label="bowl", attributes={"color": "pink"})),
                   ("bind_object", dict(target_label="rack")),
                   ("bind_skills", dict(steps=[dict(id="s1", goal="g", skill="shelve_bowl", args=args)])),
                   ("shelve_bowl", dict(step_id="s1", **args)), ("observe", {}),
                   ("verify_effect", dict(step_id="s1"))])
    if case == "refresh":
        turns.appendleft(("observe", {}))
    host = start("Contract fixture", registry=registry, client=client_for(turns), scene_version=0,
                 run_id="run", task_id="task")
    host.run(6 if case == "refresh" else 5)
    if case == "refresh":
        assert frames == [20, 21] and host.state["scene_version"] == 2
        return
    preflight = review_shelf_step(host, "s1", catalog)
    saved = host.state["observations"][0]["data"]
    assert saved["receipt_sha256"] == "a"*64 and len(saved["relation_evidence_sha256"]) == 64
    incomplete = case in ("missing_layer", "stale_layer")
    assert preflight["decision"] == ("observe" if incomplete else "review_with_operator")
    assert not preflight["execution_authorized"]
    assert host.run()["status"] == "waiting_approval" and not requests
    host.approve(host.pending["approval_id"], True, operator="fixture")
    if case in ("expired", "disabled") or incomplete:
        assert not requests and host.state["steps"][0].get("not_sent") is True
        return
    if case == "lost_ack":
        assert host.status == "paused_unknown_outcome" and len(requests) == 1
        return
    assert host.run()["status"] == "waiting_external"
    request, = requests
    frames_before_return = frames.copy()
    receipt["call_id"] = review["scope"]["execution_call_id"] = request["call_id"]
    receipt["scene_version"] = request["scene_version"]
    assert host.pending["scene_version"] == request["scene_version"]
    delivered = host.deliver(receipt)
    automatic = [e for e in host.audit if e["event"] == "host_call" and e["purpose"] == "postaction"]
    if hasattr(host, "_post_action"):
        assert len(automatic) == 1
        assert delivered["verification"]["verdict"] == {
            "independent": "success", "no_evidence": "uncertain", "foreign_return": "observation_failed",
        }[case]
    else:
        assert not automatic and not host.state["verified_actions"]
        host.run(2)
    assert len(requests) == 1 and frames == frames_before_return + ([] if case == "foreign_return" else [41])
    assert host.state["verified_actions"] == ([request["call_id"]] if case == "independent" else [])
    if case != "foreign_return":
        verdict = next(e for e in reversed(host.audit) if e["event"] == "verification")
        assert verdict["target"] == request["call_id"]
        assert verdict["verdict"] == ("success" if case == "independent" else "uncertain")
