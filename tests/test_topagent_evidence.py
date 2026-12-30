"""Original native control flow, generated linked evidence and a closed transport."""
from collections import Counter, deque
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import monotonic_ns, sleep
from types import SimpleNamespace

import pytest
from PIL import Image

from scene_memory.dexhand_camera import parse_dexhand_info
from scene_memory.topagent_evidence import StoryEvidence
from scene_memory.topagent_integration import connect_story, story_progress
from scene_memory.topagent_readonly import _capture_result
from scene_memory.topagent_skills import compare_catalog
from scene_memory.topagent_story import _FRAME
from scene_memory.v6_log import digest
from scripts.check_619_topagent import client_for
from scripts.review_619_stories import NoSend, instructions
from test_dexhand_camera import _header
from test_operation_view import limits
from test_posnav_review import linked, trial
from test_topagent_steps import _events, _image
from test_topagent_story_host import _slots
from test_topagent_table_story import table_rows


def _packet(ctx, row, i, stamp, *, preflight_depth=.8):
    """Pair two original-format headers and linked inventory receipts. No camera."""
    jpeg = _image(i)
    def depth_at(n):
        stream = BytesIO()
        mm = round(1000 * (preflight_depth if n == 3 else .8))
        Image.new("I;16", (640, 480), mm).save(stream, "PNG")
        return stream.getvalue()

    depth = depth_at(i)
    header = dict(_header(i), jpg=len(jpeg), png=len(depth))
    baseline = dict(_header(i - 1), jpg=len(_image(i - 1)), png=len(depth_at(i-1)))
    frame = parse_dexhand_info(header, now=header["stamp"] + .01)
    scope = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                 after_call_id=ctx.target["call_id"] if ctx.target else None)
    capture = dict(frame, **scope, source_kind="dexhand", dexhand=header, baseline_dexhand=baseline,
                   baseline_frame_id=baseline["meta"]["color"]["frame_number"],
                   baseline_timestamp_ms=baseline["meta"]["color"]["timestamp_ms"],
                   baseline_web_frame_id=baseline["number"], image_size=[640, 480],
                   sha256=sha256(jpeg).hexdigest(), depth_sha256=sha256(depth).hexdigest(),
                   map_version="map", clock_id="steady", timestamp_source="exposure",
                   exposure_ns=stamp, clock_ref="contract-calibration")
    data = dict(scope, synthetic=False, objects={}, scene_version=ctx.scene_version + 1)
    _capture_result(data, capture, jpeg, None, None, None)
    items = deepcopy(row["data"]["objects"])
    for cup in row["facts"].get("slots", {}).values():
        if cup:
            item = items[cup["object_id"]]
            item.update({k: cup[k] for k in ("instance_id", "identity_method", "identity_verified", "identity_ref")})
            item["bbox_xyxy"] = [290, 200, 350, 280] if item["color"] == "blue" else [420, 200, 470, 280]
    inventory = dict(data, objects=items, receipt_sha256=digest(items), image_size=[640, 480],
                     model="fixture-detector")
    link = {k: data[k] for k in _FRAME}
    relations = dict(link, source_kind="visual_review", synthetic=False,
                     receipt_sha256=digest(items), support=[
                         dict(object_id=oid, table_id=obj["on"], direct=True, contact_visible=True)
                         for oid, obj in items.items() if "on" in obj])
    state = dict(link, source_kind="sensor_review", review_ref="state-" + ctx.call_id,
                 independent_of_executor=True, held=None, robot_station=row["station_id"],
                 pose_id="base-" + row["station_id"])
    return dict(capture=capture, jpeg=jpeg, depth=depth, inventory=inventory, relations=relations, state=state)


def _cup(obs, row):
    facts = row["facts"]
    return dict({k: obs["data"][k] for k in _FRAME}, observation_id=obs["observation_id"],
                source_kind="visual_review", independent_of_executor=True, verified=True,
                review_ref="cup-" + obs["after_call"], station="brown",
                table_id=facts["table_id"], table_instance_id=facts["table_instance_id"],
                cup_area_visibility="full", demo_slots=_slots(row),
                slot_objects=[facts["slots"][k] for k in ("left", "center", "right")])


@pytest.fixture
def leg(tmp_path, linked, request):
    """Exercise one slot from long-table reference to a fresh brown-table verification."""
    pytest.importorskip("agent_v1.scene_bridge.planning")
    from agent_v1.external import ControllerLease
    from agent_v1.orchestrator import Limits
    from agent_v1.whole_body import RELEASE, WHOLE_BODY

    reference, before, after = table_rows()[:3]
    stations = {"brown": dict(linked["stations"]["desk"], station_id="brown")}
    sources, rows, turns, wire, lease = {}, [reference, before, before, after], deque(), NoSend(), ControllerLease()
    fault = getattr(request, "param", None)
    leg = SimpleNamespace(folder=tmp_path / "run", sources=sources, wire=wire, lease=lease, reads=[],
                          lag=0, preflight_depth=2. if fault == "depth" else .8)

    def frame(ctx):
        i = len(ctx.observations)
        leg.stamp = (5, 18, 19, 3000)[i]
        packet = _packet(ctx, rows[i], i + 1, leg.stamp, preflight_depth=leg.preflight_depth)
        if ctx.target:
            # Native deliver invokes its observer before returning to the caller.
            raw = leg.reply
            assert (leg.folder / ("delivery-" + sha256(raw).hexdigest() + ".json")).read_bytes() == raw
            assert leg.evidence.receipt_for("run", "task", ctx.target["call_id"]) == json.loads(raw)
            leg.seen_inside_deliver = True
        return packet

    def review(obs):
        leg.reads.append((len(leg.host.state["observations"]), obs["scene_version"]))
        i = obs["scene_version"] - 1
        if obs["after_call"] not in sources:
            row, data = rows[i], obs["data"]
            rec = dict({k: data[k] for k in _FRAME}, observation_id=obs["observation_id"],
                       independent_of_executor=True, source_kind="visual_review", review_ref=f"view-{i}",
                       stage=row["stage"], station_id=row["station_id"], facts=deepcopy(row["facts"]))
            if i in (1, 2):
                if fault == "new_reading" and i == 2:
                    rec["facts"]["measurement_ref"] = "new-measurement"
                envelope = limits(data, oid=before["facts"]["slots"]["left"]["object_id"], skill="move_slot")
                envelope["measurement"].update(measurement_ref=f"depth-{i}",
                                               depth_m=leg.preflight_depth if i == 2 else .8)
                rec["operation_envelope"] = envelope
            if i == 1:
                nav = dict(deepcopy(linked["handoff"]), station_id="brown", from_station="long")
                nav["observation_link"].update({k: data[k] for k in (
                    "observation_call_id", "after_call_id", "exposure_ns", "image_sha256", "evidence_ref")})
                rec.update(navigation=nav, navigation_capture=dict(linked["capture"], station_id="brown"))
            sources[obs["after_call"]] = rec
        return sources[obs["after_call"]]

    def cup(sid, obs):
        goal = dict(skill="move_slot", target="brown.blue", parameters=dict(src=0, dst=1),
                    execution_authorized=False)
        row, facts = _cup(obs, before), before["facts"]
        row.update({key: facts[key] for key in ("slot_axis_m", "axis_in_plan", "measurement_ref",
                    "axis_frame_id", "axis_verified", "offset_m", "other_table_unchanged")})
        if fault == "measurement" and obs["scene_version"] == 3:
            row["measurement_ref"] = "other-measurement"
        if fault == "new_reading" and obs["scene_version"] == 3:
            row["measurement_ref"] = "new-measurement"
        item = row["slot_objects"][0]
        return goal, dict(row, src=0, dst=1, step_id=sid, reference_slots=_slots(reference),
                          object_id=item["object_id"], instance_id=item["instance_id"], same_surface=True,
                          destination_free=True, path_clear=True, bypass_clear=True, empty=True,
                          stable=True, hands_free=True, interior_visible=True,
                          identity_method="independent_review", identity_ref="two-table-tracker")

    def effect(ctx):
        review = dict(_cup(ctx.observations[-1], after), proposal_sha256=digest(leg.proposal), attempt=1,
                      plan_sha256=sha256(leg.plan).hexdigest(), interrupted=False,
                      instance_id=leg.proposal["instance_id"], protected_unchanged=True,
                      destination_matched=True, moved_object_ids=after["facts"]["moved_object_ids"],
                      released=True, hand_clear=True, stable=True, upright=True)
        return dict(review=review, raw=leg.raw, raw_plan=leg.plan)

    def open_session(checkpoint=None):
        leg.evidence = StoryEvidence("run", "task", folder=leg.folder, frame_source=frame, review_source=review,
                                     cup_source=cup, effect_source=effect, clock=lambda: ("steady", leg.stamp + leg.lag))
        ports = dict(leg.evidence.ports(), catalog=compare_catalog(RELEASE, WHOLE_BODY, WHOLE_BODY["shelve_bowl"][3]),
                     stations=stations)
        registry = wire.registry(tmp_path / "ledger", ports, active_controllers=list,
                                 dexhand_execute=True, lease=lease)
        leg.config = dict(run_id="run", task_id="task", number="02",
                          client=client_for(turns), limits=Limits(max_calls=11 if fault == "budget" else 24,
                                                                max_turns=25),
                          evidence=ports, registry_for=registry, action_names=[*WHOLE_BODY, "dexhand_grasp"])
        leg.host = connect_story(instructions()["02"], checkpoint=checkpoint, **leg.config)

    def one(name, **args):
        turns.append((name, args))
        leg.host.run(1)
        result = next(e["result"] for e in reversed(leg.host.audit) if e["event"] == "tool_result")
        assert result["status"] in ("ok", "waiting_approval", "blocked", "paused"), (name, result, leg.evidence.last_issue)
        return result.get("data")

    open_session()
    one("observe")
    assert one("review_story")["reason"] == "brown_table_layout_required"
    one("observe")
    advice = one("review_story")
    assert advice["decision"] == "review_action", advice
    one("bind_object", target_label="cup", attributes={"color": "blue"})
    one("decompose", goals=[dict(id="goal", goal="review the current room")])
    one("bind_skills", steps=[dict(id="step1", goal="goal", skill=advice["next_skill"], args=advice["bindings"])])
    assert one("review_step", action_step="step1")["decision"] == "review_plan"
    one(advice["next_skill"], step_id="step1", **advice["bindings"])
    if fault is None:
        assert leg.host.status == "waiting_approval"
    leg.reopen, leg.one = open_session, one
    return leg


def _approve(leg):
    leg.host.approve(leg.host.pending["approval_id"], True, operator="fixture")


def _reply(leg):
    cid = leg.host.pending["call_id"]
    leg.proposal = next(e["proposal"] for e in reversed(leg.host.audit) if e.get("stage") == "review_used")
    status = "side_release_commanded"
    leg.raw = json.dumps(dict(status=status, attempts=[dict(status=status, check=dict(accepted=True))])).encode()
    leg.plan = json.dumps(dict(finish="right", shift=[0, -.08, 0],
                               object=dict(B=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]))).encode()
    data = dict(table_rows()[2]["action"]["control"], control_returned=True, clock_id="steady",
                proposal_sha256=digest(leg.proposal), result_sha256=sha256(leg.raw).hexdigest(),
                plan_sha256=sha256(leg.plan).hexdigest(), result=json.loads(leg.raw),
                request=dict(prompt="blue cup", place="right", distance_cm=8., execute=True, attempts=1))
    data["control_events"] = _events(cid, data)
    return dict(run_id="run", task_id="task", call_id=cid, scene_version=leg.host.pending["scene_version"],
                result=dict(status="ok", data=data))


def test_native_session_reconciles_original_call_before_synchronous_rgbd(leg, record_property):
    from agent_v1.orchestrator import CorrelationError

    _approve(leg)
    assert len(leg.wire.requests) == 1 and leg.wire.requests[0]["sent"] is False
    boundary = leg.wire.boundary(leg.host)
    assert boundary["kind"] == "handoff" and boundary["request"]["args"]["place"] == "right"
    assert boundary["request"]["observation_id"] == boundary["host"]["observation_id"]
    assert boundary["request"]["call_id"] == leg.host.pending["call_id"]
    record_property("closed_transport_02", json.dumps(boundary))
    assert leg.host.pending["kind"] == "unknown_outcome"
    leg.reopen(json.loads(json.dumps(leg.host.checkpoint())))
    progress = story_progress(leg.host)
    assert progress["query_original_only"] and not progress["resend"]
    assert progress["pending_call"] == boundary["host"]["call_id"]
    assert progress["unverified_attempts"][0]["call_id"] == progress["pending_call"]
    assert progress["last_preflight_call"] == progress["pending_call"]
    row = _reply(leg)
    key = ("run", "task", row["call_id"])
    with pytest.raises(CorrelationError):
        leg.evidence.deliver(leg.host, dict(row, result=dict(status="ok", data={})))
    assert leg.evidence.receipt_for(*key) is None and leg.lease.owner == key
    leg.reply = json.dumps(row, indent=2).encode()
    leg.evidence.deliver(leg.host, leg.reply)
    assert leg.seen_inside_deliver and leg.lease.owner is None
    assert leg.host.state["verified_actions"] == [row["call_id"]], leg.host.audit[-5:]
    assert len(leg.wire.requests) == 1
    assert leg.one("review_story")["reason"] == "refresh_table_after_verified_move"
    leg.reopen(json.loads(json.dumps(leg.host.checkpoint())))
    progress = story_progress(leg.host)
    assert progress["verified_steps"][0]["call_id"] == row["call_id"]
    assert progress["verified_steps"][0]["evidence"] == [progress["observation_id"]]
    assert not progress["unverified_attempts"]
    assert progress["reason"] == "observe_after_restart"
    assert leg.one("review_story")["reason"] == "observe_after_change"
    assert len(leg.wire.requests) == 1 and not leg.host.pending
    assert leg.reads and all(current == evaluated for current, evaluated in leg.reads)
    reopened = StoryEvidence("run", "task", folder=leg.folder)
    assert reopened.receipt_for(*key) == row
    assert reopened.receipt_for("wrong-run", *key[1:]) is None
    assert reopened.review_for(leg.host.state["observations"][-1])["facts"]["released"]
    plan, = leg.folder.glob("raw_plan-*.json")
    plan.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        reopened.review_for(leg.host.state["observations"][-1])
    (leg.folder / ("delivery-" + sha256(leg.reply).hexdigest() + ".json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        reopened.receipt_for(*key)


def test_original_cup_review_is_checked_again_after_reopening_before_delivery(leg):
    _approve(leg)
    checkpoint = leg.host.checkpoint()
    before = checkpoint["state"]["observations"][-1]
    path = leg.folder / ("cup-" + digest(["step1", before["observation_id"]]) + ".json")
    saved = json.loads(path.read_bytes())
    saved["review"]["empty"] = False
    path.write_text(json.dumps(saved), encoding="utf-8")
    leg.reopen(checkpoint)
    leg.reply = json.dumps(_reply(leg)).encode()
    leg.evidence.deliver(leg.host, leg.reply)
    verdict = next(e for e in reversed(leg.host.audit) if e["event"] == "verification")
    assert verdict["verdict"] == "uncertain" and verdict["reason"] == "changed_cup_preflight"
    assert story_progress(leg.host)["unverified_attempts"][0]["reason"] == "changed_cup_preflight"
    assert not leg.host.state["verified_actions"] and len(leg.wire.requests) == 1


@pytest.mark.parametrize("leg", ["budget"], indirect=True)
def test_last_decision_reports_missing_without_losing_verified_work(leg):
    _approve(leg)
    assert story_progress(leg.host)["reason"] == "query_original_call"
    row = _reply(leg)
    leg.reply = json.dumps(row).encode()
    leg.evidence.deliver(leg.host, leg.reply)
    remaining = leg.one("review_story")
    assert remaining["reason"] == "refresh_table_after_verified_move"
    assert {s["function"]["name"] for s in leg.host.tool_schemas()} == {"finish", "report_missing"}
    leg.one("report_missing", missing=remaining["reason"], needed_from="environment")
    leg.reopen(json.loads(json.dumps(leg.host.checkpoint())))
    progress = story_progress(leg.host)
    assert progress["decision"] == "pause" and progress["reason"] == "host_call_limit"
    assert progress["verified_calls"] == [row["call_id"]]
    assert progress["budget"]["planning_turns_remaining"] == 0
    assert progress["missing"] == ["refresh_table_after_verified_move"]
    assert progress["plan_version"] == 1 and len(leg.wire.requests) == 1
    assert not leg.host._can_finish()


@pytest.mark.parametrize("leg", ["new_reading"], indirect=True)
def test_restored_approval_cannot_reuse_the_preflight_or_switch_profiles(leg):
    from dataclasses import replace

    before = leg.host.checkpoint()
    progress = story_progress(leg.host)
    assert progress["reason"] == "approval"
    assert progress["last_preflight"]["observation_id"] == progress["observation_id"]
    assert next(e for e in reversed(leg.host.audit) if e.get("stage") == "step_review")[
        "proposal"]["measurement_ref"] == "new-measurement"
    for change, error in ((dict(task_id="other"), "different_story_session"),
                          (dict(action_names=["dexhand_grasp"]), "changed_story_registry"),
                          (dict(evidence=dict(leg.config["evidence"], stations={})), "changed_story_registry"),
                          (dict(evidence=dict(leg.config["evidence"], options_for=lambda: dict(party_size=2))),
                           "changed_story_registry"),
                          (dict(limits=replace(leg.config["limits"], max_calls=100)), "changed_session_limits")):
        with pytest.raises(ValueError, match=error):
            connect_story(instructions()["02"], checkpoint=before, **dict(leg.config, **change))
    leg.reopen(json.loads(json.dumps(before)))
    assert story_progress(leg.host)["reason"] == "observe_after_restart"
    _approve(leg)
    assert not leg.wire.requests and not leg.lease.owner
    assert leg.host.state["calls"][progress["pending_call"]]["status"] == "stale"


@pytest.mark.parametrize("fault", ["age", "review", "depth", "intervention"])
def test_changed_evidence_blocks_native_handoff(leg, fault):
    obs = leg.host.state["observations"][-1]
    if fault == "age":
        leg.lag = 250_000_001
    elif fault == "review":
        leg.sources[obs["after_call"]]["facts"]["path_clear"] = False
    elif fault == "depth":
        (leg.folder / ("depth-" + digest(obs["after_call"]) + ".png")).write_bytes(b"changed")
    else:
        leg.evidence.invalidate(leg.host, "operator changed scene")
        assert StoryEvidence("run", "task", folder=leg.folder).invalidated_seq() >= obs["seq"]
    _approve(leg)
    assert not leg.wire.requests and not leg.host.state["verified_actions"]


@pytest.mark.parametrize("leg", ["depth"], indirect=True)
def test_native_refresh_rechecks_the_current_operation_envelope(leg):
    readings = [source["operation_envelope"]["measurement"] for source in leg.sources.values()
                if "operation_envelope" in source]
    assert [r["depth_m"] for r in readings] == [.8, 2.]
    assert readings[0]["image_sha256"] != readings[1]["image_sha256"]
    assert leg.host.status != "waiting_approval"
    assert any(e["event"] == "action_blocked" for e in leg.host.audit)
    assert not leg.wire.requests and not leg.host.state["verified_actions"]


@pytest.mark.parametrize("leg", ["measurement"], indirect=True)
def test_preflight_cup_and_story_must_cite_the_same_measurement(leg):
    assert leg.host.status != "waiting_approval" and not leg.wire.requests
    block = next(e for e in reversed(leg.host.audit) if e["event"] == "action_blocked")
    assert block["error"] == "inconsistent_slot_review"


def test_original_pair_and_exposure_required_before_review(tmp_path):
    ctx = SimpleNamespace(run_id="run", task_id="task", call_id="obs", skill="observe",
                          observations=(), target=None, scene_version=0)
    packet = _packet(ctx, table_rows()[0], 1, 5)
    port = StoryEvidence("run", "task", folder=tmp_path, frame_source=lambda _: packet)
    original = packet["depth"]
    packet["depth"] = original[:-1]
    with pytest.raises(ValueError, match="invalid_paired_depth"):
        port.frame_for(ctx)
    index, = tmp_path.glob("refused-frame-*.json")
    saved = json.loads(index.read_bytes())
    assert (tmp_path / saved["depth"]).read_bytes() == original[:-1]
    packet["depth"] = original
    del packet["capture"]["clock_ref"]
    with pytest.raises(ValueError, match="calibrated_exposure_required"):
        port.frame_for(ctx)
    assert port.last_issue["reason"] == "calibrated_exposure_required"


@pytest.mark.parametrize("part,claim", [
    ("state", dict(frame_id=5000)), ("review", dict(timestamp_source="receive")),
    ("review", dict(depth_sha256="f"*64)), ("cup", dict(camera_session="old")),
])
def test_explicit_foreign_frame_claims_cannot_relabel_the_pair(tmp_path, part, claim):
    ctx = SimpleNamespace(run_id="run", task_id="task", call_id="obs", skill="observe",
                          observations=(), target=None, scene_version=0)
    row = table_rows()[1]
    packet = _packet(ctx, row, 1, 5)
    if part == "state":
        packet["state"].update(claim)
    data = dict(run_id="run", task_id="task", observation_call_id="obs", after_call_id=None,
                synthetic=False, objects={}, scene_version=1)
    _capture_result(data, packet["capture"], packet["jpeg"], None, None, None)
    obs = dict(subject="world", observation_id="world", seq=1, scene_version=1,
               after_call="obs", target_call_id=None, data=data)
    sample = _cup(obs, row)
    sample.update(claim)
    port = StoryEvidence("run", "task", folder=tmp_path, frame_source=lambda _: packet,
                         review_source=lambda _: dict(sample, facts=row["facts"]),
                         cup_source=lambda sid, _: ({}, dict(sample, step_id=sid)))
    port.frame_for(ctx)
    if part == "state":
        with pytest.raises(ValueError, match="conflicting_frame_reference"):
            port.inventory_for_frame(packet["jpeg"], data)
        return
    port.inventory_for_frame(packet["jpeg"], data)
    with pytest.raises(ValueError, match="conflicting_frame_reference"):
        if part == "review":
            port.review_for(obs)
        if part == "cup":
            port.cup_before("s", obs)


def test_exposure_uncertainty_bounds_apply_before_handoff_and_at_submission(tmp_path):
    ctx = SimpleNamespace(run_id="run", task_id="task", call_id="obs", skill="observe",
                          observations=(), target=None, scene_version=0)
    packet = _packet(ctx, table_rows()[0], 1, 50)
    meta = packet["capture"]

    def capture_data():
        data = dict(run_id="run", task_id="task", observation_call_id="obs", after_call_id=None,
                    synthetic=False, objects={}, scene_version=1)
        _capture_result(data, meta, packet["jpeg"], None, None, None)
        return data

    for bad in (-1, 51, True, 2.5):
        meta["exposure_error_ns"] = bad
        with pytest.raises(ValueError, match="invalid_exposure_interval"):
            capture_data()
    meta["exposure_error_ns"] = 10
    data = capture_data()
    assert data["exposure_error_ns"] == 10
    packet["inventory"]["exposure_error_ns"] = 10
    review = dict({k: data[k] for k in _FRAME}, observation_id="world", independent_of_executor=True,
                  review_ref="review", source_kind="visual_review", facts=dict(hands_clear=True))
    now = 60
    port = StoryEvidence("run", "task", folder=tmp_path, frame_source=lambda _: packet,
                         review_source=lambda _: review, clock=lambda: ("steady", now))
    port.frame_for(ctx)
    port.inventory_for_frame(packet["jpeg"], data)
    obs = dict(subject="world", observation_id="world", seq=1, scene_version=1,
               after_call="obs", target_call_id=None, data=data)
    ctx.scene_version, ctx.observations = 1, (obs,)
    now = 250_000_040
    assert port.still_current(ctx, obs)
    now += 1
    assert not port.still_current(ctx, obs)
    now = 55
    assert not port.still_current(ctx, obs)


def _record_view(port, i, history=()):
    ctx = SimpleNamespace(run_id="run", task_id="task", call_id=f"look-{i}", skill="observe",
                          observations=tuple(history), target=None, scene_version=i - 1)
    meta, image = port.frame_for(ctx)
    data = dict(run_id="run", task_id="task", observation_call_id=ctx.call_id, after_call_id=None,
                synthetic=False, objects={}, scene_version=i)
    _capture_result(data, meta, image, None, None, None)
    port.inventory_for_frame(image, data)
    data["inventory_scope"] = "frame"
    return dict(subject="world", observation_id=f"world-{i}", seq=i, scene_version=i,
                after_call=ctx.call_id, target_call_id=None, data=data)


def _independent_review(obs):
    return dict({key: obs["data"][key] for key in _FRAME}, observation_id=obs["observation_id"],
                independent_of_executor=True, review_ref=f'review-{obs["observation_id"]}',
                source_kind="visual_review", facts=dict(hands_clear=True))


def test_story_history_hashes_original_pairs_once_per_open(tmp_path, monkeypatch):
    original_read = Path.read_bytes
    reads = Counter()

    def count_reads(path):
        if path.parent == tmp_path and path.suffix in (".jpg", ".png"):
            reads[path.name] += 1
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", count_reads)
    port = StoryEvidence("run", "task", folder=tmp_path, review_source=_independent_review,
                         frame_source=lambda ctx: _packet(ctx, table_rows()[0], ctx.scene_version + 1,
                                                          ctx.scene_version + 1))
    history = []
    for i in range(1, 21):
        obs = _record_view(port, i, history)
        history.append(obs)
        port.review_for(obs)
        for past in history[:-1]:
            port.review_for(past)
    assert not reads  # The writer already validated and pinned each pair.
    reopened = StoryEvidence("run", "task", folder=tmp_path)
    for _ in range(3):
        for obs in history:
            assert reopened.review_for(obs)["facts"]["hands_clear"]
    assert len(reads) == 40 and set(reads.values()) == {1}
    old_depth = tmp_path / ("depth-" + digest(history[0]["after_call"]) + ".png")
    preserved = original_read(old_depth)
    old_depth.write_bytes(preserved[:-1] + bytes([preserved[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed_story_record"):
        reopened.review_for(history[0])
    with pytest.raises(ValueError, match="changed_original_frame"):
        StoryEvidence("run", "task", folder=tmp_path).review_for(history[0])


def test_reading_a_conflicting_link_does_not_make_it_an_accepted_review(tmp_path):
    port = StoryEvidence("run", "task", folder=tmp_path, review_source=_independent_review,
                         frame_source=lambda ctx: _packet(ctx, table_rows()[0], 1, 50),
                         clock=lambda: ("steady", 60))
    obs = _record_view(port, 1)
    key = digest(obs["after_call"])
    (tmp_path / f"review-link-{key}.json").write_bytes(b'{"observation_id":"other"}')
    with pytest.raises(ValueError, match="changed_or_replayed_story_record"):
        port.review_for(obs)
    ctx = SimpleNamespace(run_id="run", task_id="task", scene_version=1, observations=(obs,))
    assert not port.still_current(ctx, obs)


def test_slow_approval_needs_configured_skill_and_current_unchanged_evidence(tmp_path):
    stamp = monotonic_ns()
    fault = None
    clock_offset_ns = 0
    audited = []

    def unchanged_source(ctx, obs):
        row = dict(run_id="run", task_id="task", call_id=ctx.call_id, skill=ctx.skill, step_id=ctx.step_id,
                   scene_version=ctx.scene_version, observation_id=obs["observation_id"],
                   image_sha256=obs["data"]["image_sha256"], clock_id="steady", independent_of_executor=True,
                   source_kind="sensor_review", source_ref="recorded-monitor-read",
                   unchanged=fault != "changed", interval_ns=[stamp, monotonic_ns()])
        if fault == "old":
            row["interval_ns"][1] = stamp
        elif fault == "foreign-frame":
            row["image_sha256"] = "0" * 64
        elif fault == "intervened":
            port.invalidate(ctx, "scene changed between approval and handoff")
        return row

    policy = dict(max_age_ns=15_000_000_000, source_ref="controlled-non-pixel-policy")
    port = StoryEvidence("run", "task", folder=tmp_path, review_source=_independent_review,
                         frame_source=lambda ctx: _packet(ctx, table_rows()[0], 1, stamp),
                         clock=lambda: ("steady", monotonic_ns() + clock_offset_ns),
                         skill_freshness={"move_box": policy}, unchanged_source=unchanged_source)
    obs = _record_view(port, 1)
    port.review_for(obs)
    ctx = SimpleNamespace(run_id="run", task_id="task", call_id="approved-1", skill="move_box", step_id="step-1",
                          scene_version=1, observations=(obs,), state={"seq": 2},
                          emit=lambda stage, **details: audited.append((stage, details)))
    sleep(3)
    assert port.still_current(ctx, obs)
    assert audited[0][0] == "approval_scene_rechecked"
    assert audited[0][1]["policy_ref"] == policy["source_ref"]
    for skill in ("place_seat", "move_slot", "dexhand_grasp"):
        assert not port.still_current(SimpleNamespace(**(vars(ctx) | {"skill": skill})), obs)
    clock_offset_ns = policy["max_age_ns"]
    assert not port.still_current(ctx, obs)
    clock_offset_ns = 0
    def delayed_audit(*args, **kwargs):
        nonlocal clock_offset_ns
        clock_offset_ns = 300_000_000
    delayed = SimpleNamespace(**(vars(ctx) | {"emit": delayed_audit}))
    assert not port.still_current(delayed, obs)
    assert clock_offset_ns == 300_000_000
    clock_offset_ns = 0
    for fault in ("old", "foreign-frame", "changed", "intervened"):
        assert not port.still_current(ctx, obs)
    assert len(audited) == 1
    with pytest.raises(ValueError, match="invalid_skill_freshness"):
        StoryEvidence("run", "task", skill_freshness={"move_slot": policy},
                      clock=port.clock, unchanged_source=unchanged_source)


def test_coral_shelf_preserves_original_exposures_and_detects_changed_analysis(tmp_path):
    from scene_memory.topagent_shelf_review import shelf_step_verdict
    from test_topagent_shelf_review import _host_inputs, shelf_bundle

    bundle = shelf_bundle(tmp_path / "source")
    ctx, receipt = _host_inputs(bundle)
    control = receipt["result"]["data"]
    control["control_events"] = _events("action", control)
    prior, current = ctx.observations
    prior.update(after_call="initial", target_call_id=None)
    jpeg = _image(12)
    prior["data"].update(exposure_ns=500_000_000, image_sha256=sha256(jpeg).hexdigest())

    def frame(c):
        data = (current if c.target else prior)["data"]
        capture = dict(serial=data["source_id"], session=data["camera_session"],
                       frame_id=data["frame_id"], baseline_frame_id=data["frame_id"]-1,
                       device_timestamp_ms=data["device_timestamp_ms"], baseline_timestamp_ms=data["device_timestamp_ms"]-10,
                       sha256=data["image_sha256"], producer_age_s=.01, image_size=[640, 480],
                       clock_ref="timing-record", **{k: data[k] for k in (
                           "run_id", "task_id", "map_version", "observation_call_id", "after_call_id",
                           "clock_id", "timestamp_source", "exposure_ns")})
        return dict(capture=capture, jpeg=bundle.jpeg if c.target else jpeg)

    port = StoryEvidence("run", "task", folder=tmp_path / "evidence", frame_source=frame,
                         effect_source=lambda _: (bundle.effect, bundle.review_bytes))
    observe = SimpleNamespace(run_id="run", task_id="task", skill="observe", call_id="initial",
                              target=None, observations=(), scene_version=0)
    port.frame_for(observe)
    session = SimpleNamespace(run_id="run", task_id="task", deliver=lambda row: row["result"],
                              pending=dict(kind="external", call_id="action", scene_version=1))
    port.deliver(session, receipt)
    observe.target, observe.call_id, observe.observations, observe.scene_version = ctx.target, "look", [prior], 1
    port.frame_for(observe)
    result = shelf_step_verdict(ctx, receipt=receipt, **port.effect_for(ctx))
    assert result["conclusion"] == "success"
    bundle.review_bytes += b" "
    with pytest.raises(ValueError, match="changed"):
        port.effect_for(ctx)
