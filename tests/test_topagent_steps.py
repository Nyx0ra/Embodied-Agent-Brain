"""Real TopAgent control flow, scripted planner, generated camera and local record fixtures only."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
import pytest

pytestmark = pytest.mark.usefixtures("example_shelf_catalog")

from scene_memory.topagent_cycle import cycle_advice
from scene_memory.topagent_skills import DOCUMENTED, SHELF
from scene_memory.topagent_steps import reviewed_registry
from scene_memory.v6_log import digest
from scripts.check_619_topagent import client_for
from test_topagent_cup_step import cup_case, cup_preflight
from test_topagent_shelf_review import shelf_bundle


def _events(cid, data, *, navigation=False):
    if navigation:
        scope = dict(navigation_call_id=cid)
        at = {"StopMove": data["standstill_ns"] - 1, "BalanceStand": data["standstill_ns"]}
    else:
        scope = dict(call_id=cid)
        at = {"control_accepted": data["operation_start_ns"], "StopMove": data["standstill_ns"] - 1,
              "BalanceStand": data["standstill_ns"], "receiver_accepted": data["control_release_ns"]}
    return {k: dict(scope, kind=k, run_id="run", task_id="task", clock_id=data["clock_id"],
                    source_ref=f"{cid}-{k}", status="completed", at_ns=value) for k, value in at.items()}


def _image(index):
    stream = BytesIO()
    Image.new("RGB", (640, 480), (index*24 % 251, 42, 3)).save(stream, "JPEG")
    return stream.getvalue()


def _linked(review, row):
    data = row["data"]
    return dict(review, observation_id=row["observation_id"], evidence_ref=data["evidence_ref"],
                image_sha256=data["image_sha256"], clock_id=data["clock_id"], exposure_ns=data["exposure_ns"])


def _automatic_preflight():
    from agent_v1.orchestrator import AgentSession

    return hasattr(AgentSession, "_preflight")


def _before_scopes():
    return [None, None] if _automatic_preflight() else [None]


def drive_cycle(tmp_path, task="05", *, fault=None, color="white", native_mode=None):
    """Only the external providers are fixtures. No transport, models or actuation."""
    pytest.importorskip("agent_v1.integration")
    from agent_v1.tools import SkillSpec

    automatic = _automatic_preflight()
    if automatic:
        from scene_memory.topagent_session import start_reviewed as start
    else:
        from agent_v1.integration import start
    shelf = task == "05"
    calls, scopes, submitted, receipt, bundle = [], [], [], {}, {}
    skill = "shelve_bowl" if shelf else "dexhand_grasp" if native_mode else "move_slot"
    fields = dict(control_returned=True)
    if shelf:
        fields.update(task=SHELF, step=DOCUMENTED[SHELF])
    goal, evidence = cup_preflight(color)[-2:]
    if fault == "failed_lift":
        case = cup_case(color, status="returned_release_commanded", accepted=False)
    elif fault in ("grip", "grip_signal"):
        case = cup_case(color, status="waiting_grip_commanded")
    else:
        case = cup_case(color)
    args = dict(bowl_id="b", rack_id="r", layer=2) if shelf else dict(cup_id=f"{color}-2", src=0, dst=1)
    if native_mode and not shelf:
        from scene_memory.topagent_native_slot import project_slot_args

        args = project_slot_args(args, evidence["offset_m"])
    catalog = {SHELF: dict(configured=True, instruction_matches=True,
                           release_step=40000, simulation_tools=["shelve_bowl"])}

    def handoff(args, ctx):
        calls.append(ctx.call_id)
        if fault == "lost_ack":
            raise TimeoutError
        if native_mode != "pending":
            return dict(status="pending", data={})
        # Only simulate the workstation taking the lease. No selector,
        # subprocess, transport or command construction runs in this handler.
        scope = dict(run_id=ctx.run_id, task_id=ctx.task_id, call_id=ctx.call_id, scene_version=ctx.scene_version)
        if shelf:
            prepared = dict(task=SHELF, step=DOCUMENTED[SHELF], artifact_id="fixture-selection")
        else:
            latest = ctx.observations[-1]
            geometry = placement_for(dict(scope, skill=ctx.skill, step_id=ctx.step_id, args=args,
                                          observation_id=latest["observation_id"]))
            fixture_preview = dict(scope, **args, distance_cm=geometry["distance_cm"],
                                   color=color, noun="cup", target_text=f"{color} cup", preview_only=False)
            prepared = dict(preview=fixture_preview)
        lease.claim((ctx.run_id, ctx.task_id, ctx.call_id))
        return dict(status="pending", data=dict(handoff=prepared, control_returned=False))

    def frame(ctx):
        i = len(scopes) + 1
        scopes.append(ctx.target["call_id"] if ctx.target else None)
        after = ctx.target is not None
        first_after = after and scopes.count(ctx.target["call_id"]) == 1
        if shelf and first_after and fault != "replay":
            jpeg = result.jpeg
        else:
            jpeg = _image(1 if after and fault == "replay" else i)
        exposure = (100_000_000 + (i - 1) * 50_000_000 if not calls else
                    result.exposure_ns if shelf and first_after else i * 4_000_000_000)
        meta = dict(serial="device", session="cam-A", frame_id=i*10, baseline_frame_id=i*10-1,
                    device_timestamp_ms=i*100, baseline_timestamp_ms=i*100-20, producer_age_s=.02,
                    image_size=[640, 480], sha256=sha256(jpeg).hexdigest(), map_version="map-A",
                    run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                    clock_id="fixture-clock" if shelf else "shared-clock", timestamp_source="exposure",
                    exposure_ns=exposure)
        if fault == "refresh_failed" and i == 2:
            meta.pop("exposure_ns")
        if after:
            meta["after_call_id"] = ctx.target["call_id"]
            if fault == "early":
                meta["exposure_ns"] = 110_000_000
        return meta, jpeg

    def inventory(jpeg, data):
        held = None
        link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")}
        relation = dict(link, source_kind="visual_review", synthetic=False, receipt_sha256="a"*64)
        if shelf:
            objects = {"b": dict(noun="bowl", color="pink"), "r": dict(noun="rack"), "t": dict(noun="table")}
            relation.update(support=[dict(object_id="b", table_id="t", direct=True, contact_visible=True)],
                            layers=[dict(rack_id="r", layer=2, boundaries_visible=True, fully_visible=True,
                                         occupancy="free")])
            if calls and not data["after_call_id"]:
                objects = {"box": dict(noun="box"), "mat": dict(noun="mat")}
                relation.update(support=[], layers=[])
        else:
            source = case["ctx"].observations[int(bool(calls))]
            objects = deepcopy(source["data"]["objects"])
            if calls and not data["after_call_id"]:
                objects = {oid.replace("-3", "-4"): item for oid, item in objects.items()}
            objects["brown-table"].update(color="brown")
            if fault == "grip" and data["after_call_id"]:
                held = case["review"]["object_id"]
                objects[held].pop("on")
            relation.update(support=[dict(object_id=oid, table_id="brown-table", direct=True, contact_visible=True)
                                     for oid in objects if oid != "brown-table" and oid != held])
        return dict(data, objects=objects, robot_station="brown", held=held,
                    receipt_sha256="a"*64, relation_evidence=relation)

    def pre(_, row):
        return goal, dict(_linked(evidence, row), interior_visible=fault != "hidden_interior",
                          identity_method="independent_review", identity_ref="physical:cup",
                          review_ref=f"track:{row['observation_id']}")

    def effect(ctx):
        if fault == "no_review":
            return {} if shelf else dict(raw=case["raw"], raw_plan=case["raw_plan"])
        if shelf:
            return bundle
        review = _linked(case["review"], ctx.observations[-1])
        review.update(after_call_id=calls[0], protected_unchanged=fault != "protected", grip_visible=fault == "grip",
                      proposal_sha256=receipt["result"]["data"]["proposal_sha256"])
        return dict(review=review, raw=case["raw"], raw_plan=case["raw_plan"])

    native = {}
    if native_mode:
        from agent_v1.external import ControllerLease, build_registry
        from scene_memory.topagent_native_slot import native_slot_placement

        lease = ControllerLease()
        placement_for = native_slot_placement(lambda: host)
        original_registry = build_registry(provider=None, observe=lambda *_: None, verify_effect=lambda *_: None,
                                           still_current=lambda *_: True, active_controllers=lambda: [],
                                           submit=submitted.append, placement_for=placement_for, lease=lease)
        action = original_registry.get(skill)
        if native_mode == "pending":
            action = replace(action, handler=handoff)
            original_registry.register(action, replace=True)
        native["native_registry"] = original_registry
    else:
        props = {k: dict(type="string", maxLength=48) if k.endswith("_id")
                 else dict(type="integer", minimum=0, maximum=2) for k in args}
        action = SkillSpec(skill, "Test fixture only", dict(type="object", properties=props, required=list(props),
                           additionalProperties=False), handoff, requires_approval=True,
                           meta=dict(provider="external", return_fields=fields))
    registry = reviewed_registry(action=action, session_for=lambda: host, frame_for=frame,
                                 inventory_for_frame=inventory, receipt_for=lambda *key: receipt,
                                 effect_for=effect, still_current=lambda *_: fault != "expired", catalog=catalog,
                                 cup_before=pre, **native)
    turns = deque([("observe", {}), ("decompose", dict(goals=[dict(id="g", goal="test one step")]))])
    if shelf:
        turns.extend([("bind_object", dict(target_label="bowl", attributes=dict(color="pink"))),
                      ("bind_object", dict(target_label="rack"))])
    else:
        turns.append(("bind_object", dict(target_label="cup", attributes=dict(color=color))))
    turns.append(("bind_skills", dict(steps=[dict(id="s", goal="g", skill=skill, args=args)])))
    if fault != "skipped_review":
        turns.append(("review_step", dict(action_step="s")))
    if fault == "refresh_failed" and not automatic:
        turns.append(("observe", {}))
    host = start("Controlled host fixture", registry=registry, client=client_for(turns),
                 scene_version=0, run_id="run", task_id="task")
    host.run(len(turns))
    assert host.view()["eligible"] == ["s"], host.audit[-5:]
    turns.append((skill, dict(step_id="s", **args)))
    started = host.run(1)
    if automatic and fault in ("skipped_review", "hidden_interior", "refresh_failed"):
        assert host.pending is None and not calls, host.audit[-8:]
        blocked = next(e for e in reversed(host.audit) if e["event"] == "action_blocked")
        reason = ("The pre-action observation failed" if fault == "refresh_failed" else
                  "review_step_before_action")
        assert blocked["error"] == reason and blocked["step_id"] == "s", host.audit[-8:]
        assert not any(c["role"] == "action" for c in host.state["calls"].values())
        return host, cycle_advice(host, "s"), calls, scopes
    assert started["status"] == "waiting_approval" and not calls, host.audit[-8:]
    if automatic:
        initial, fresh = host.state["observations"]
        assert initial["data"]["image_sha256"] != fresh["data"]["image_sha256"]
        approval_call = host.state["calls"][host.pending["call_id"]]
        assert approval_call["preflight"]["observation_id"] == fresh["observation_id"]
        binding_ids = approval_call["preflight"]["bindings"].values()
        assert binding_ids and all(host.state["calls"][cid]["bound_observation"] == fresh["observation_id"]
                                   for cid in binding_ids)
        preflight, = [c for c in host.state["calls"].values() if c.get("host") == "final_step_review"]
        assert preflight["status"] == "ok"
    if fault == "changed_before_approval":
        if shelf:
            catalog[SHELF]["configured"] = False
        else:
            evidence["path_clear"] = False
    host.approve(host.pending["approval_id"], True, operator="fixture")
    assert not submitted
    if native_mode == "preview":
        return host, cycle_advice(host, "s"), calls, scopes
    rejected = ("skipped_review", "expired", "hidden_interior", "refresh_failed", "changed_before_approval")
    if fault in rejected:
        assert not calls and host.state["steps"][0].get("not_sent") is True
    else:
        assert len(calls) == 1, host.audit[-10:]
    if fault in ("lost_ack", "awaiting", *rejected):
        if host.pending:
            host.run(1)
        return host, cycle_advice(host, "s"), calls, scopes
    assert host.status == "waiting_external"
    if shelf:
        result = shelf_bundle(tmp_path, call_id=calls[0], fault=fault)
        control = dict(fields, **result.control)
        bundle.update(effect=result.effect, review_bytes=result.review_bytes)
    else:
        proposal = next(e["proposal"] for e in host.audit if e.get("stage") == "review_used")
        control = dict(case["receipt"]["result"]["data"], proposal_sha256=digest(proposal))
    control["control_events"] = _events(calls[0], control)
    if fault in control["control_events"]:
        control["control_events"].pop(fault)
    if fault == "late_handoff":
        control["control_events"]["receiver_accepted"]["at_ns"] = result.exposure_ns - 1
    action_call = host.state["calls"][calls[0]]
    if native_mode == "pending":
        if shelf:
            control["artifact_id"] = "fixture-selection"
        else:
            preview = action_call["handoff"]["preview"]
            # Original request/result metadata for the return validator only.
            control.update(request=dict(prompt=preview["target_text"], place=preview["place"],
                                        distance_cm=preview["distance_cm"], execute=True, attempts=1),
                           result=json.loads(case["raw"]))
    receipt.update(run_id="run", task_id="task", call_id=calls[0], scene_version=action_call["scene_version"],
                   result=dict(status="ok", data=control))
    original = deepcopy(receipt)
    if native_mode == "pending":
        from agent_v1.orchestrator import CorrelationError

        key = ("run", "task", calls[0])
        wrong = deepcopy(original)
        if shelf:
            wrong["result"]["data"]["artifact_id"] = "different-selection"
        else:
            wrong["result"]["data"]["request"]["prompt"] = "pink bowl"
        with pytest.raises(CorrelationError, match="matching native result"):
            host.deliver(wrong)
        assert lease.owner == key and host.pending["call_id"] == calls[0]
        assert scopes == _before_scopes() and not host.state["verified_actions"]
    if fault == "modified":
        control["standstill_ns"] += 1
    if fault == "foreign":
        receipt["call_id"] = "unrelated"
    assert not host.state["verified_actions"]
    delivered = host.deliver(original)
    if native_mode == "pending":
        assert lease.owner is None and not submitted
        assert delivered["data"]["native_return_sha256"] == digest(dict(envelope=original, step_id="s", skill=skill))
        assert delivered["data"]["control_returned"] is True
        if shelf:
            assert delivered["data"]["artifact_id"] == "fixture-selection"
        else:
            assert delivered["data"]["outcome"] == "side_release_commanded"
            assert delivered["data"]["physical_success_proven"] is False
            assert "request" not in delivered["data"] and "result" not in delivered["data"]
    if automatic:
        post, = [c for c in host.state["calls"].values() if c.get("host") == "postaction"]
        assert post["target_call_id"] == calls[0]
        attempted_verify = [c for c in host.state["calls"].values() if c.get("host") == "postaction_verify"]
        if post["status"] == "ok":
            verified, = attempted_verify
            assert verified["target_call_id"] == calls[0]
        else:
            assert not attempted_verify and delivered["verification"]["verdict"] == "observation_failed"
            refused = next(row["result"] for row in host.trace.rows
                           if row["event"] == "skill_output" and row["call_id"] == post["call_id"])
            reason = {
                "modified": "original_return_not_matched", "foreign": "original_return_not_matched",
                "early": "post_settle_exposure_required", "replay": "invalid_post_action_camera_evidence",
                "control_accepted": "control_acceptance_required", "receiver_accepted": "receiver_acceptance_required",
                "StopMove": "stop_move_and_balance_stand_required", "BalanceStand": "stop_move_and_balance_stand_required",
            }
            assert refused == dict(status="rejected", data=dict(reason=reason[fault]))
        advice = cycle_advice(host, "s", receipt_for=lambda *key: receipt)
    else:
        turns.extend([("observe", {}), ("verify_effect", dict(step_id="s")),
                      ("review_step", dict(action_step="s"))])
        host.run(len(turns))
        e = next(e for e in reversed(host.audit) if e["event"] == "tool_result")
        assert e["result"].get("skill") == "review_step" and e["result"]["status"] == "ok", host.audit[-1]
        advice = e["result"]["data"]
    # A stand-in client consumes the real result. It cannot choose an action.
    if advice["decision"] in ("observe_next", "observe_effect") and fault not in ("modified", "foreign", "early", "replay"):
        turns.append(("observe", {}))
        host.run(1)
    return host, advice, calls, scopes


def test_native_dexhand_preview_never_submits_an_action(tmp_path):
    pytest.importorskip("agent_v1.integration")
    if not _automatic_preflight():
        pytest.skip("Native 619 DexHand requires the TopAgent v1.2.5 registry")
    host, report, calls, scopes = drive_cycle(tmp_path, "02", native_mode="preview")
    assert report["decision"] == "replan_unsent" and calls == [] and scopes == _before_scopes()
    assert not host.state["verified_actions"]
    action = host.state["calls"][report["call_id"]]
    assert action["skill"] == "dexhand_grasp" and action["native_return"] is True
    assert action["approved_by"] == "fixture" and action["attempted"] is False
    preview, = [row for row in host.audit if row.get("stage") == "grasp_preview"]
    assert preview["call_id"] == action["call_id"] and preview["sent"] is False
    assert preview["argv"][2] == "white cup"
    assert preview["argv"][5:] == ["--place", "right", "--distance-cm", "12.0"]


@pytest.mark.parametrize("task,color", [("05", None), ("02", "blue"), ("02", "white")])
def test_native_verified_moves_forward_only_one_step(tmp_path, task, color):
    host, report, calls, scopes = drive_cycle(tmp_path, task, color=color or "white")
    assert report["decision"] == "observe_next", report
    assert scopes == [*_before_scopes(), calls[0], None]
    assert host.state["verified_actions"] == calls and len(calls) == 1
    assert report["before"]["observation_call_id"] != report["after"]["observation_call_id"]
    assert report["after"]["after_call_id"] == calls[0]
    if task == "02":
        assert report["confirmed_slots"][1]["instance_id"] == color + "-physical"
    outcome = cycle_advice(host, "s")
    assert outcome["decision"] == "review_new_inventory"
    assert outcome["next_observation"]["image_sha256"] != report["after"]["image_sha256"]
    after_wait = cycle_advice(host, "s", invalidated_seq=host.state["seq"])
    assert after_wait["decision"] == "observe_next" and after_wait["verified_calls"] == calls


@pytest.mark.parametrize("task,fault", [("05", "wrong_level"), ("05", "slide"), ("02", "protected")])
def test_native_explicit_failure_stops_progress(tmp_path, task, fault):
    host, report, calls, scopes = drive_cycle(tmp_path, task, fault=fault)
    assert report["decision"] == "report_failure" and report["verification"] == "failure", report
    assert not host.state["verified_actions"] and scopes == [*_before_scopes(), calls[0]]


@pytest.mark.parametrize("task", ["02", "05"])
@pytest.mark.parametrize("fault", ["lost_ack", "awaiting", "modified", "foreign", "early", "replay",
                                   "skipped_review", "expired", "no_review", "refresh_failed",
                                   "changed_before_approval"])
def test_native_progress_never_inferred(tmp_path, task, fault):
    host, report, calls, scopes = drive_cycle(tmp_path, task, fault=fault)
    assert not host.state["verified_actions"]
    if fault in ("awaiting", "lost_ack"):
        assert report["decision"] == "query_original_call" and report["resend"] is False
        assert calls == [report["pending"]["call_id"]]
    elif fault in ("modified", "foreign"):
        assert report["decision"] == "check_control_records" and report["resend"] is False
        assert len(calls) == 1
    elif fault in ("skipped_review", "expired", "refresh_failed", "changed_before_approval"):
        expected = {"skipped_review": "bindings_current", "refresh_failed": "observe"}
        decision = expected.get(fault, "replan_unsent") if _automatic_preflight() else "replan_unsent"
        assert report["decision"] == decision and not calls
    else:
        assert report["decision"] == "observe_effect" and len(calls) == 1
        if fault == "no_review":
            assert scopes == [*_before_scopes(), calls[0], calls[0]]
            assert cycle_advice(host, "s")["decision"] == "verify_effect"


def test_missing_interior_vetoes_prepared_02(tmp_path):
    host, report, calls, _ = drive_cycle(tmp_path, "02", fault="hidden_interior")
    decision = "bindings_current" if _automatic_preflight() else "replan_unsent"
    assert report["decision"] == decision and not calls


@pytest.mark.parametrize("task", ["05", "02"])
@pytest.mark.parametrize("native_mode", [None, "pending"], ids=["ordinary-return", "native-return"])
def test_matched_trace(tmp_path, task, native_mode, record_property):
    """The same bindings, request, control timeline and frame with or without independent review."""
    pytest.importorskip("agent_v1.integration")
    if native_mode and not _automatic_preflight():
        pytest.skip("Native 619 returns require the TopAgent v1.2.5 registry")

    traces = []
    for fault in (None, "no_review"):
        host, report, calls, scopes = drive_cycle(tmp_path / str(fault), task, fault=fault, native_mode=native_mode)
        verified = host.state["verified_actions"]
        last_obs = host.state["observations"][-1]
        assert last_obs["target_call_id"] == scopes[-1] == (calls[0] if fault else None)
        assert verified == ([] if fault else calls)
        if fault:
            missing = ("missing_independent_shelf_review" if task == "05" else
                       "release_commanded_needs_independent_review")
            assert report["verification"] == "uncertain" and report["reason"] == missing
        else:
            assert report["verification"] == "success"
        pre = next(e for e in host.audit if e.get("stage") == "review_used" and e["call_id"] == calls[0])
        action = host.state["calls"][calls[0]]
        native_return = action.get("native_return", False)
        assert native_return is bool(native_mode)
        accepted = next(e["result"]["data"] for e in host.audit if e["event"] == "receipt" and e["call_id"] == calls[0])
        traces.append(dict(source="controlled_external_fixtures", real_robot_action=False,
                           real_physical_result="unverified", native_host=True, scripted_planner=True,
                           native_return=native_return, native_return_sha256=accepted.get("native_return_sha256"),
                           missing="independent_review" if fault else None, preflight=pre["proposal"],
                           step_result=report, actual_next=dict(skill="observe", call_id=last_obs["after_call"],
                               observation_id=last_obs["observation_id"], after_call_id=last_obs["target_call_id"],
                               objects=list(last_obs["data"]["objects"])),
                           verified_in_test_only=verified))
    a, b = (t["step_result"] for t in traces)
    for key in ("run_id", "task_id", "step_id", "call_id", "args", "before", "after", "reported_control"):
        assert a[key] == b[key], key
    assert (a["decision"], b["decision"]) == ("observe_next", "observe_effect")
    property_name = "controlled_native_return_cycle_" if native_mode else "controlled_cycle_"
    record_property(property_name + task, json.dumps(traces, ensure_ascii=False))


@pytest.mark.parametrize("fault", ["control_accepted", "receiver_accepted", "StopMove", "BalanceStand"])
def test_omitted_controller_stage_cannot_be_repaired_by_a_jpeg(tmp_path, fault):
    host, report, calls, scopes = drive_cycle(tmp_path, fault=fault)
    assert report["decision"] == "check_control_records" and fault not in report["control_sources"]
    assert not host.state["verified_actions"] and len(calls) == 1 and scopes == _before_scopes()


def test_control_must_be_returned_before_entire_terminal_window(tmp_path):
    host, advice, calls, _ = drive_cycle(tmp_path, "05", fault="late_handoff")
    assert len(calls) == 1 and not host.state["verified_actions"]
    assert advice["reason"] == "post_handoff_exposure_required"


@pytest.mark.parametrize("fault,reason,confirmed", [
    ("grip", "grip_observed_only", True),
    ("grip_signal", "grip_commanded_only", False),
    ("failed_lift", "trial_lift_failed", False),
])
def test_native_cup_partial_result_does_not_advance_or_resend(tmp_path, fault, reason, confirmed):
    from scene_memory.topagent_story import review_story

    host, advice, calls, scopes = drive_cycle(tmp_path, "02", fault=fault)
    assert advice["decision"] == "report_partial" and advice["confirmed_hold"] is confirmed
    assert advice["reason"] == reason and not host.state["verified_actions"]
    assert scopes == [*_before_scopes(), calls[0]] and len(calls) == 1
    report = review_story(host, "02", review_for=None, receipt_for=None)
    assert report["decision"] == "report" and report["reason"] == reason and not report["resend"]
