"""Drive the real shelf provider with offline fixtures and verify its original resources."""

import asyncio
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest
from primitive_vla.contracts import Domain, Record
from primitive_vla.memory import Memory

from scene_memory.shelf_placement import ShelfBowlEffect
from scene_memory.topagent_shelf_review import shelf_step_verdict
from scene_memory.topagent_skills import SHELF
from test_household_placement_review import CHAIN
from test_shelf_placement import detect, image


def shelf_bundle(tmp_path, *, run_id="run", task_id="task", call_id="action", bowl_id="b", rack_id="r",
                 map_version="map-A", fault=None, offset_ns=0, clock="fixture-clock", profile=None):
    """An actual ShelfBowlEffect result, using generated images and no camera or executor."""
    memory = Memory(tmp_path)
    chain = replace(CHAIN, item_id=bowl_id, zone_id=rack_id, scene_version=map_version)
    camera_session = "cam-A"
    control = dict(clock_id=clock, operation_start_ns=1_000_000_000, execution_ended_ns=2_000_000_000,
                   control_release_ns=2_150_000_000, standstill_ns=2_100_000_000, stop_record_id="stop")
    for key in ("operation_start_ns", "execution_ended_ns", "control_release_ns", "standstill_ns"):
        control[key] += offset_ns
    memory.write(Record(run_id, task_id, chain.operation_tool, Domain.EXECUTION, "tool_started", "running",
                        {"task_execution": {"household": chain.configuration_id}}, call_id=call_id))
    journal_control = dict(control, status="completed", provider_dispatched=True, control_ended=True,
                           stop_confirmed=True, control_released=True, source_ref="fixture-controller",
                           camera_session=camera_session)
    end = memory.write(Record(run_id, task_id, chain.operation_tool, Domain.EXECUTION, "tool_finished", "completed",
                              {"result": {"payload": journal_control}}, call_id=call_id))
    control["end_record_id"] = end.id

    def scaled(box):
        return [round(value * factor) for value, factor in zip(box, (640/180, 4, 640/180, 4))]

    view = dict(level=2, level_basis="fixture from bottom", scene_version=map_version,
                width=640, height=480, bbox_xyxy=scaled([25, 42, 146, 87]), zone_id=rack_id,
                camera_session=camera_session, source_ref="fixture-view")
    if profile:
        view.update(level_basis=profile["level_basis"], layer_count=profile["layer_count"])
    times = [1_500_000_000, 2_250_000_000, 2_750_000_000, 3_250_000_000]
    if fault == "first_gap":
        times[1:] = [value + 1_000_000_000 for value in times[1:]]
    if fault == "short":
        times[-1] -= 50_000_000
    if fault == "sparse":
        times[-1] += 400_000_000
    times = [value + offset_ns for value in times]
    images = []

    def read_review(scope):
        frames = []
        for i, exposure_ns in enumerate(times):
            x = 105 if i == 3 and fault == "slide" else 53
            y = 16 if i == 0 or fault == "wrong_level" else 52
            box = [x, y, x + 24, y + 17]
            with Image.open(BytesIO(image(box, 40*i, None))) as png:
                frame = BytesIO()
                png.resize((640, 480), Image.Resampling.NEAREST).save(frame, "JPEG", quality=97, subsampling=0)
            jpeg = frame.getvalue()
            images.append(jpeg)
            ref = memory.put_resource(jpeg, "image/jpeg")
            held = i == 0 or fault == "held"
            left = [x-4, y, x+6, y+11] if held else [2, 40, 14, 70]
            frames.append(dict(scope=scope, role="grasp" if i == 0 else "terminal", clock_id=clock,
                               timestamp_source="exposure", camera_session=camera_session, exposure_ns=exposure_ns,
                               resource_id=ref.id, image_sha256=sha256(jpeg).hexdigest(), target_xyxy=scaled(box),
                               grasp="held" if held else "clear", visible=not (fault == "covered" and i == 2),
                               identity_verified=not (fault == "identity" and i == 2),
                               hands=dict(left=scaled(left), right=scaled([160, 40, 175, 62])),
                               support_visible=not held, supported_on_level=1 if fault == "wrong_level" else 2))
        packet = dict(scope=scope, clock_id=clock, view_sha256=provider.view_sha256, reviewed_ns=times[-1] + 1,
                      independent_of_executor=True, reviewer="fixture-reviewer", source_ref="fixture-video",
                      frames=frames)
        return memory.put_resource(json.dumps(packet).encode(), "application/json").id

    def detector(jpeg):
        # The offline color detector sees only pixels, not the annotation or expected layer.
        result = detect(jpeg)
        return dict(result, width=640, height=480, profile_id="fixture-color-detector")

    provider = ShelfBowlEffect(chain, memory, view=view, detect=detector, read_review=read_review)
    identity = dict(execution_call_id=call_id, robot_id="g1", item_id=bowl_id, zone_id=rack_id,
                    skill_version=chain.skill_version, scene_version=map_version)
    ctx = SimpleNamespace(session_id=run_id, task_id=task_id, robot_id="g1")
    effect = asyncio.run(provider.execute(identity, ctx))
    raw = memory.read_resource(effect.payload["review_resource_id"])
    return SimpleNamespace(effect=effect, review_bytes=raw, jpeg=images[-1], exposure_ns=times[-1],
                           camera_session=camera_session, control=control)


def _host_inputs(bundle):
    fields = dict(task=SHELF, step=40000, control_returned=True)
    action = dict(role="action", skill="shelve_bowl", status="ok", step_id="s1", seq=3, settled_seq=4,
                  scene_version=1, call_id="action", return_fields=fields,
                  args=dict(bowl_id="b", rack_id="r", layer=2))
    receipt = dict(run_id="run", task_id="task", call_id="action", scene_version=1,
                   result=dict(status="ok", data=dict(fields, **bundle.control)))
    cam = bundle.camera_session
    data = dict(run_id="run", task_id="task", after_call_id="action", observation_call_id="look",
                scene_version=2, map_version="map-A", source_kind="coral", synthetic=False,
                source_id="device", evidence_ref=f"coral:device:{cam}:41", image_sha256=sha256(bundle.jpeg).hexdigest(),
                camera_session=cam, frame_id=41, device_timestamp_ms=3400.0,
                clock_id=bundle.control["clock_id"], exposure_ns=bundle.exposure_ns, timestamp_source="exposure")
    obs = dict(subject="world", observation_id="world2", target_call_id="action", after_call="look",
               seq=7, scene_version=2, data=data)
    prior = dict(subject="world", observation_id="world1", scene_version=1, seq=2,
                 data=dict(data, scene_version=1, evidence_ref=f"coral:device:{cam}:20", image_sha256="e" * 64,
                           observation_call_id="initial", after_call_id=None, frame_id=20, device_timestamp_ms=1200))
    ctx = SimpleNamespace(run_id="run", task_id="task", step_id="s1", call_id="verify", skill="verify_effect",
                          scene_version=2, target=action, observations=(prior, obs))
    return ctx, receipt


@pytest.mark.parametrize(("fault", "conclusion", "reason"), [
    (None, "success", "independent_fixed_view_shelf_review"),
    ("wrong_level", "failure", "bowl_on_wrong_shelf_layer"),
    ("slide", "failure", "bowl_not_stable"),
    ("held", "failure", "bowl_still_grasped"),
    ("covered", "uncertain", "bowl_not_visible_in_terminal_window"),
    ("identity", "uncertain", "terminal_bowl_identity_unresolved"),
    ("first_gap", "uncertain", "first_terminal_exposure_too_late"),
    ("short", "uncertain", "insufficient_continuous_terminal_exposures"),
    ("sparse", "uncertain", "insufficient_continuous_terminal_exposures"),
])
def test_verdict_from_real_provider(tmp_path, fault, conclusion, reason):
    bundle = shelf_bundle(tmp_path, fault=fault)
    ctx, receipt = _host_inputs(bundle)
    result = shelf_step_verdict(ctx, receipt=receipt, effect=bundle.effect, review_bytes=bundle.review_bytes)
    assert result == dict(status="ok", conclusion=conclusion, reason=reason,
                          evidence=[] if conclusion == "uncertain" else ["world2"])


@pytest.fixture
def same_call(tmp_path):
    bundle = shelf_bundle(tmp_path)
    ctx, receipt = _host_inputs(bundle)
    return ctx, receipt, bundle


@pytest.mark.parametrize(("where", "key", "value", "reason"), [
    ("receipt", "stop_record_id", "other", "review_control_record_conflict"),
    ("receipt", "end_record_id", "other", "review_control_record_conflict"),
    ("receipt", "end_record_id", None, "execution_or_stop_record_required"),
    ("receipt", "operation_start_ns", 1_600_000_000, "grasp_exposure_outside_execution"),
    ("receipt", "execution_ended_ns", 1_500_000_000, "grasp_exposure_outside_execution"),
    ("receipt", "control_release_ns", 2_250_000_000, "post_settle_exposure_required"),
    ("receipt", "standstill_ns", 2_300_000_000, "post_settle_exposure_required"),
    ("receipt", "execution_ended_ns", 2_160_000_000, "control_order_conflict"),
    ("observation", "exposure_ns", 3_250_000_001, "terminal_observation_exposure_conflict"),
    ("observation", "exposure_ns", None, "linked_exposure_required"),
    ("observation", "timestamp_source", "receipt", "linked_exposure_required"),
    ("observation", "clock_id", "different-timing-basis", "linked_exposure_required"),
    ("observation", "after_call_id", "another-action", "fresh_post_action_observation_required"),
    ("observation", "image_sha256", "a" * 64, "unlinked_independent_shelf_review"),
])
def test_foreign_control_timing_or_frame_stays_unresolved(same_call, where, key, value, reason):
    ctx, receipt, bundle = same_call
    data = receipt["result"]["data"] if where == "receipt" else ctx.observations[-1]["data"]
    data[key] = value
    result = shelf_step_verdict(ctx, receipt=receipt, effect=bundle.effect, review_bytes=bundle.review_bytes)
    assert result == dict(status="ok", conclusion="uncertain", reason=reason, evidence=[])


def test_absent_or_changed_originals_stay_unresolved(same_call):
    ctx, receipt, bundle = same_call
    receipt["result"]["data"]["verified"] = True
    assert shelf_step_verdict(ctx, effect=bundle.effect, review_bytes=bundle.review_bytes)["reason"] == (
        "missing_control_receipt")
    assert shelf_step_verdict(ctx, receipt=receipt)["reason"] == "missing_independent_shelf_review"
    assert shelf_step_verdict(ctx, receipt=receipt, effect=bundle.effect,
                              review_bytes=bundle.review_bytes + b" ")["reason"] == (
        "unlinked_independent_shelf_review")


def test_same_host_clock_is_not_enough_for_a_review_from_another_clock(same_call):
    ctx, receipt, bundle = same_call
    receipt["result"]["data"]["clock_id"] = ctx.observations[-1]["data"]["clock_id"] = "other-clock"
    result = shelf_step_verdict(ctx, receipt=receipt, effect=bundle.effect, review_bytes=bundle.review_bytes)
    assert result["reason"] == "review_clock_conflict" and result["conclusion"] == "uncertain"


def test_pre_action_image_cannot_be_retimed_as_grasp(same_call):
    ctx, receipt, bundle = same_call
    review = json.loads(bundle.review_bytes)
    ctx.observations[0]["data"]["image_sha256"] = review["observations"][0]["detection"]["image_sha256"]
    result = shelf_step_verdict(ctx, receipt=receipt, effect=bundle.effect, review_bytes=bundle.review_bytes)
    assert result["reason"] == "pre_action_frame_reused_for_shelf_review" and result["conclusion"] == "uncertain"


@pytest.fixture
def field_call(tmp_path):
    from test_field_shared_shelf import field_profile
    from test_topagent_steps import _events

    profile = field_profile()
    bundle = shelf_bundle(tmp_path, profile=profile)
    ctx, receipt = _host_inputs(bundle)
    ctx.observations[0]["data"]["exposure_ns"] = 950_000_000
    data = receipt["result"]["data"]
    data["control_events"] = _events("action", data)
    loaded = dict(profile["station"]["weights"][0], call_id="action", source_ref="loaded-adapter")
    process = dict(run_id="run", task_id="task", call_id="action", step_id="s1", before="world1", after="world2",
                   source_ref="observed-motion", independent_of_executor=True, clock_id=data["clock_id"],
                   layer=2, contact_ns=1_600_000_000, release_ns=1_700_000_000, withdraw_ns=1_800_000_000,
                   loaded_adapter=loaded, **{k: profile[k] for k in ("bowl_instance_id", "rack_instance_id",
                                            "station_id", "layer_count", "level_basis")})
    return dict(ctx=ctx, receipt=receipt, effect=bundle.effect, review_bytes=bundle.review_bytes,
                field_profile=profile, process=process)


def test_field_shelf_verification_requires_the_bound_grip_process_and_terminal_window(field_call):
    result = shelf_step_verdict(**field_call)
    assert result == dict(status="ok", conclusion="success", reason="independent_fixed_view_shelf_review",
                          evidence=["world2"])


def test_native_shelf_selection_must_match_handoff_and_effect_call(field_call):
    from agent_v1.g1skills import TRANSPORT
    from agent_v1.selection import RECORD_FORMAT

    action = field_call["ctx"].target
    loaded = field_call["process"]["loaded_adapter"]
    info = dict(artifact_id=loaded["artifact_id"], task=SHELF, step=40000)
    action.update(handoff=info.copy(), native_return=True)
    data = field_call["receipt"]["result"]["data"]
    data.update(info)
    record = dict(info, format=RECORD_FORMAT, transport=TRANSPORT, real_g1skills_service=True,
                  run_id="run", task_id="task", call_id="action", subgoal_id="s1", scene_version=1,
                  skill="shelve_bowl", target="b", parameters=action["args"].copy(), checkpoint_step=40000,
                  instruction=field_call["field_profile"]["station"]["profile"]["instruction"],
                  rank=16, state="selected", http_status=200, delivery="delivered", error=None,
                  execution_authorized=False, action_completed=False)
    for wrong in (None, dict(record, call_id="prior"), dict(record, scene_version=0), dict(record, rank=32),
                  dict(record, state="in_doubt"), dict(record, replayed_from_ledger=True),
                  dict(record, parameters=dict(record["parameters"], layer=3)),
                  dict(record, transport="in_memory"), dict(record, artifact_id="other")):
        loaded["selection_record"] = wrong
        assert shelf_step_verdict(**field_call)["reason"] == "same_call_shelf_selection_required"
    loaded["selection_record"] = record
    assert shelf_step_verdict(**field_call)["conclusion"] == "success"
    action["handoff"]["artifact_id"] = "other"
    assert shelf_step_verdict(**field_call)["reason"] == "same_call_shelf_selection_required"


@pytest.mark.parametrize("change,reason", [
    ("absent", "same_call_shelf_process_required"),
    ("call", "same_call_shelf_process_required"), ("prior", "same_call_shelf_process_required"),
    ("executor", "same_call_shelf_process_required"), ("bowl", "same_call_shelf_process_required"),
    ("old_layer", "shelf_layer_convention_conflict"), ("count", "shelf_layer_convention_conflict"),
    ("loaded_weight", "same_call_shelf_adapter_required"), ("loaded_call", "same_call_shelf_adapter_required"),
    ("missing_loaded_call", "same_call_shelf_adapter_required"),
    ("before_overlap", "control_acceptance_required"),
    ("terminal_overlap", "post_settle_exposure_required"),
    ("short_uncertain_window", "insufficient_continuous_terminal_exposures"),
    ("contact", "shelf_contact_release_withdrawal_required"),
    ("release", "shelf_contact_release_withdrawal_required"),
    ("withdraw", "shelf_contact_release_withdrawal_required"),
    ("before_clock", "linked_shelf_pre_action_exposure_required"),
    ("control", "receiver_acceptance_required"),
])
def test_static_shelf_success_cannot_replace_the_actual_process(field_call, change, reason):
    process = field_call["process"]
    if change == "absent":
        field_call["process"] = None
    elif change == "call":
        process["call_id"] = "previous-attempt"
    elif change == "prior":
        process["before"] = "opening"
    elif change == "executor":
        process["source_kind"] = "executor"
    elif change == "bowl":
        process["bowl_instance_id"] = "other-bowl"
    elif change == "old_layer":
        field_call["field_profile"]["level_basis"] = "bottom_up"
    elif change == "count":
        field_call["field_profile"]["layer_count"] = 3
    elif change == "loaded_weight":
        process["loaded_adapter"]["weight_sha256"] = "f"*64
    elif change == "loaded_call":
        process["loaded_adapter"]["call_id"] = "different-call"
    elif change == "missing_loaded_call":
        process["loaded_adapter"].pop("call_id")
    elif change == "before_overlap":
        field_call["ctx"].observations[0]["data"]["exposure_error_ns"] = 50_000_000
    elif change == "terminal_overlap":
        field_call["ctx"].observations[-1]["data"]["exposure_error_ns"] = 100_000_000
    elif change == "short_uncertain_window":
        field_call["ctx"].observations[-1]["data"]["exposure_error_ns"] = 1
    elif change == "contact":
        process["contact_ns"] = 1_000_000_000
    elif change == "release":
        process["release_ns"] = process["contact_ns"]
    elif change == "withdraw":
        process["withdraw_ns"] = 2_500_000_000
    elif change == "before_clock":
        field_call["ctx"].observations[0]["data"]["clock_id"] = "another"
    else:
        field_call["receipt"]["result"]["data"]["control_events"].pop("receiver_accepted")
    assert shelf_step_verdict(**field_call) == dict(status="ok", conclusion="uncertain", reason=reason,
                                                    evidence=[])
