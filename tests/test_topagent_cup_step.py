"""Offline fixtures for a single cup-slot move. No controller or image acquisition."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from scene_memory.topagent_cup_step import cup_verdict, review_cup_move
from scene_memory.v6_log import digest


def _frame(color, version, after=None):
    protected = "blue" if color == "white" else "white"
    # Detector-local IDs deliberately change. The physical instance IDs do not.
    objects = {f"{cup}-{version}": dict(noun="cup", color=cup, on="brown-table", placement_status="direct")
               for cup in (color, protected)}
    objects["brown-table"] = dict(noun="table")
    slots = [color, None, protected] if after is None else [None, color, protected]
    data = dict(run_id="run", task_id="task", scene_version=version, observation_call_id=f"obs{version}",
                after_call_id=after, map_version="map", synthetic=False, source_kind="coral", source_id="device",
                camera_session="camera", frame_id=version, device_timestamp_ms=version * 100.,
                clock_id="shared-clock", exposure_ns=version * 100_000_000, timestamp_source="exposure",
                evidence_ref=f"coral:device:camera:{version}", image_sha256=str(version) * 64,
                robot_station="brown", held=None, objects=objects)
    obs = dict(subject="world", seq=4 * version, observation_id=f"scene{version}", after_call=f"obs{version}",
               target_call_id=after, scene_version=version, data=data)
    evidence = dict(run_id="run", task_id="task", observation_id=obs["observation_id"],
                    image_sha256=data["image_sha256"], evidence_ref=data["evidence_ref"], verified=True,
                    independent_of_executor=True, source_kind="visual_review", review_ref=f"track:{version}",
                    object_id=f"{color}-{version}", instance_id=f"{color}-physical", table_id="brown-table",
                    table_instance_id="table-physical", station="brown", cup_area_visibility="full", demo_slots=slots,
                    slot_objects=[dict(object_id=f"{cup}-{version}", instance_id=f"{cup}-physical",
                                       identity_method="physical_marker", identity_verified=True,
                                       identity_ref=f"read-marker-{cup}-{version}")
                                  if cup is not None else None for cup in slots],
                    clock_id=data["clock_id"], exposure_ns=data["exposure_ns"])
    return obs, evidence


def cup_preflight(color="white"):
    before, evidence = _frame(color, 2)
    protected = evidence["demo_slots"][2]
    args = dict(cup_id=evidence["object_id"], src=0, dst=1)
    step = dict(id="s", skill="move_slot", role="action", args=args, state="planned")
    goal = dict(skill="move_slot", execution_authorized=False, target=f"brown.{color}",
                parameters=dict(src=0, dst=1))
    evidence.update(step_id="s", src=0, dst=1, reference_slots=[protected, None, color],
                    same_surface=True, axis_verified=True, destination_free=True, path_clear=True,
                    offset_m=-.12, axis_in_plan=[0, 1, 0], other_table_unchanged=True,
                    slot_axis_m=[.12, 0., -.12], axis_frame_id="base", measurement_ref="slot-read",
                    empty=True, interior_visible=True, stable=True, hands_free=True)
    bind = dict(skill="bind_object", call_id="bind", status="ok", scene_version=2, args=dict(target_label="cup"))
    result = dict(selected_object_id=args["cup_id"], status="ready", needs_followup=False, observation_id="scene2")
    state = dict(run_id="run", task_id="task", observations=[before], verified_actions=[],
                 calls=dict(bind=bind), steps=[step])
    view = dict(status="ready", scene_version=2, eligible=["s"], pending=None, awaiting_verification=[],
                issuer_exclusions=[])
    session = SimpleNamespace(state=state, view=lambda: view,
                              audit=[dict(event="tool_result", call_id="bind", result=dict(data=result))])
    return session, "s", goal, evidence


def cup_case(color="white", *, status="side_release_commanded", accepted=True):
    preflight = cup_preflight(color)
    proposal = review_cup_move(*preflight)
    step = preflight[0].state["steps"][0]
    action = dict(step, call_id="move", seq=9, settled_seq=10, status="ok", scene_version=2, step_id="s",
                  return_fields=dict(control_returned=True))
    after, review = _frame(color, 3, "move")
    raw = json.dumps(dict(status=status, attempts=[dict(status=status, check=dict(accepted=accepted))])).encode()
    hold = status == "waiting_grip_commanded"
    raw_plan = json.dumps(dict(finish="hold" if hold else proposal["place"], shift=[0, 0 if hold else -.12, 0],
                               object=dict(B=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]))).encode()
    fields = dict(control_returned=True, clock_id="shared-clock", operation_start_ns=210_000_000,
                  execution_ended_ns=230_000_000, control_release_ns=240_000_000, standstill_ns=250_000_000,
                  result_sha256=sha256(raw).hexdigest(), plan_sha256=sha256(raw_plan).hexdigest(),
                  proposal_sha256=digest(proposal))
    receipt = dict(run_id="run", task_id="task", call_id="move", scene_version=2,
                   result=dict(status="ok", data=fields))
    review.update(after_call_id="move", proposal_sha256=fields["proposal_sha256"], attempt=1,
                  plan_sha256=fields["plan_sha256"], interrupted=False, protected_unchanged=True,
                  destination_matched=True, moved_object_ids=[f"{color}-physical"], released=True,
                  stable=True, hand_clear=True, upright=True)
    if hold:
        review.update(released=False, hand_clear=False, identity_method="physical_marker",
                      identity_ref="observed-while-held", identity_verified=True)
    ctx = SimpleNamespace(run_id="run", task_id="task", target=action, step_id="s", skill="verify_effect",
                          scene_version=3, observations=[preflight[0].state["observations"][0], after])
    return dict(ctx=ctx, proposal=proposal, receipt=receipt, raw=raw, review=review, raw_plan=raw_plan)


@pytest.mark.parametrize("color", ["white", "blue"])
def test_single_move_follows_either_observed_mirror_layout(color):
    case = cup_case(color)
    proposal = case["proposal"]
    assert proposal["instance_id"] == f"{color}-physical"
    assert proposal["demo_slots"][0] == color
    assert proposal["place"] == "right"
    assert cup_verdict(**case) == dict(status="ok", conclusion="success", evidence=["scene3"],
                                      reason="single_cup_placement_confirmed")


@pytest.mark.parametrize("change", [
    dict(slot_objects=[None, None, None]), dict(cup_area_visibility="partial"), dict(exposure_ns=123),
    dict(axis_in_plan=[0, -2, 0]), dict(source_kind="executor"), dict(verified=False),
])
def test_pre_action_needs_structured_two_cup_baseline(change):
    preflight = cup_preflight()
    preflight[-1].update(change)
    assert review_cup_move(*preflight)["decision"] != "review_plan"


@pytest.mark.parametrize("key", ["empty", "interior_visible"])
def test_current_target_can_contradict_its_independent_empty_cup_summary(key):
    preflight = cup_preflight()
    objects = preflight[0].state["observations"][0]["data"]["objects"]
    objects["blue-2"][key] = False  # The protected cup is not being picked.
    assert review_cup_move(*preflight)["decision"] == "review_plan"
    objects["white-2"][key] = False
    assert review_cup_move(*preflight)["decision"] != "review_plan"
    objects["white-2"][key] = True
    preflight[-1]["slot_objects"][0][key] = False
    assert review_cup_move(*preflight)["decision"] != "review_plan"


def test_current_destination_cup_cannot_be_tipped_under_a_positive_summary():
    case = cup_case()
    case["ctx"].observations[-1]["data"]["objects"]["white-3"]["upright"] = False
    assert cup_verdict(**case) == dict(status="ok", conclusion="failure", evidence=["scene3"],
                                      reason="cup_terminal_conditions_failed")


def test_reviewed_offset_must_agree_with_the_signed_final_displacement():
    case = cup_case()
    case["review"]["final_plan_offset_m"] = -.12
    assert cup_verdict(**case)["conclusion"] == "success"
    case["review"]["final_plan_offset_m"] = .12
    assert cup_verdict(**case)["conclusion"] == "uncertain"


@pytest.mark.parametrize("field", ["raw", "raw_plan"])
def test_rehashed_estimated_attempt_or_wrong_attempt_plan_is_not_a_measured_return(field):
    case = cup_case()
    record = json.loads(case[field])
    if field == "raw":
        record["attempts"][-1]["estimated_depth"] = True
    else:
        record["attempt"] = 99
    case[field] = json.dumps(record).encode()
    checksum = sha256(case[field]).hexdigest()
    if field == "raw":
        case["receipt"]["result"]["data"]["result_sha256"] = checksum
    else:
        case["receipt"]["result"]["data"]["plan_sha256"] = case["review"]["plan_sha256"] = checksum
    assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_proposal_pins_baseline_and_uses_measured_direction():
    preflight = cup_preflight()
    preflight[-1]["offset_m"] = .12
    preflight[-1]["slot_axis_m"] = [-.12, 0., .12]
    proposal = review_cup_move(*preflight)
    assert proposal["place"] == "left"
    preflight[-1]["slot_objects"][2]["instance_id"] = "other"
    assert proposal["slot_objects"][2]["instance_id"] == "blue-physical"


def test_hard_coded_target_cannot_override_the_mirrored_observation():
    preflight = cup_preflight("blue")
    preflight[2]["target"] = "brown.white"
    assert review_cup_move(*preflight)["decision"] == "rebind_cup"


@pytest.mark.parametrize(("status", "accepted", "reason"), [
    ("returned_release_commanded", False, "trial_lift_failed"),
    ("waiting_grip_commanded", True, "grip_commanded_only"),
    ("side_release_commanded", True, "release_commanded_needs_independent_review"),
])
def test_executor_signals_do_not_complete_the_move(status, accepted, reason):
    case = cup_case(status=status, accepted=accepted)
    case["review"] = None
    assert cup_verdict(**case) == dict(status="ok", conclusion="uncertain", evidence=[], reason=reason)


def test_observed_hold_remains_partial():
    case = cup_case(status="waiting_grip_commanded")
    observed = case["ctx"].observations[-1]["data"]
    observed["held"] = case["review"]["object_id"]
    observed["objects"][observed["held"]].pop("on")
    observed["objects"][observed["held"]].pop("placement_status")
    case["review"]["grip_visible"] = True
    assert cup_verdict(**case) == dict(status="ok", conclusion="uncertain", evidence=["scene3"],
                                      reason="grip_observed_only")


@pytest.mark.parametrize("change", [
    dict(stable=None), dict(cup_area_visibility="partial"), dict(review_ref=""), dict(attempt=2),
    dict(exposure_ns=0), dict(interrupted=True), dict(plan_sha256="foreign"),
    dict(after_call_id="other"), dict(moved_object_ids=[]), dict(slot_objects=None),
    dict(verified=False), dict(archived=True),
])
def test_missing_or_unlinked_independent_facts_stay_uncertain(change):
    case = cup_case()
    case["review"].update(change)
    assert cup_verdict(**case)["conclusion"] == "uncertain"


@pytest.mark.parametrize("change", [dict(protected_unchanged=False), dict(stable=False),
                                   dict(moved_object_ids=["white-physical", "third-item"]), dict(upright=False)])
def test_explicit_independent_failure_has_current_observation_evidence(change):
    case = cup_case()
    case["review"].update(change)
    verdict = cup_verdict(**case)
    assert verdict["conclusion"] == "failure"
    assert verdict["evidence"] == ["scene3"]


def test_same_color_protected_replacement_is_detected():
    case = cup_case()
    case["review"]["slot_objects"][2]["instance_id"] = "another-blue"
    assert cup_verdict(**case)["reason"] == "protected_object_changed"


def test_same_color_target_replacement_cannot_complete_the_move():
    case = cup_case()
    case["review"]["slot_objects"][1]["instance_id"] = "another-white"
    assert cup_verdict(**case)["reason"] == "observed_cup_slot_mismatch"


def test_wrong_slot_with_both_cups_visible_is_a_failure():
    case = cup_case()
    report = case["review"]
    report["slot_objects"][0], report["slot_objects"][1] = report["slot_objects"][1], None
    report["demo_slots"] = ["white", None, "blue"]
    assert cup_verdict(**case)["reason"] == "observed_cup_slot_mismatch"


@pytest.mark.parametrize("change", [dict(control_returned=False), dict(standstill_ns=301_000_000),
                                   dict(operation_start_ns=190_000_000), dict(clock_id="other")])
def test_timing_keeps_unverified_placements_unresolved(change):
    case = cup_case()
    case["receipt"]["result"]["data"].update(change)
    assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_same_camera_advance_and_post_action_link_are_required():
    case = cup_case()
    case["ctx"].observations[-1]["data"]["camera_session"] = "foreign"
    assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_a_superseded_observation_cannot_close_the_move():
    case = cup_case()
    newer, _ = _frame("white", 4, "other-action")
    case["ctx"].observations.append(newer)
    case["ctx"].scene_version = 4
    assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_plan_can_match_its_own_shift_but_disagree_with_independent_axis():
    case = cup_case()
    plan = json.loads(case["raw_plan"])
    plan["object"]["B"] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]
    plan["shift"][1] *= -1
    case["raw_plan"] = json.dumps(plan).encode()
    checksum = sha256(case["raw_plan"]).hexdigest()
    case["receipt"]["result"]["data"]["plan_sha256"] = checksum
    case["review"]["plan_sha256"] = checksum
    assert cup_verdict(**case)["reason"] == "final_plan_axis_disagrees"


def test_estimated_or_misregistered_plan_does_not_become_a_metric_return_by_hashing_it():
    case = cup_case()
    for bad in (dict(estimated_depth=True), dict(estimated_object=True), dict(axis_frame_id="screen"), dict(unit="cm")):
        plan = dict(json.loads(cup_case()["raw_plan"]), **bad)
        case["raw_plan"] = json.dumps(plan).encode()
        checksum = sha256(case["raw_plan"]).hexdigest()
        case["receipt"]["result"]["data"]["plan_sha256"] = checksum
        case["review"]["plan_sha256"] = checksum
        assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_one_nanosecond_overlap_prevents_claiming_ordered_control_and_exposure():
    case = cup_case()
    case["ctx"].observations[0]["data"]["exposure_error_ns"] = 10_000_000
    assert cup_verdict(**case)["reason"] == "matching_pre_action_exposure_required"
    case = cup_case()
    case["ctx"].observations[1]["data"]["exposure_error_ns"] = 50_000_000
    assert cup_verdict(**case)["reason"] == "post_settle_exposure_required"


def test_local_table_id_may_change_but_physical_table_must_not():
    case = cup_case()
    objects = case["ctx"].observations[-1]["data"]["objects"]
    objects["o19"] = objects.pop("brown-table")
    for item in objects.values():
        if item.get("on") == "brown-table":
            item["on"] = "o19"
    case["review"]["table_id"] = "o19"
    assert cup_verdict(**case)["conclusion"] == "success"
    case["review"]["table_instance_id"] = "other-table"
    assert cup_verdict(**case)["conclusion"] == "uncertain"


def test_visible_direct_support_conflicts_with_a_hold_claim():
    case = cup_case(status="waiting_grip_commanded")
    case["ctx"].observations[-1]["data"]["held"] = case["review"]["object_id"]
    case["review"]["grip_visible"] = True
    assert cup_verdict(**case)["reason"] == "grip_commanded_only"
