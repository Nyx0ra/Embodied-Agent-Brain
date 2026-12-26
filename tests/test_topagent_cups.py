"""Host and DexHand schema fixtures. Never run a controller."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from scene_memory.topagent_cups import (borrowed_roles, dexhand_result, dexhand_scope,
                                       matching_plan, review_cup_outcome, review_cup_step)
from scene_memory.v6_log import digest


def frame(i, after=None):
    data = dict(run_id="run", task_id="task", scene_version=i, observation_call_id=f"obs{i}",
                after_call_id=after, map_version="map", source_kind="coral", source_id="dev",
                synthetic=False, camera_session="cam", frame_id=i, device_timestamp_ms=i*100.,
                evidence_ref=f"coral:dev:cam:{i}", image_sha256=str(i)*64,
                objects={"cup": dict(noun="cup", color="blue", on="t", placement_status="direct"),
                         "t": dict(noun="table")})
    obs = dict(subject="world", seq=4*i, observation_id=f"v{i}", after_call=f"obs{i}",
               target_call_id=after, scene_version=i, data=data)
    review = dict(run_id="run", task_id="task", observation_id=f"v{i}", image_sha256=data["image_sha256"],
                  evidence_ref=data["evidence_ref"], verified=True, independent_of_executor=True,
                  instance_id="blue-physical")
    return obs, review


def trial(skill="move_slot"):
    before, evidence = frame(2)
    args = dict(cup_id="cup")
    goal = dict(skill=skill, execution_authorized=False, target="brown.blue", parameters={})
    evidence.update(step_id="s", object_id="cup", table_id="t", station="brown", empty=True,
                    stable=True, hands_free=True, same_surface=True, destination_free=True, axis_verified=True,
                    path_clear=True, offset_m=.15, other_table_unchanged=True)
    observations = [before]
    if skill == "move_slot":
        goal["parameters"] = dict(src=2, dst=0)
        args.update(goal["parameters"])
        evidence.update(src=2, dst=0, reference_slots=["blue", None, "white"],
                        demo_slots=[None, "white", "blue"], bypass_clear=True)
    elif skill == "store_old_cup":
        goal.update(target="long.blue")
        args.update(destination="store1")
        evidence.update(in_use=False, station="long", destination="store1")
    else:
        start, _ = frame(1)
        start["data"].update(station_id="home", cup_slots={"left": None, "right": "white"},
                             cup_area_visibility="full", objects={"white": dict(noun="cup", color="white")})
        observations.insert(0, start)
        goal.update(target="blue", parameters=dict(source="small"))
        evidence.update(station="small")
    step = dict(id="s", role="action", skill=skill, args=args, state="planned")
    bind = dict(skill="bind_object", call_id="b", status="ok", scene_version=2, args=dict(target_label="cup"))
    state = dict(run_id="run", task_id="task", observations=observations, verified_actions=[],
                 calls=dict(b=bind), steps=[step])
    view = dict(status="ready", scene_version=2, eligible=["s"], pending=None,
                awaiting_verification=[], issuer_exclusions=[])
    result = dict(selected_object_id="cup", status="ready", needs_followup=False, observation_id="v2")
    host = SimpleNamespace(state=state, view=lambda: view,
                           audit=[dict(event="tool_result", call_id="b", result=dict(data=result))])
    return host, "s", goal, evidence


@pytest.mark.parametrize("change", [
    dict(verified=False), dict(image_sha256="a"*64), dict(object_id="other"), dict(empty=None),
    dict(empty=False), dict(stable=False), dict(path_clear=False), dict(other_table_unchanged=None),
    dict(bypass_clear=False), dict(dst=1), dict(axis_verified=None), dict(destination_free=False),
    dict(offset_m=float("nan")), dict(offset_m=-.161), dict(offset_m=.059), dict(offset_m=True),
    dict(reference_slots=["white", None, "blue"]), dict(demo_slots=["blue", "white", None]),
])
def test_unusable_slot_evidence(change):
    case = trial()
    case[-1].update(change)
    assert review_cup_step(*case)["decision"] != "review_plan"


def test_slot_side_is_measured_and_wait_expires_binding():
    case = trial()
    assert dexhand_scope(case[2])["requires_bypass"]
    assert review_cup_step(*case)["place"] == "left"
    case[-1]["offset_m"] = -.06
    assert review_cup_step(*case)["place"] == "right"
    assert review_cup_step(*case, invalidated_seq=8)["decision"] == "observe"
    case = trial("store_old_cup")
    assert review_cup_step(*case)["decision"] == "review_plan"
    case[-1]["in_use"] = True
    assert review_cup_step(*case)["decision"] == "wait_for_table"
    case[0].state["steps"][0]["call_id"] = "unknown"
    assert review_cup_step(*case)["decision"] == "resolve_pending"


def test_departure_drives_selection_and_hold_does_not_cover_tilt():
    assert borrowed_roles("B0", "BW")["selected"] == "right"
    assert borrowed_roles("0W", "BW")["selected"] == "left"
    assert borrowed_roles("BW", "BW")["decision"] == "needs_departure"
    case = trial("retrieve_cup")
    assert review_cup_step(*case)["decision"] == "needs_departure"
    assert review_cup_step(*case, departure="v1")["place"] == "hold"
    case[2]["target"] = "white"
    assert review_cup_step(*case, departure="v1")["decision"] == "rebind_borrowed_cup"
    assert dexhand_scope(dict(skill="tilt_empty"))["decision"] == "tilt_skill_required"


def native(status, accepted, prior="retry_ready"):
    return json.dumps(dict(status=status, attempts=[
        dict(status=prior, check=dict(accepted=False)), dict(status=status, check=dict(accepted=accepted))
    ])).encode()


def test_native_attempt_and_uncertain_outcomes():
    assert dexhand_result(b'{"status":"preview_only"}')["decision"] == "preview_only"
    assert dexhand_result(b'{"status":"stopped"}')["decision"] == "resolve_original_call"
    assert dexhand_result(native("returned_release_commanded", False))["decision"] == "inspect_failed_lift"
    for raw in (native("retry_ready", False), native("side_release_commanded", False),
                native("waiting_grip_commanded", True, "stopped")):
        assert dexhand_result(raw)["decision"] == "resolve_original_call"


def outcome(hold=False):
    case = trial("retrieve_cup" if hold else "move_slot")
    proposal = review_cup_step(*case, departure="v1")
    step = case[0].state["steps"][0]
    raw = native("waiting_grip_commanded" if hold else "side_release_commanded", True)
    plan = json.dumps(dict(finish=proposal["place"], shift=[0, 0 if hold else .15, 0],
                           object=dict(B=[[1,0,0],[0,1,0],[0,0,1]]))).encode()
    fields = dict(control_returned=True, result_sha256=sha256(raw).hexdigest(),
                  plan_sha256=sha256(plan).hexdigest(), proposal_sha256=digest(proposal))
    action = dict(step, call_id="move", seq=9, settled_seq=10, status="ok", scene_version=2,
                  step_id="s", return_fields=dict(control_returned=True))
    after, view = frame(3, "move")
    context = SimpleNamespace(run_id="run", task_id="task", target=action, step_id="s",
                              skill="verify_effect", scene_version=3,
                              observations=case[0].state["observations"]+[after])
    receipt = dict(run_id="run", task_id="task", call_id="move", scene_version=2,
                   result=dict(status="ok", data=fields))
    view.update(after_call_id="move", proposal_sha256=digest(proposal), attempt=2,
                plan_sha256=fields["plan_sha256"], protected_unchanged=True, grip_visible=True,
                destination_matched=True, moved_object_ids=["blue-physical"], hand_clear=True,
                stable=True, released=True)
    return dict(ctx=context, proposal=proposal, receipt=receipt, raw=raw, review=view, raw_plan=plan)


def test_outcome_only_supports_the_observed_substep():
    for hold, expected in ((True, "grip_supported_only"), (False, "placement_supported")):
        result = review_cup_outcome(**outcome(hold))
        assert result["decision"] == expected
        assert not result["sent"] and not result["physical_result_verified"]


def test_legacy_side_placement_uses_the_last_attempt_and_its_current_target():
    case = outcome()
    case["review"]["object_id"] = "cup"
    for attempt in (2, 1):
        plan = dict(json.loads(case["raw_plan"]), attempt=attempt)
        case["raw_plan"] = json.dumps(plan).encode()
        checksum = sha256(case["raw_plan"]).hexdigest()
        case["receipt"]["result"]["data"]["plan_sha256"] = case["review"]["plan_sha256"] = checksum
        assert (review_cup_outcome(**case)["decision"] == "placement_supported") == (attempt == 2)
    case = outcome()
    case["review"]["object_id"] = "cup"
    case["ctx"].observations[-1]["data"]["objects"]["cup"]["upright"] = False
    assert review_cup_outcome(**case)["decision"] != "placement_supported"


@pytest.mark.parametrize("change", [
    dict(released=False), dict(stable=False), dict(destination_matched=False), dict(hand_clear=None),
    dict(instance_id="other"), dict(archived=True), dict(after_call_id="other"), dict(attempt=1),
    dict(protected_unchanged=None), dict(moved_object_ids=["blue-physical","other"]),
])
def test_release_command_is_insufficient(change):
    case = outcome()
    case["review"].update(change)
    assert review_cup_outcome(**case)["decision"] != "placement_supported"


def test_reject_foreign_call_result_old_frame_and_wrong_plan():
    case = outcome()
    plan = json.loads(case["raw_plan"])
    plan["shift"][1] *= -1
    assert not matching_plan(case["proposal"], json.dumps(plan))
    case["receipt"]["call_id"] = "other"
    assert review_cup_outcome(**case)["decision"] == "resolve_original_call"
    case = outcome()
    case["raw"] += b" "
    assert review_cup_outcome(**case)["decision"] == "resolve_original_call"
    case = outcome()
    case["ctx"].observations[-1]["data"]["frame_id"] = 1
    assert review_cup_outcome(**case)["decision"] == "needs_independent_review"


def test_archive_changes_both_queries_without_reading_cached_answers():
    from scripts.review_619_observation import review_cup_trials
    history = dict(scope="offline_fixed_04_phone_rgb", execution_authorized=False,
                   physical_result_verified=False, trials={
                       name: dict(departure=dict(view=view), final=dict(view="BW"), video_sha256=name*64,
                                  memory=dict(target="blue"), choice=dict(target="blue"))
                       for name, view in (("a", "B0"), ("b", "?"))})
    common = dict(execution_authorized=False, task_number="04", target="blue")
    skills = dict(catalog={}, rows=[
        dict(common, call_id="1", subgoal_id="retrieve", skill="retrieve_cup", parameters=dict(source="small")),
        dict(common, call_id="2", subgoal_id="demo", skill="tilt_empty", parameters=dict(protected="white"))])
    trials = review_cup_trials(json.dumps(history).encode(), skills)["trials"]
    assert [g["target"] for g in trials["a"]["goals"]] == ["white", "white"]
    assert trials["a"]["goals"][1]["parameters"]["protected"] == "blue"
    assert trials["b"]["goals"] == []
    assert trials["a"]["without_departure"]["decision"] == "needs_departure"
