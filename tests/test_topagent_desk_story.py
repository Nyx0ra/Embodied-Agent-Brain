"""Offline observation fixtures and task 05/03 desk and box decisions."""

from copy import deepcopy
from hashlib import sha256

import pytest

from scene_memory.topagent_desk_story import box_check, review_box_return, review_desk


NS = 1_000_000_000


def _action(skill, args, seq):
    return dict(skill=skill, call_id=f"{skill}-call", step_id=skill, args=args,
                verified=skill == "shelve_bowl", reason=("independent_fixed_view_shelf_review"
                                                        if skill == "shelve_bowl" else None),
                control=dict(clock_id="common-clock", operation_start_ns=(10 * seq - 8) * NS,
                             execution_ended_ns=(10 * seq - 3) * NS, control_release_ns=(10 * seq - 2) * NS,
                             standstill_ns=(10 * seq - 1) * NS))


def _row(seq, stage, objects, facts, *, action=None, station="desk"):
    return dict(observation_id=f"obs-{seq}", seq=seq, stage=stage, facts=facts, action=action, station_id=station,
                data=dict(objects=objects, frame_id=40 + seq, evidence_ref=f"coral:cam:session:{40 + seq}",
                          timestamp_source="exposure", clock_id="common-clock", exposure_ns=10 * seq * NS,
                          source_id="cam", camera_session="session", run_id="run", task_id="task",
                          device_timestamp_ms=10_000 * seq, source_kind="coral", synthetic=False,
                          scene_version=seq, observation_call_id=f"look-{seq}", map_version="map-A",
                          image_sha256=sha256(stage.encode()).hexdigest(), after_call_id=action["call_id"] if action else None))


def box_rows():
    """Same empty-box move for 03/05, with desk → mat → desk station timing."""
    scope = dict(box_id="empty-box-instance", mat_id="mat-instance", desk_id="brown-desk-instance",
                 zone_id="former-box-footprint", desk_station_id="desk")
    before = _row(3, "box_before", dict(b3=dict(noun="box"), m3=dict(noun="mat")),
                  dict(box=dict(scope, source_ref="before-box-review", box_object_id="b3", mat_object_id="m3",
                                mat=dict(source_ref="mat-footprint-review", fully_visible=True, occupancy="free",
                                         fits=True, pedal_clear=True))))
    before["data"].update(relation_review=dict(boxes={"b3": "free"}), relation_evidence_sha256="a" * 64)
    action = _action("move_box", dict(box_id="b3", mat_id="m3"), 4)
    event_scope = dict(run_id="run", task_id="task", action_id=action["call_id"], clock_id="common-clock",
                       box_id=scope["box_id"], mat_id=scope["mat_id"], before="obs-3", after="obs-4",
                       method="independent_observation")
    phases = {"lift": (330, 331), "contact": (341, 342), "stable": (348, 349), "release": (354, 355),
              "withdraw": (362, 363), "continuous_two_hand_hold": (327, 345)}
    events = [dict(event_scope, kind=phase, source_ref=f"obs-process-{phase}",
                   interval_ns=[i * (NS // 10) for i in bounds]) for phase, bounds in phases.items()]
    landing = _row(4, "box_landing", dict(b4=dict(noun="box"), m4=dict(noun="mat")),
                   dict(box=dict(scope, source_ref="landing-review", box_object_id="b4", mat_object_id="m4",
                                 box_off_table=True, released=True, withdrawn=True, stable=True, inside_mat=True,
                                 pedal_clear=True, events=events)), action=action, station="mat")
    landing["navigation"] = dict(station_id="mat", from_station="desk", navigation_call_id="mat-route",
                                 arrival_ref="mat-arrival", stop_ref="mat-stop", clock_id="common-clock",
                                 run_id="run", task_id="task", map_version="map-A",
                                 arrived_ns=34*NS, standstill_ns=34*NS + NS//20)
    returned = _row(5, "desk_return", {}, dict(desk=dict(desk_id=scope["desk_id"], zone_id=scope["zone_id"],
                    previously_occluded_by=scope["box_id"], source_ref="desk-return-review",
                    box_call_id=action["call_id"])))
    returned["navigation"] = dict(station_id="desk", from_station="mat", desk_id=scope["desk_id"],
                                  navigation_call_id="return-route", arrival_ref="desk-arrival", stop_ref="desk-stop",
                                  clock_id="common-clock", run_id="run", task_id="task", map_version="map-A",
                                  arrived_ns=43*NS, standstill_ns=45*NS)
    return [before, landing, returned]


def _cup(color, seq, *, centre=False):
    return dict(id=f"{color}-instance", object_id=f"{color}-{seq}", color=color, confirmed=True,
                identity_method="independent_review", identity_ref=f"cup-history-{seq}-{color}", identity_verified=True,
                frame_id="desk-metric", unit="m", angle_unit="rad", position="centre" if centre else "right",
                xy_m=[0.02, 0.] if centre else [0.35, 0.25 if color == "blue" else 0.1],
                xy_error_m=.001, yaw_rad=.02, yaw_error_rad=.01, stable=True, gripper_clear=True,
                clearance_m=.11, clearance_error_m=.006)


def _cup_view(row, *, centre=False):
    seq = row["seq"]
    cups = [_cup("white", seq), _cup("blue", seq, centre=centre)]
    desk = row["facts"]["desk"]
    desk.update(frame_id="desk-metric", unit="m", angle_unit="rad", cups=cups, table_object_id=f"table-{seq}",
                full_zone_visible=True, cable_in_zone=False, clear_for_placement=True,
                clearance_m=.1, clearance_error_m=.004)
    row["data"]["objects"].update({c["object_id"]: dict(noun="cup", color=c["color"]) for c in cups})
    row["data"]["objects"][f"table-{seq}"] = dict(noun="table", color="brown")
    if seq > 1:
        desk["white_history"] = dict(item_id="white-instance", before="obs-1", after=row["observation_id"],
                                     independent_of_executor=True, verified=True, continuous=True, identity_verified=True,
                                     source_ref=f"white-history-{seq}", clock_id="common-clock", run_id="run", task_id="task",
                                     interval_ns=[10 * NS, seq * 10 * NS], motion_detected=False)


def desk_rows():
    """Native-shaped records for opening, shelf, box observation/landing, return and blue placement."""
    before, landing, returned = box_rows()
    desk = dict(returned["facts"]["desk"], source_ref="desk-opening-review")
    policy = dict(frame_id="desk-metric", unit="m", angle_unit="rad", zone_bounds_m=[-.2, -.2, .2, .2],
                  blue_radius_m=.04, grasp_clearance_m=.06, white_translation_tolerance_m=.02,
                  white_yaw_tolerance_rad=.08, target_yaw_rad=0., target_yaw_tolerance_rad=.1)
    shelf_args = dict(bowl_id="pink-1", rack_id="rack-1", layer=2)
    opening = _row(1, "desk_opening", {"pink-1": dict(noun="bowl"), "rack-1": dict(noun="rack")},
                   dict(desk=desk, placement_policy=policy, shelf=shelf_args))
    _cup_view(opening)
    opening["facts"]["desk"]["full_zone_visible"] = False
    shelf = _row(2, "shelf_effect", {}, {}, action=_action("shelve_bowl", shelf_args, 2))
    _cup_view(returned)
    action = _action("stage_blue", dict(cup_id="blue-5", protected_id="white-5", table_id="table-5"), 6)
    staged = _row(6, "blue_effect", {}, dict(desk=dict(desk, source_ref="blue-effect-review",
                  independent_of_executor=True, moved_object_ids=["blue-instance"])), action=action)
    _cup_view(staged, centre=True)
    return [opening, shelf, before, landing, returned, staged]


@pytest.mark.parametrize(("length", "decision", "skill", "nconfirm"), [
    (1, "review_action", "shelve_bowl", 0), (2, "observe", None, 1),
    (3, "review_action", "move_box", 1), (4, "observe", None, 2),
    (5, "review_action", "stage_blue", 2), (6, "complete", None, 3),
])
def test_desk_progress(length, decision, skill, nconfirm):
    result = review_desk(desk_rows()[:length])
    assert (result["decision"], result.get("next_skill"), len(result["confirmed"])) == (decision, skill, nconfirm), result


def test_shared_box_contract():
    before, landing, returned = box_rows()
    assert box_check(before, require_pedal=True)[0] is True
    assert box_check(landing, before=before, require_pedal=True)[0] is True
    assert review_box_return(landing, returned)[0] is True
    landing["facts"]["box"]["pedal_clear"] = False
    assert box_check(landing, before=before, require_pedal=True)[0] is False


@pytest.mark.parametrize(("change", "reason", "failure"), [
    ("foreign", "unlinked_or_invalid_box_process_record", False),
    ("no_hold", "box_landing_process_incomplete", False),
    ("hold_ends_early", "two_hand_hold_does_not_cover_landing", True),
    ("reversed", "box_landing_phase_order_conflict", True),
    ("wrong_box", "box_action_binding_conflict", True),
    ("reused_landing", "new_box_landing_review_required", False),
])
def test_same_box_process_and_order_are_required(change, reason, failure):
    rows = desk_rows()[:4]
    landing = rows[-1]["facts"]["box"]
    phases = landing["events"]
    if change == "foreign":
        phases[0]["after"] = "observation-from-another-action"
    elif change == "no_hold":
        phases.pop()
    elif change == "hold_ends_early":
        phases[-1]["interval_ns"][1] = 34*NS
    elif change == "reversed":
        phases[1]["interval_ns"] = [344 * (NS // 10), 345 * (NS // 10)]
        phases[2]["interval_ns"] = [34 * NS, 34 * NS]
    elif change == "reused_landing":
        landing["source_ref"] = rows[-2]["facts"]["box"]["source_ref"]
    else:
        landing["box_id"] = "another-box"
    result = review_desk(rows)
    assert (result["reason"], result.get("failure", False)) == (reason, failure), result
    assert result["confirmed"] == ["shelve_bowl-call"]


@pytest.mark.parametrize(("change", "expected"), [
    ("contents", ("pause", "box_contents_occupied_or_conflicting")),
    ("mat_missing", ("observe", "mat_free_not_observed")),
    ("mat_occupied", ("pause", "mat_occupied_or_conflicting")),
    ("mat_source", ("observe", "mat_occupancy_source_required")),
])
def test_pre_lift_keeps_shelf_progress(change, expected):
    rows = desk_rows()[:3]
    frame = rows[-1]
    mat = frame["facts"]["box"]["mat"]
    if change == "contents":
        frame["data"]["relation_review"]["boxes"]["b3"] = "occupied"
    elif change == "mat_source":
        mat.pop("source_ref")
    elif change == "mat_missing":
        mat.pop("occupancy")
    else:
        mat["occupancy"] = "occupied"
    result = review_desk(rows)
    assert (result["decision"], result["reason"]) == expected
    assert result["confirmed"] == ["shelve_bowl-call"]


@pytest.mark.parametrize(("change", "decision", "reason"), [
    ("cable", "report", "cable_in_zone"),
    ("occluded", "observe", "partial_occlusion"),
    ("white_motion", "pause", "protected_white_cup_moved"),
    ("white_endpoint", "pause", "placement_measurement_conflict"),
    ("white_replaced", "pause", "cup_identity_conflict"),
    ("wrong_original_zone", "pause", "returned_desk_or_occlusion_zone_conflict"),
    ("stale", "observe", "post_stop_desk_exposure_required"),
    ("other_station", "observe", "post_stop_desk_exposure_required"),
])
def test_return_changes_the_decision(change, decision, reason):
    rows = desk_rows()[:5]
    frame = rows[-1]
    desk = frame["facts"]["desk"]
    if change == "cable":
        desk["cable_in_zone"] = True
    elif change == "occluded":
        desk["full_zone_visible"] = False
    elif change == "white_motion":
        desk["white_history"]["motion_detected"] = True
    elif change == "white_endpoint":
        desk["cups"][0]["xy_m"][0] += .14
        desk["full_zone_visible"] = False
    elif change == "white_replaced":
        desk["cups"][0]["id"] = "different-white-cup"
    elif change == "wrong_original_zone":
        desk["zone_id"] = "some-other-table-area"
    elif change == "other_station":
        frame["station_id"] = "other-desk"
    else:
        frame["navigation"]["standstill_ns"] = frame["data"]["exposure_ns"]
    result = review_desk(rows)
    assert (result["decision"], result["reason"]) == (decision, reason), result
    assert result["confirmed"] == ["shelve_bowl-call", "move_box-call"]


def test_recheck_can_reveal_clearance_or_pause_when_still_occluded():
    rows = desk_rows()[:5]
    desk = rows[-1]["facts"]["desk"]
    desk["full_zone_visible"] = False
    again = deepcopy(rows[-1])
    again.update(stage="desk_recheck", seq=6, observation_id="obs-6")
    again.pop("navigation")
    again["data"]["exposure_ns"] = 60 * NS
    _cup_view(again)
    assert review_desk([*rows, again])["decision"] == "review_action"
    again["facts"]["desk"]["full_zone_visible"] = False
    assert review_desk([*rows, again])["reason"] == "desk_still_unresolved_after_recheck"


@pytest.mark.parametrize(("field", "value"), [("xy_m", [.45, .0]), ("yaw_rad", 1.2), ("clearance_m", .02)])
def test_blue_must_fit_pose_and_grasp_clearance(field, value):
    rows = desk_rows()
    rows[-1]["facts"]["desk"]["cups"][1][field] = value
    result = review_desk(rows)
    assert result["failure"] is True
    assert result["confirmed"] == ["shelve_bowl-call", "move_box-call"]


def test_opening_reference_survives_another_shelf_pre_action_view():
    opening, shelf = desk_rows()[:2]
    refresh = _row(2, "shelf_pre_action", {"new-bowl": dict(noun="bowl"), "new-rack": dict(noun="rack")},
                   dict(shelf=dict(bowl_id="new-bowl", rack_id="new-rack")))
    result = review_desk([opening, refresh])
    assert result["white_reference"] == "obs-1"
    assert result["bindings"] == {"bowl_id": "new-bowl", "rack_id": "new-rack", "layer": 2}
    assert review_desk([opening, refresh, shelf])["reason"] == "shelf_action_does_not_match_pre_action_binding"
