"""One controlled 02-A task with real adapters and no motion or model calls."""
from copy import deepcopy
import json

import pytest

from scene_memory.fixed_trial import transfer_id
from scene_memory.single_cup import review_opening
from scene_memory.single_cup_transfer import propose_child, review_finish
from scene_memory.v6_log import digest
from single_cup_handoff_cases import handoff_case
from test_operation_view import limits
from test_posnav_phases import field20, linked, trial
from test_single_cup_vision import pixel_case


def test_programming_fault_is_locatable_without_leaking_inputs(opening, monkeypatch):
    def broken(*args, **kwargs):
        raise AttributeError("private operator inputs")

    monkeypatch.setattr("scene_memory.single_cup_move.approach", broken)
    decision = review_opening(**opening)
    assert decision["status"] == "paused" and decision["retry_allowed"] is False
    assert decision["error_type"] == "AttributeError" and "test_single_cup:" in decision["error_source"]
    assert "private operator" not in repr(decision)


@pytest.fixture
def opening(field20):
    arrival = handoff_case(field20, offset_ns=100)
    arrival.pop("returned")
    plan = arrival.pop("plan")
    station = plan["station"]
    data = arrival["inventory"]
    data["robot_station"] = "desk"
    candidate = dict(status="candidate", map_version="map", table_id=41, table_ref="table-b",
                     selected_goal=station["goal"].copy(), sent=False, execution_authorized=False,
                     frame_id=station["frame_id"], goal_inflation_cells=1)
    layout = dict(identity_verified=True, direction_verified=True, full_surface=True, empty_cup=True,
                  upright=True, stable=True, on_table=True, independent_of_executor=True,
                  instance_id="cup-b", table_ref="table-b", table_id=41, direction_ref="user-axis-B",
                  review_ref="review-b", object_id="cup", slot_centers_px=[[220,280],[320,280],[420,280]],
                  radius_px=15, hand="right", empty_slots=["left","right"], path_clear=True, reach_verified=True,
                  **{k:data[k] for k in ("run_id","task_id","image_sha256","clock_id","robot_station",
                                        "observation_call_id","map_version","exposure_ns")})
    layout["work_area"] = dict(profile_ref="example-right", hand="right", measurement_ref="controlled",
        table_ref=layout["table_ref"], image_sha256=data["image_sha256"], calibration_ref="cal-3",
        slot_centers_px=deepcopy(layout["slot_centers_px"]), body_xy_m=[[.7,.12],[.7,0],[.7,-.12]],
        usable_half_fov_rad=.5, error_m=.01, radius_m=.035, cup_height_m=.1, table_height_m=.75,
        table_range_m=[.7,.8], cup_range_m=[.06,.16], edge_distance_m=[.11,.12,.11],
        body_x_m=[.55,.85], body_y_m=[-.25,.25])
    first = deepcopy(data)
    first.update(robot_station="original", image_sha256="d"*64, exposure_ns=50,
                 observation_call_id="sample-view", after_call_id=None)
    first["objects"]["cup"]["bbox_xyxy"] = [190,200,250,280]
    observed = dict(deepcopy(layout), robot_station="original", observation_call_id="sample-view", table_id=29,
                    image_sha256="d"*64, exposure_ns=50, table_ref="table-a", instance_id="cup-a",
                    direction_ref="user-axis-A", review_ref="review-a", empty_slots=["center","right"])
    del observed["work_area"]
    return dict(sample=dict(layout=observed, inventory=first), candidate=candidate, plan=plan,
                arrival=arrival, layout=layout, envelope=limits(data, skill="fixed_transfer"))


def test_decision_depends_on_physical_sample_not_b_or_text(opening):
    first = review_opening(**opening)
    assert first["status"] == "review_fixed_transfer", first.get("reason")
    assert first["destination"] == "left" and first["target_px"] == [220,280]
    opening["sample"]["layout"]["slot_centers_px"].reverse()
    assert review_opening(**opening)["status"] == "paused"
    opening["sample"]["layout"]["empty_slots"] = ["left", "center"]
    second = review_opening(**opening)
    assert second["destination"] == "right" and second["target_px"] == [420,280]
    assert not second["sent"] and not second["execution_authorized"]
    opening["layout"]["slot_centers_px"] = [[120,280],[220,280],[320,280]]
    opening["layout"]["empty_slots"] = ["left","center"]
    aligned = review_opening(**opening)
    assert aligned["status"] == "already_aligned" and "skill" not in aligned
    final = dict(inventory=deepcopy(opening["arrival"]["inventory"]),layout=deepcopy(opening["layout"]))
    for row in final.values():
        row.update(observation_call_id="fresh", exposure_ns=170, image_sha256="1"*64)
    final["layout"].update(review_ref="final-review", reference_review_ref="peer",
        center_clear=True, hand_empty=True, withdrawn=True, reference_unchanged=True,
        reference_sha256=digest(opening["sample"]))
    options = {k:opening[k] for k in ("arrival","candidate","plan")}
    assert review_finish(aligned, final=final, **options)["status"] == "consistent_offline"
    final["layout"]["reference_unchanged"] = False
    assert review_finish(aligned, final=final, **options)["status"] == "paused"


@pytest.mark.parametrize("key,change", [("layout",dict(direction_verified=False)),
    ("layout", dict(instance_id="cup-a")), ("layout", dict(hand="both")),
    ("layout", dict(empty_slots=["right"])), ("layout", dict(path_clear=False)),
    ("layout", dict(robot_station="original")), ("candidate", dict(goal_inflation_cells=2)),
    ("candidate", dict(table_id=29)), ("candidate", dict(frame_id="map", grid_sha256="a"*64)),
    ("candidate", dict(selected_goal=dict(x=1.,y=2.,yaw=0)))])
def test_bad_input_never_reaches_transfer(opening, key, change):
    opening[key].update(change)
    assert review_opening(**opening)["status"] == "paused"


@pytest.mark.parametrize("change", [dict(cup_height_m=.2), dict(table_height_m=.85),
    dict(edge_distance_m=[.04,.1,.1]), dict(body_y_m=[-.25,.13]), dict(usable_half_fov_rad=.14)])
def test_grasp_centered_but_destination_or_object_outside_work_area(opening, change):
    opening["layout"]["work_area"].update(change)
    assert review_opening(**opening)["status"] == "reselect_station"


def test_departure_return_and_single_adjustment(opening):
    from scene_memory.single_cup_host import evaluate
    from scripts.review_619_single_cup import review_saved
    assert review_saved(dict(unresolved={"call_id": "original"}))["status"] == "query_original_only"
    assert evaluate(dict(opening=opening, returned={}))["status"] == "paused"
    assert evaluate(dict(opening=opening, held={}))["status"] == "paused"
    assert review_opening(**dict(opening, arrival={}))["status"] == "paused"
    assert review_opening(**dict(opening, arrival=None))["status"] == "planned"
    assert review_opening(**opening, unresolved={"call_id":"fifth"})["status"] == "query_original_only"
    opening["arrival"].pop("backend_exit")
    assert review_opening(**opening)["status"] == "await_navigation_exit"
    opening["arrival"]["capture"].pop("motion_update")
    assert review_opening(**opening)["status"] == "paused"


def test_staged_stop_then_fresh_frame_then_navigation_exit(opening):
    pytest.importorskip("agent_v1")
    from scene_memory.single_cup_host import review_in_host
    arrival = opening["arrival"]
    handoff = dict(arrival["handoff"])
    del handoff["control_events"]
    paused = review_in_host(dict(opening=dict(opening, arrival=dict(capture=arrival["capture"], handoff=handoff))))
    assert paused["report"]["status"] == "stop_confirmed"
    seen = dict(arrival)
    del seen["backend_exit"]
    partial = review_in_host(dict(opening=dict(opening, arrival=seen)), checkpoint=paused["checkpoint"])
    assert partial["report"]["status"] == "await_navigation_exit"
    ready = review_in_host(dict(opening=opening), checkpoint=partial["checkpoint"])
    assert ready["report"]["status"] == "review_fixed_transfer"
    opening["layout"]["review_ref"] = "different-frame-review"
    with pytest.raises(ValueError):
        review_in_host(dict(opening=opening), checkpoint=partial["checkpoint"])


def test_adjustment_restart_requires_a_new_dispatch_and_different_observation(opening, field20):
    pytest.importorskip("agent_v1")
    from scene_memory.single_cup_host import review_in_host

    first = deepcopy(opening)
    raw = handoff_case(field20, offset_ns=65)
    raw.pop("returned")
    data = raw["inventory"]
    data["robot_station"] = "desk"
    old_hash = data["image_sha256"]
    assert old_hash != "6"*64
    old_call = data["observation_call_id"]
    # Generate a distinct earlier dispatch in the controlled record, including controller epoch.
    raw = json.loads(json.dumps(raw).replace('"nav-2"', '"nav-1"').replace('"dispatch"', '"prior"')
                     .replace("boot-9", "boot-8").replace(old_hash, "6"*64).replace('"'+old_call+'"', '"old-view"'))
    first.update(plan=raw.pop("plan"), arrival=raw)
    data = raw["inventory"]
    data["objects"]["cup"]["bbox_xyxy"] = [370,200,430,280]
    first["layout"].update(exposure_ns=data["exposure_ns"], image_sha256=data["image_sha256"],
                           observation_call_id="old-view", slot_centers_px=[[300,280],[400,280],[500,280]])
    first.update(envelope=limits(data, skill="fixed_transfer"), adjustment=dict(
        empty_hands=True, fixed_window_open=False, transport_socket_exists=False, interlock=False,
        nav_idle=True, observation_call_id="old-view", image_sha256=data["image_sha256"],
        station_id="desk", calibration_ref="cal-3", clearance_refs={"turn-right":"sweep"},
        intrinsics=[600.,600.,320.,240.], prediction_error_px_m=[1.,.01],
        optical_to_body_m=[[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]]))
    before = review_in_host(dict(opening=first))
    old = before["report"]
    assert old["status"] == "review_adjustment", old.get("reason")
    move = dict(advice=old, advice_sha256=digest(old), clock_id=data["clock_id"],
                source_ref="recorded-move", movement_call_id="pulse-1", ended_ns=92,
                reply=dict(status="completed", direction="turn-right", velocity=[0.,0.,-.30],
                           duration_s=.30, stop_verified=False))
    assert review_opening(**first, previous_move=move)["status"] == "paused"
    after = review_in_host(dict(opening=dict(opening, previous_move=move)), checkpoint=before["checkpoint"])
    assert after["report"]["status"] == "review_fixed_transfer", after["report"].get("reason")
    move["reply"]["status"] = "unknown"
    assert review_opening(**opening, previous_move=move)["status"] == "query_original_only"


def fixed_packets(advice):
    parent = dict(run_id="r", task_id="fixed", call_id="original-fixed-call",
                  step_id="move", plan_version=1, scene_version=2)
    root = transfer_id(parent)
    link = dict(parent=parent, approval_id="approval", noun="cup", granted=True,
                **{k:advice[k] for k in ("run_id","task_id","hand","operation_call_id","instance_id",
                                         "observation_sha256","destination","plan_sha256")},table_ref="table-b")

    def packet(action):
        p = pixel_case(action)
        view, region = p["view"], p["region"]
        i = 1 if action=="grasp" else 2
        fields = dict(observation_call_id=f"{root}.view{i}",after_call_id=None if i==1 else root+".grasp")
        view["capture"].update(fields)
        obs = view["observation"]
        obs["data"].update(fields)
        obs.update(after_call=fields["observation_call_id"],target_call_id=fields["after_call_id"])
        region.update(slot_id="center" if i==1 else advice["destination"], instance_id="cup-b",
                      table_ref="table-b", identity_verified=True, identity_review_ref="cup-review",
                      direction_verified=True, observation_sha256=advice["observation_sha256"],
                      slot_centers_px=[[340,220],[400,220],[460,220]],registration_ref="close-up",center_error_px=2.)
        return p
    return link,packet


def test_project_both_children_only_with_same_cup_and_independent_hold(opening, record_property):
    advice = review_opening(**opening)
    link, packet = fixed_packets(advice)
    a = propose_child(advice,link=link,packet=packet("grasp"))
    assert a["status"] == "preview", a
    assert a["frame"]==80003 and not a["sent"]
    held = dict(call_id=a["request"]["call_id"], parent=link["parent"],completed=True,
                holding_arms=True,hand="right",frame=a["frame"],instance_id="cup-b",
                lifted=True,independent_of_executor=True,pending=False,review_ref="held",
                request_sha256=a["request_sha256"])
    b = propose_child(advice,link=link,packet=packet("place"),previous=a,held=held)
    assert b["status"] == "preview", b
    assert b["frame"]==80005 and not b["sent"]
    auto = packet("place")
    del auto["region"]["slot_id"], auto["region"]["bbox_xyxy"]
    for side, x in (("left", 340), ("right", 460)):
        opening["sample"]["inventory"]["objects"]["cup"]["bbox_xyxy"] = [190,200,250,280] if x == 340 else [390,200,450,280]
        opening["sample"]["layout"]["empty_slots"] = ["center", "right" if x == 340 else "left"]
        selected = review_opening(**opening)
        parent, _ = fixed_packets(selected)
        child = propose_child(selected, link=parent, packet=packet("grasp"))
        placed = propose_child(selected, link=parent, packet=auto, previous=child, held=held)
        assert selected["destination"] == side and placed["request"]["x"] == x, placed
    wrong = packet("place")
    wrong["region"]["slot_centers_px"].reverse()
    assert propose_child(advice,link=link,packet=wrong,previous=a,held=held)["status"] == "paused"
    for change in (dict(instance_id="cup-a"), dict(lifted=False),dict(pending=True)):
        assert propose_child(advice,link=link,packet=packet("place"),previous=a,
                             held=dict(held,**change))["status"] == "paused"
    record_property("single_cup_proposals",json.dumps(dict(source="controlled",destination=advice["destination"],
        grasp=a["pixel"],place=b["pixel"],lines=[a["line_sha256"],b["line_sha256"]],sent=False)))


def test_native_topagent_reopen_and_hold(opening, record_property):
    pytest.importorskip("agent_v1")
    from scene_memory.single_cup_host import review_in_host
    before = review_in_host(dict(opening=dict(opening, arrival=None)))
    assert before["report"]["status"] == "planned"
    saved = json.loads(json.dumps(before["checkpoint"]))
    data = dict(opening=opening)
    review = review_opening(**opening)
    link, packet = fixed_packets(review)
    data.update(link=link,grasp=packet("grasp"))
    after = review_in_host(data,checkpoint=saved)
    assert after["report"]["status"] == "grasp_preview"
    assert after["restored"] and after["external_sends"] == 0
    with pytest.raises(ValueError,match="reopen_original_only"):
        review_in_host(data,checkpoint=after["checkpoint"])
    a = after["report"]["proposals"][0]
    held = dict(call_id=a["request"]["call_id"], parent=link["parent"],completed=True,
                holding_arms=True,hand="right",frame=a["frame"],instance_id="cup-b",
                lifted=True,independent_of_executor=True,pending=False,review_ref="held",
                request_sha256=a["request_sha256"])
    pair = review_in_host(dict(data,held=held,place=packet("place")),checkpoint=after["checkpoint"])
    assert pair["report"]["status"] == "pair_preview"
    data["opening"]["unresolved"] = dict(call_id="submit")
    assert review_in_host(data, checkpoint=after["checkpoint"])["report"]["status"] == "query_original_only"
    opening["sample"]["layout"]["slot_centers_px"].reverse()
    with pytest.raises(ValueError,match="different_opening"):
        review_in_host(data,checkpoint=saved)
    record_property("native_single_cup",json.dumps(dict(entry=after["host_entry"],
        restored=pair["restored"],status=pair["report"]["status"],sent=pair["sent"])))
