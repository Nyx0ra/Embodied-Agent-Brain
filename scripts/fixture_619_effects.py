"""Synthetic inputs for offline 619 reviews. All tolerances here are examples only."""

from copy import deepcopy

from scripts.fixture_619_objects import INSTRUCTIONS, cup_history, examples


def _scope(checkpoint):
    return dict(task_id=checkpoint["task_id"], scene_version=checkpoint["scene_version"],
                synthetic=True, real_dispatch_authorized=False, source="synthetic_fixture",
                desk_id="desk-1")


def _receipt(scope):
    return dict(scope, status="completed", stopped=True, control_released=True, receiver_accepted=True)


def desk_attempt():
    state, views = examples(INSTRUCTIONS[4])
    state["placement_policy"] = dict(
        frame_id="desk-1/local", zone_bounds_m=[-.12, -.12, .12, .12], blue_radius_m=.04,
        grasp_clearance_m=.06, target_yaw_rad=0., target_yaw_tolerance_rad=.2,
        white_translation_tolerance_m=.015, white_yaw_tolerance_rad=.15,
        white_start=dict(id="cup-2", xy_m=[.35, .2], yaw_rad=0., xy_error_m=.001, yaw_error_rad=.01,
                         frame_ref=state["facts"]["white_cup_reference"]))
    scope = dict(_scope(state), zone_id="zone-1", subgoal_id="g3")
    receipt = dict(_receipt(scope), event="place", seq=6, call_id="a4", related_call_id="o1", item="cup-1")
    blue = dict(id="cup-1", color="blue", confirmed=True, xy_m=[0., 0.], yaw_rad=0., xy_error_m=.001,
                yaw_error_rad=.01, stable=True, gripper_clear=True, clearance_m=.1, clearance_error_m=.005)
    white = dict(id="cup-2", color="white", confirmed=True, xy_m=[.35, .2], yaw_rad=0.,
                 xy_error_m=.001, yaw_error_rad=.01)
    terminal = dict(scope, event="placement_view", seq=7, call_id="o2", related_call_id="a4",
                    frame_ref="fixture:terminal", frame_id="desk-1/local", fresh_after_settle=True,
                    independent_of_executor=True, full_zone_visible=True, cable_in_zone=False,
                    cups=[blue, white], protected_stationary=True)
    return state, views[:1], [receipt, terminal]


def cup_attempt(*, manual=False, white=False):
    history, current = cup_history(INSTRUCTIONS[3])
    # Both counterfactuals share the same slot map and post-return observation.
    start = dict(history[int(white)], bowl_id="bowl-1",
                 cup_slots={"blue": dict(id="cup-1", position="left"),
                            "white": dict(id="cup-2", position="right")})
    scope = _scope(start)
    item = "cup-2" if white else "cup-1"
    receipt = dict(_receipt(scope), item_id=item)
    view = dict(scope, fresh_after_settle=True, independent_of_executor=True, stable=True,
                hands_clear=True, protected_stationary=True, cup_area_visibility="full",
                observed=deepcopy(current["observed"]))
    events = []
    if manual:
        observations = [current]
    else:
        start["search_desks"] = {"long": "L", "small": "S"}
        long = dict(scope, desk_id="L", seq=2, subgoal_id="search", call_id="o2",
                    cup_area_visibility="full", observed=[])
        small = dict(long, desk_id="S", call_id="o3", seq=3, observed=[deepcopy(current["observed"][int(white)])])
        observations = [long, small]
        events.append(dict(receipt, event="retrieve", call_id="r", related_call_id="o3", seq=4,
                           from_desk_id="S", grasped_before_walk=True, held_in_transit=True,
                           settled_before_release=True, released=True))
    events.extend([
        dict(deepcopy(view), event="cup_view", seq=5, call_id="v", related_call_id="o2" if manual else "r",
             frame_ref="after-return", pour_space_clear=True),
        dict(receipt, event="pour", seq=6, call_id="p", related_call_id="v", receiver_id="bowl-1"),
        dict(view, event="pour_view", seq=8, call_id="f", related_call_id="p", frame_ref="end",
             tilt_frame_ref="tilt", tilt_seq=7, tilted_item_id=item, tilt_toward_id="bowl-1", upright=True),
    ])
    return start, observations, events
