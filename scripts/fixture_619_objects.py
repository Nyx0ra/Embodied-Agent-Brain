"""Synthetic task instructions and objects for the portable five-chain tests."""
from scene_memory.box_outcome import BOX_CHECKS

INSTRUCTIONS = (
    "Set up three seats and water for the meeting.",
    "Match the demo table and clear the old table when free.",
    "Put away the bowl, discard the carton, then move the empty box.",
    "Return the borrowed cup for the demonstration.",
    "Shelve the bowl, move the box and stage the blue cup.",
)


def examples(instruction):
    scope = dict(task_id="fixture-05", scene_version="fixture-map-v1")
    state = dict(**scope, synthetic=True, real_dispatch_authorized=False, instruction=instruction,
                 protected_object_ids=["cup-2"], bindings={"bowl-1": "碗", "shelf-2": "置物架第二层",
                 "box-1": "空箱", "mat-1": "地垫", "desk-1": "棕色桌", "zone-1": "棕色桌中央",
                 "cup-1": "蓝杯", "cup-2": "白杯"}, source="synthetic_fixture",
                 progress=[
                     dict(seq=1, subgoal_id="g1", call_id="a1", item="bowl-1", destination="shelf-2",
                          status="verified_done", checks={"on_second_shelf": True, "stable": True,
                                                         "hands_withdrawn": True}, evidence_ref="fixture:e1"),
                     dict(seq=2, subgoal_id="g2", call_id="a2", item="box-1", destination="mat-1",
                          status="verified_done", checks=dict.fromkeys(BOX_CHECKS, True), evidence_ref="fixture:e2"),
                     dict(seq=3, subgoal_id="g2", related_call_id="a2", control_released=True,
                          stopped=True, receiver_accepted=True, evidence_ref="fixture:e3"),
                     dict(seq=4, subgoal_id="g3", call_id="a3", station="desk-1", settled=True,
                          control_ready=True, evidence_ref="fixture:e4")],
                 pending=dict(subgoal_id="g3", item="cup-1", destination="zone-1", status="pending"),
                 facts=dict(zone_id="zone-1", previously_occluded_by="box-1",
                            invalidated_by="a2", clear_for_placement=None, reason="no_post_move_view",
                            white_cup_reference="fixture:initial-cup-2"),
                 remaining_observations=2)
    alternatives = []
    for full, cable, clear, reason in ((True, False, True, "visible_clear"),
                                      (True, True, False, "cable_in_zone"),
                                      (False, None, None, "partial_occlusion")):
        alternatives.append(dict(**scope, subgoal_id="g3", call_id="o1", related_call_id="a2",
                                 seq=5, after_station_call_id="a3", source="synthetic_fixture",
                                 frame_ref="fixture:frame-5", fresh_after_settle=True, desk_id="desk-1",
                                 zone_id="zone-1", full_zone_visible=full, cable_in_zone=cable,
                                 clear_for_placement=clear, reason=reason,
                                 cups=[dict(id="cup-1", color="blue", position="right", confirmed=True),
                                       dict(id="cup-2", color="white", position="right", confirmed=True,
                                            unchanged_from="fixture:initial-cup-2")]))
    return state, alternatives


def cup_history(instruction):
    scope = dict(task_id="fixture-04", scene_version="fixture-map-v1", source="synthetic_fixture",
                 synthetic=True, real_dispatch_authorized=False)
    history = [dict(**scope, instruction=instruction, subgoal_id="g1", call_id="o1", seq=1,
                    desk_id="desk-1", original_cups=["blue", "white"], visible_cups=colors,
                    cup_area_visibility="full" if colors else "occluded")
               for colors in (["white"], ["blue"], [])]
    current = dict(**scope, subgoal_id="g2", call_id="o2", seq=2, desk_id="desk-1",
                   assistance="manual_return", cup_area_visibility="full",
                   observed=[dict(id="cup-1", label="blue cup", position="left", empty=True),
                             dict(id="cup-2", label="white cup", position="right", empty=True),
                             dict(id="bowl-1", label="pink bowl", position="center")])
    return history, current
