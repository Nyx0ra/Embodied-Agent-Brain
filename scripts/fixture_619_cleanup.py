"""Synthetic observations and receipts for the third 619 instruction."""

from scripts.fixture_619_chain import Chain


def cleanup_attempt(*, drawer="open", empty=True):
    if drawer not in ("open", "closed", "manual"):
        raise ValueError("unsupported starting drawer")
    c = Chain(3, desk_id="desk-1", drawer_id="drawer-1", cabinet_id="cabinet-1",
              bin_id="bin-1", mat_id="mat-1", zone_id="under-box",
              protected_object_ids=["monitor-1", "keyboard-1"])
    bowl = dict(id="bowl-1", kind="bowl")
    carton = dict(id="carton-1", kind="carton", color="white", size="small")
    box = dict(id="box-1", kind="box", size="large")
    drawer_view = dict(station="drawer", drawer_id="drawer-1", drawer_open=True,
                       desk_id="desk-1", bowl_id="bowl-1", space_for_bowl=True)
    initial = c.view(**dict(drawer_view, drawer_open=drawer == "open"),
                     inventory=[bowl, carton, box], inventory_visible=True,
                     zone_id="under-box", occluded_by="box-1",
                     equipment_ids=["monitor-1", "keyboard-1"])
    if drawer == "closed":
        c.act("open_drawer", "drawer-1", "cabinet-1")
        c.view(**drawer_view)
    elif drawer == "manual":
        c.view(**drawer_view, assistance="manual_open")
    c.act("store_bowl", "bowl-1", "drawer-1")
    c.view(**drawer_view, bowl_inside=True, bowl_stable=True, hands_clear=True)
    c.act("close_drawer", "drawer-1", "cabinet-1")
    c.view(station="drawer", drawer_id="drawer-1", bowl_id="bowl-1", desk_id="desk-1",
           drawer_open=False, bowl_retained=True)

    bin_view = dict(station="bin", desk_id="desk-1", bin_id="bin-1", box_id="box-1")
    c.view(**bin_view, carton=carton, box_on_table=True, stance_stable=True,
           pedal_reachable=True, turn_clear=True)
    c.act("discard_carton", "carton-1", "bin-1")
    c.view(**bin_view, carton_id="carton-1", box_on_table=True, carton_intact=True,
           phases=["grasped", "turned", "pedal_down", "lid_open", "carton_released",
                   "pedal_up", "lid_closed", "balanced"],
           carton_in_bin=True, lid_closed=True, pedal_released=True, stance_stable=True)

    mat_view = dict(station="mat", desk_id="desk-1", mat_id="mat-1", bin_id="bin-1")
    c.view(**mat_view, box=box, box_on_table=True, box_empty=empty, contents_visible=True,
           mat_clear=True, mat_fits=True, pedal_outside_landing=True)
    if empty is True:
        c.act("move_box", "box-1", "mat-1")
        c.view(**mat_view, box_id="box-1", off_table=True, both_hands_released_and_withdrawn=True,
               held_with_both_hands=True, stable_before_release=True,
               stable_on_floor=True, inside_floor_zone=True, pedal_clear=True)
        c.view(station="desk", desk_id="desk-1", zone_id="under-box", previously_occluded_by="box-1",
               returned_and_settled=True, zone_visible=True, desk_clear=True, box_id="box-1",
               mat_id="mat-1", box_on_mat=True, drawer_id="drawer-1", drawer_open=False,
               bowl_id="bowl-1", bowl_retained=True, equipment_reference=initial["frame_ref"],
               equipment_unchanged={"monitor-1": True, "keyboard-1": True})
    return c.data()


def cleanup_cases():
    yield "drawer_open", cleanup_attempt()
    yield "robot_open", cleanup_attempt(drawer="closed")
    yield "manual_open", cleanup_attempt(drawer="manual")
    yield "box_not_empty", cleanup_attempt(empty=False)
