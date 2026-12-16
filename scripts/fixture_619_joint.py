"""Additional synthetic observations for offline comparisons, never field data."""
from copy import deepcopy
from scripts.fixture_619_effects import desk_attempt


def placement_policy():
    policy = desk_attempt()[0]["placement_policy"]
    policy["white_start"].update(id="white-1", frame_ref="sim-001")
    return policy


def desk_measurement(*, placed=False):
    terminal = desk_attempt()[2][-1]
    blue, white = terminal["cups"]
    blue["id"], white["id"] = "blue-1", "white-1"
    view = dict(frame_id="desk-1/local", fresh_after_settle=True,
                full_zone_visible=True, cable_in_zone=False, cups=[blue, white])
    if placed:
        view.update(independent_of_executor=True, protected_stationary=True)
    else:
        # The blue cup is still on the right; clearance describes the destination.
        blue["xy_m"] = [.23, .12]
        view.update(receiver_accepted=True, returned_to_desk=True, settled_at_desk=True,
                    clearance_m=.10, clearance_error_m=.005)
    return view


def supplement(task, call, task_id, *, white=False):
    """Indexed by the original task and input call number, independent of host decisions."""
    if task == "05":
        if call == 4:
            return dict(contents_visible=True)
        if call == 7:
            return dict(desk_measurement(), box_call_id=task_id + ".005")
        if call == 9:
            return desk_measurement(placed=True)
    if task == "04":
        target, other = ("white", "blue") if white else ("blue", "white")
        ids = {"blue": "cup-b", "white": "cup-w"}
        if call == 1:
            return dict(home_ids={other: ids[other]})
        if call == 3:
            return dict(cup_empty=True, small_ids={target: ids[target]})
        if call in (5, 8):
            return dict(home_ids=ids, used_cup_id=ids[target], protected_cup_id=ids[other])
        if call == 6:
            return dict(home_ids=ids, empty_cup_id=ids[target], protected_cup_id=ids[other])
    return {}


def water_rows():
    """Fixed, independently specified continuation after the three seat receipts."""
    base = dict(seated=3, faces_screen=True, center_clear=True, aisle_clear=True,
                last_blocks_water=False, free_chair=False, water_available=True,
                water_region="zone-C", water_space_free=True)
    yield "observe", dict(base, waters=0)
    for n in (1, 2, 3):
        yield "place_water", dict(status="completed", stopped=True, returned=True)
        yield "verify_effect", dict(waters=n, water_stable=True, center_clear=True,
                                    aisle_clear=True, water_placed_region="zone-C")
        yield "observe", dict(base, waters=n)


def reply_for(request, data, frame_seq):
    """Bind a supplied measurement to its transport envelope without copying expectations."""
    reply = {k: request[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version")}
    if request["kind"] == "skill_preview":
        reply.update(data)
    else:
        reply.update(after_call=request["after_call"], frame_id=f"joint-{frame_seq}",
                     frame_seq=frame_seq, session="synthetic", usable=True, facts=deepcopy(data))
    return reply
