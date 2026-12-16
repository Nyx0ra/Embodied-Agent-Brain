"""Analytical task 01 and 04 inputs for a persistent offline rehearsal."""
from scene_memory.v6_log import GOALS, MISSING_WATER_REGION, digest
from scripts.fixture_619_modules import _action, profile as desk_profile


_REGION = "zone-C"
_ANSWER = "靠窗区"


def profile(task):
    if task not in ("01", "04"):
        raise ValueError("expected task 01 or 04")
    owner = dict(session_id="fixture", robot_id="offline", clock_id="example_clock",
                 tools={skill: "test." + skill for skills in GOALS[task].values() for skill in skills})
    if task == "01":
        return dict(owner, regions={_REGION: [_ANSWER]},
                    layout=dict(sofa_id="sofa", desk_id="brown", entry_id="door", screen_ids=["A", "B"],
                                seat_slots=["inner", "middle", "outer"], edge_slots=["edge-1", "edge-2", "edge-3"],
                                drink_kind="water_bottle"))
    home = dict(desk_profile()["desk"], station_id="home")
    tables = {role: dict(table_id=role, coordinate_frame=role + "-local", bounds_m=[0, 0, 1, 1])
              for role in ("home", "small", "long")}
    return dict(owner, home=home, tables=dict(tables, map_version=home["map_version"], unit="m",
                                              cup_ids=dict(blue="b", white="w")))


def _sequence(call_id):
    return int(call_id.rsplit(".", 1)[1])


def _frame(task, seq):
    return f"fixture-{task}-frame-{seq:03d}"


def _view(task, packet, clock):
    req = packet["request"]
    seq = _sequence(req["call_id"])
    frame = _frame(task, seq)
    time = 100 * seq
    scope = {k: req[k] for k in ("task_id", "call_id", "subgoal_id", "after_call", "scene_version")}
    return dict(scope, run_id=packet["run_id"], frame_id=frame, frame_seq=seq, session="synthetic", usable=True,
                method="independent_observation", verified=True, clock_id=clock, interval_s=[time, time + .1],
                source_ref="view-" + frame)


def _cup_view(view, req, tables):
    frame, fields = view["frame_id"], req["fields"]
    if fields == ["bowl_ready"]:
        view["bowl"] = dict(call_id=req["after_call"], frame_ref=frame, source_ref="bowl-" + frame,
                            independent_of_executor=True, verified=True, ready=True)
        return view
    departure = req["subgoal_id"] == "retrieve" and req["kind"] == "observe"
    role = next((role for role in ("long", "small") if role + "_cups" in fields), "home")
    colors = {"home": ["white"], "long": [], "small": ["blue"]}[role] if departure else ["white", "blue"]
    registry = tables["cup_ids"]
    station = {k: tables[role][k] for k in ("table_id", "coordinate_frame")}
    view.update(station, unit=tables["unit"], map_version=tables["map_version"], table_verified=True,
                inventory_complete=True, cups=[
                    dict(id=registry[color], color=color, frame_ref=frame, color_confirmed=True,
                         support_verified=True, occluded=False, identity_method="physical_marker",
                         identity_ref=f"{frame}-{color}", identity_verified=True,
                         xy_m=[.2 + .4 * i, .3], radius_m=.05, xy_error_m=.01)
                    for i, color in enumerate(colors)])
    values = dict(carry_allowed=True, other_unchanged=True, returned_same_cup=True, audience_ready=True,
                  bowl_ready=True, tilted=True, returned=True, correct_cup=True)
    view["independent"] = {key: values[key] for key in fields if key in values}
    if "cup_empty" in fields:
        view["contents"] = dict(frame_ref=frame, id=registry["blue"], verified=True,
                                interior_visible=True, source_ref="inside-" + frame, empty=True)
    if "used_cup_id" in fields:
        view["action_identity"] = dict(call_id=req["after_call"], id=registry["blue"], verified=True,
                                       source_ref="action-identity-" + frame)
    return view


def _guest_view(view, req, layout, state):
    verified = len(state["verified"])
    seat_effect = "seat_stable" in req["fields"]
    water_effect = "water_stable" in req["fields"]
    seats = min(3, verified) + int(seat_effect)
    waters = max(0, verified - 3) + int(water_effect)
    frame = view["frame_id"]
    values = dict(aisle_clear=True, center_clear=True, last_blocks_water=False, water_space_free=True)
    if waters or (state["receipt"] or {}).get("region") == _REGION:
        values["water_region"] = _REGION
    item = dict(frame_ref=frame, occluded=False, stable=True, identity_method="physical_marker",
                identity_verified=True)
    view.update(layout=layout, seats_visible=True, drinks_visible=True,
                conditions=dict(frame_ref=frame, source_ref="path-" + frame, verified=True, values=values),
                chairs=[dict(item, id=f"c{i}", identity_ref=f"chair-{i}", color="black", empty=True,
                             wheeled=True, aligned_behind=True, rear_access_clear=True, faces="A",
                             slot=slot if i < seats else "staging") for i, slot in enumerate(layout["seat_slots"])],
                drinks=[dict(item, id=f"w{i}", identity_ref=f"water-{i}", upright=True, kind="water_bottle",
                             region_id=_REGION, slot=slot if i < waters else "supply")
                        for i, slot in enumerate(layout["edge_slots"])])
    if seat_effect or water_effect:
        moved = view["chairs"][seats-1] if seat_effect else view["drinks"][waters-1]
        action = req["after_call"]
        view["effect"] = dict(verified=True, independent_of_executor=True, hands_clear=True,
                              run_id=view["run_id"], task_id=req["task_id"], protected_stationary=True,
                              before=_frame("01", _sequence(action)-1), after=frame, action_id=action,
                              item_id=moved["id"], destination_id=moved["slot"], source_ref="proof-" + frame)
    return view


def sample(task, state):
    """Build the next synthetic module input from the public request and receipt."""
    packet = state["packet"]
    req = packet["request"]
    owner = profile(task)
    if req["kind"] == "skill_preview":
        batch = _action(state, owner)
        tool = batch["tool_events"]
        args = tool["started"]["payload"]["arguments"]
        if task == "01":
            n = len(state["verified"])
            args["item_id"] = f"c{n}" if n < 3 else f"w{n-3}"
        elif req["skill"] != "stage_bowl":
            args["item_id"] = owner["tables"]["cup_ids"][req["target"]]
        tool["binding"]["arguments_sha256"] = digest(args)
        return batch
    if task == "01" and req["kind"] == "paused" and req["reason"] == MISSING_WATER_REGION:
        return dict(clarification=dict(packet["clarification_anchor"], text=_ANSWER))
    if req["kind"] not in ("observe", "verify_effect"):
        raise ValueError("unexpected task 01 or 04 fixture request: " + req["kind"])
    view = _view(task, packet, owner["clock_id"])
    if task == "04":
        return dict(view=_cup_view(view, req, owner["tables"]))
    return dict(view=_guest_view(view, req, owner["layout"], state))
