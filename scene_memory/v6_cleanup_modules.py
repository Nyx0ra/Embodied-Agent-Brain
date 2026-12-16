"""Join task 03 observations with bound module records before V6 consumption."""

from copy import deepcopy

from .action_evidence import _id
from .desk_placement import _vector
from .v6_cleanup_guard import _history
from .v6_log import _matches, _require


_TARGETS = {"open_drawer": "drawer", "put_bowl": "bowl", "close_drawer": "drawer",
            "discard_white_carton": "white_carton", "move_box": "empty_box"}
_OBJECTS = {"drawer", "bowl", "white_carton", "empty_box", "bin", "mat", "zone"}
_DRAWER = {"drawer_id": "drawer", "bowl_id": "bowl"}
_BIN = {"carton_id": "white_carton", "bin_id": "bin", "box_id": "empty_box"}
_BOX = {"box_id": "empty_box", "mat_id": "mat"}


def configure(profile):
    """Register the task's concrete instances from the owner profile."""
    objects = profile.get("objects")
    _require(isinstance(objects, dict) and objects.keys() == _OBJECTS | {"equipment_ids"}
             and isinstance(objects["equipment_ids"], list) and objects["equipment_ids"],
             "invalid cleanup object registry")
    ids = [objects[k] for k in _OBJECTS] + objects["equipment_ids"]
    _require(all(map(_id, ids)) and len(set(ids)) == len(ids), "invalid or colliding cleanup instance IDs")


def bind_item(settings, profile, scope, arguments):
    """Bind the native item to the independently observed instance of this preview."""
    role = _TARGETS.get(scope["skill"])
    source = settings.get("cleanup_item_input")
    keys = ("run_id", "task_id", "scene_version", "subgoal_id")
    _require(role == scope["target"] and role in _OBJECTS
             and _matches(source, **{k: scope[k] for k in keys})
             and source["items"].get(role) == profile["objects"][role] == arguments.get("item_id"),
             "execution targeted an unobserved or incorrect cleanup item")


def _independent_sources(settings, view):
    consumed = set(settings.get("cleanup_process_refs", ())) | set(settings.get("module_tool_refs", ()))
    consumed.update(settings.get("return_refs", ()))
    consumed.update(r["source_ref"] for item in settings.get("execution_feedback", {}).values()
                    for r in item["records"])
    _require(view["source_ref"] not in consumed, "cleanup image reuses execution or process evidence")
    consumed.update(settings.get("sensor_refs", ()))
    consumed.add(view["source_ref"])
    return consumed


def _reserve(item, used):
    _require(isinstance(item, dict) and _id(item.get("source_ref")) and item["source_ref"] not in used,
             "cleanup observation lacks a distinct independent source")
    used.add(item["source_ref"])
    return item["source_ref"]


def _return_context(port, incoming, profile, settings, req, view, used):
    from .v6_modules import _confirmed, _return_trip

    _, _, effects, _ = _history(port.run.state)
    call = req["after_call"]
    landing = effects.get(call)
    _require(landing is not None, "cleanup return requires a verified landing observation")
    lower = settings["cleanup_sources"][landing["frame_id"]]["upper_s"]
    trip = incoming.pop("return_trip", None)
    _require(isinstance(trip, dict) and trip.keys() == {"arrival", "StopMove", "BalanceStand"},
             "cleanup return requires navigation and both stop records")
    correlation = trip["arrival"]["correlation"]
    trip_refs = {correlation["source_ref"], trip["StopMove"]["source_ref"], trip["BalanceStand"]["source_ref"]}
    _require(len(trip_refs) == 3 and not trip_refs & (used - set(settings.get("return_refs", ()))),
             "return navigation or stop reuses independent cleanup evidence")
    receiver = _confirmed(settings["execution_feedback"][call], "receiver_accepted")
    scope = dict(run_id=port.run_id, task_id=req["task_id"], box_call_id=call, desk_id=profile["desk_id"])
    records, stop = _return_trip(settings, profile, scope, receiver, trip, lower_s=lower)
    _require(view["exposure_s"][0] > stop["interval_s"][1], "cleanup return image predates BalanceStand")
    used.update(trip_refs)
    return correlation, records["returned_to_desk"]["interval_s"][1], stop


def _events(view, settings, req, profile, used, returning):
    from .v6_alignment import _convert_interval
    from .v6_modules import _confirmed, _interval

    records = view.get("events", [])
    _require(isinstance(records, list), "invalid cleanup process events")
    if records and not returning:
        _require(req["kind"] == "verify_effect" and req["subgoal_id"] in ("discard", "box"),
                 "unexpected cleanup process events")
        entry = settings["execution_feedback"][req["after_call"]]
        begin = _confirmed(entry, "control_accepted")["interval_s"][1]
        finish = _confirmed(entry, "control_released")["interval_s"][0]
        arrived_at = _confirmed(entry, "arrived")["interval_s"][1] if req["subgoal_id"] == "box" else None
    for item in records:
        ref = _reserve(item, used)
        _require(_id(item.get("clock_id")), "cleanup process event lacks its original clock")
        if item.get("interval_s") is not None:
            bound = _interval(profile, item["clock_id"], item["interval_s"], ref)
            if returning:
                corr, arrived, stop = returning
                _require(_matches(item, navigation_call_id=corr["navigation_call_id"],
                                  navigation_source_ref=corr["source_ref"]), "return observation belongs to another navigation")
                if item["kind"] == "settled":
                    _require(item.get("stop_source_ref") == stop["source_ref"] and stop["interval_s"][1] < bound[0],
                             "independent settling observation is not after the matching BalanceStand")
                else:
                    _require(arrived < bound[0], "independent return observation predates measured arrival")
            else:
                _require(begin < bound[0] <= bound[1] < finish, "cleanup process is outside the executed control window")
                if arrived_at is not None and item["kind"] in ("contact", "stable", "release", "withdraw"):
                    _require(arrived_at < bound[0], "cleanup landing process predates measured mat arrival")
            if item["kind"] == "continuous_two_hand_hold":
                bound = _convert_interval(item["interval_s"], source_clock_id=item["clock_id"],
                                          clock_id=profile["clock_id"], alignment=profile.get("alignment"),
                                          source_ref=ref, inner=True)
            item["interval_s"] = bound
        item["clock_id"] = profile["clock_id"]


def prepare(port, incoming, profile):
    """Normalize independently observed identities and times for accept_cleanup_view."""
    from .v6_modules import _interval

    state = port.run.state
    settings, req = state["guard_config"], state["pending"]
    view = deepcopy(incoming["view"])
    raw = view["interval_s"]
    _require("exposure_s" not in view or (_vector(view["exposure_s"], 2) and view["exposure_s"] == raw),
             "cleanup image has conflicting exposure bounds")
    exposure = _interval(profile, view["clock_id"], raw, view["source_ref"])
    view.update(interval_s=exposure, exposure_s=exposure, clock_id=profile["clock_id"])
    objects = profile["objects"]
    goal, kind = req["subgoal_id"], req["kind"]
    returning = goal == "box" and "equipment_reference" in req["fields"]
    ids = _DRAWER if goal == "drawer" else _BIN if goal == "discard" else _BOX
    if goal == "box" and kind == "observe":
        ids = dict(ids, zone_id="zone")
        ids.update(_DRAWER if returning else {"bin_id": "bin"})
    observed = view["observed"]
    _require(_matches(observed, **{k: objects[v] for k, v in ids.items()}), "cleanup observation has unbound instances")
    if goal == "box" and kind == "observe" and not returning:
        equipment = observed.get("equipment_ids")
        _require(isinstance(equipment, list) and all(map(_id, equipment))
                 and len(equipment) == len(objects["equipment_ids"]) and set(equipment) == set(objects["equipment_ids"]),
                 "cleanup equipment inventory differs from the registered instances")
    used = _independent_sources(settings, view)
    prior = set(used)
    if "control" in view:
        control = view["control"]
        ref = _reserve(control, used)
        span = _interval(profile, control["clock_id"], control["interval_s"], ref)
        lower = max((row["upper_s"] for row in settings.get("cleanup_sources", {}).values()), default=-1)
        _require(lower < span[0] and span[1] <= exposure[1], "cleanup control confirmation is outside the pre-action window")
        control.update(clock_id=profile["clock_id"], interval_s=span)
    context = _return_context(port, incoming, profile, settings, req, view, used) if returning else None
    _events(view, settings, req, profile, used, context)
    if "equipment" in view:
        _require(isinstance(view["equipment"], dict) and view["equipment"].keys() <= set(objects["equipment_ids"]),
                 "unregistered cleanup equipment comparison")
        for item in view["equipment"].values():
            _reserve(item, used)
    refs = settings.setdefault("cleanup_process_refs", [])
    refs.extend(sorted(used - prior - set(settings.get("return_refs", ()))))
    if kind == "observe" and not returning:
        settings["cleanup_item_input"] = dict(run_id=port.run_id, task_id=req["task_id"],
                                              scene_version=req["scene_version"], subgoal_id=goal,
                                              items={role: observed[key] for key, role in ids.items()})
    for key in ids.keys() - set(req["fields"]):
        del observed[key]  # Module-only instance bindings are outside the public V6 fact schema.
    incoming["view"] = view
