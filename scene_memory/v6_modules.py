"""Read-only module input paths for the five chains. All associations come from the owner.

No devices, dispatch, generated timestamps or inference of physical success.
"""
from .action_evidence import _id
from .desk_placement import _number, _vector
from .handoff_review import pose_errors
from .v6_feedback import feedback_needs
from .v6_navigation import _navigation, _ns, _seconds_bounds, arrival
from .v6_log import GOALS, _matches, _require, digest


def _guest_settings(profile):
    from .guest_setup import _Issue, _configure
    from .v6_water_clarification import _resolve
    layout, regions = profile["layout"], profile["regions"]
    _require(isinstance(layout, dict) and layout.get("drink_kind") == "water_bottle", "invalid guest layout")
    try:
        _configure(layout, {})
    except _Issue as exc:
        raise ValueError("invalid guest layout") from exc
    _resolve("", regions)  # Validate all keys and aliases before opening a session.


def _cup_settings(profile):
    from .v6_cup import COLORS
    home, tables = profile["home"], profile["tables"]
    _navigation(home)
    _require(isinstance(tables, dict) and _matches(tables, map_version=home["map_version"], unit="m"),
             "cup registry and home station need the same map")
    ids = tables.get("cup_ids")
    _require(isinstance(ids, dict) and set(ids) == COLORS and all(map(_id, ids.values()))
             and len(set(ids.values())) == 2, "invalid cup registry")
    seen = set()
    for name in ("home", "long", "small"):
        table = tables.get(name)
        _require(isinstance(table, dict) and _id(table.get("coordinate_frame")) and _id(table.get("table_id"))
                 and table["table_id"] not in seen and _vector(table.get("bounds_m"), 4),
                 "invalid table registry")
        x, y, x2, y2 = table["bounds_m"]
        _require(x < x2 and y < y2, "invalid table extent")
        seen.add(table["table_id"])


def configure(port, profile):
    task = port.run.task
    required = {"01": {"layout", "regions"}, "02": {"tables"},
                "03": {"desk_id", "desk", "mat", "objects"},
                "04": {"home", "tables"}, "05": {"desk_id", "desk", "mat"}}
    _require(task in required and isinstance(profile, dict)
             and ("require_visual" not in profile or
                  (profile["require_visual"] is True and "sensor_calibrations" in profile))
             and ("require_process" not in profile or (task in ("04", "05") and profile["require_process"] is True))
             and set(profile) - {"alignment", "sensor_calibrations", "require_visual", "require_process"} ==
             {"clock_id", "session_id", "robot_id", "tools"} | required[task]
             and all(_id(profile[k]) for k in ("clock_id", "session_id", "robot_id"))
             and isinstance(profile["tools"], dict)
             and set(profile["tools"]) == {s for skills in GOALS[task].values() for s in skills}
             and all(map(_id, profile["tools"].values())), "invalid module profile for " + task)
    if task == "01":
        _guest_settings(profile)
    elif task == "02":
        from . import v6_table_modules
        v6_table_modules.configure(profile)
    elif task == "04":
        _cup_settings(profile)
    else:
        for key in ("desk", "mat"):
            _navigation(profile[key])
        _require(_id(profile["desk_id"]) and profile["desk"]["station_id"] != profile["mat"]["station_id"]
                 and _matches(profile["desk"], **{k: profile["mat"][k] for k in ("map_version", "frame_id")}),
                 "expected distinct desk and mat stations in one map")
        if task == "03":
            from . import v6_cleanup_modules
            v6_cleanup_modules.configure(profile)
    if "sensor_calibrations" in profile:
        registered = profile["sensor_calibrations"]
        _require(task in ("04", "05") and isinstance(registered, dict), "unexpected sensor calibration registry")
        if task == "04":
            tables = profile["tables"]
            expected = {tables[k]["table_id"]: dict(table_id=tables[k]["table_id"], direction="camera_to_table",
                        frame_id=tables[k]["coordinate_frame"], map_version=tables["map_version"])
                        for k in ("home", "long", "small")}
        else:
            expected = {profile["desk_id"]: dict(desk_id=profile["desk_id"], direction="camera_to_desk")}
        _require(registered.keys() == expected.keys() and all(
            _matches(registered[k], verified=True, rectified=True, **fields)
            and _id(registered[k].get("id")) and _id(registered[k].get("camera_id"))
            for k, fields in expected.items()), "sensor registry does not cover the registered tables")
    if "alignment" in profile:
        from .v6_alignment import validate_alignment
        station = profile.get("home") or profile.get("desk") or {}
        validate_alignment(profile["alignment"], clock_id=profile["clock_id"],
                           frame_id=station.get("frame_id"), map_version=station.get("map_version"))
    port.run.state["guard_config"]["module_profile"] = profile


def _interval(profile, source, times, ref):
    if "alignment" not in profile:
        _require(source == profile["clock_id"] and _vector(times, 2) and 0 <= times[0] <= times[1],
                 "unregistered clock or invalid interval")
        return times
    from .v6_alignment import normalize_interval
    return normalize_interval(times, source_clock_id=source, clock_id=profile["clock_id"],
                              alignment=profile["alignment"], source_ref=ref)


def tool_result(scope, capture, profile):
    """Translate a primitive_vla router journal pair, never its physical effects."""
    start, end, link = capture["started"], capture["finished"], capture["binding"]
    name = profile["tools"][scope["skill"]]
    call = link["native_call_id"]
    common = dict(domain="execution", source=name, session_id=profile["session_id"],
                  task_id=scope["task_id"], call_id=call)
    _require(_id(call) and _id(link["source_ref"]) and isinstance(start["payload"]["arguments"], dict)
             and _matches(link, **scope, verified=True,
             arguments_sha256=digest(start["payload"]["arguments"]))
             and _matches(start, **common, event_type="tool_started", status="running")
             and _matches(start["payload"], robot_id=profile["robot_id"])
             and _matches(end, **common, event_type="tool_finished")
             and all(_id(e["id"]) and _number(e["timestamp"]) for e in (start, end))
             and start["id"] != end["id"] and 0 <= start["timestamp"] < end["timestamp"],
             "unlinked execution journal")
    result, status = end["payload"], end["status"]
    _require(status in ("completed", "failed", "cancelled")
             and _matches(result, call_id=call, name=name, status=status),
             "inconsistent execution terminal")
    # The router timestamp is an event point, not the duration of the whole skill.
    times = _interval(profile, link["clock_id"], [end["timestamp"]]*2, end["id"])
    row = dict(scope, kind="skill_result", source_ref=end["id"], interval_s=times,
               verified=True, status=status)
    if status == "completed":
        payload = result["result"]["payload"]
        _require(result["error"] is None and isinstance(payload, dict)
                 and payload.get("success", True) is True
                 and payload.get("status", "completed") == "completed",
                 "contradictory tool result")
    else:
        error = result.get("error") or {}
        reason = error.get("kind", status)
        _require(_id(reason), "missing failure reason")
        row.update(status="unknown" if reason in ("timeout", "state_uncertain") else "failed",
                   reason=reason)
    return row


def _bind_item(state, profile, scope, arguments):
    """Tie a generic V6 target to the physical ID in the original tool call."""
    settings = state["guard_config"]
    skill = scope["skill"]
    if skill == "stage_blue":
        from .v6_stage_guard import _action_input, _cup_pair, _shelf_reference
        frame, observed = _action_input(state, "stage", skill, scope["call_id"])
        _, white = _shelf_reference(state)
        ok, blue, _ = _cup_pair(observed, white, settings["placement_policy"]["frame_id"])
        _require(ok is True and frame == settings["desk_before"]["frame_ref"]
                 and arguments.get("item_id") == blue, "execution targeted the wrong desk cup instance")
    elif skill in ("move_slot", "store_old_cup"):
        from . import v6_table_modules
        v6_table_modules.bind_item(settings, profile, scope, arguments)
    elif "objects" in profile:
        from . import v6_cleanup_modules
        v6_cleanup_modules.bind_item(settings, profile, scope, arguments)
    elif skill == "move_box":
        from .v6_stage_guard import _action_input
        frame, _ = _action_input(state, "box", skill, scope["call_id"])
        _require(_matches(settings.get("box_input"), frame_id=frame, box_id=arguments.get("item_id")),
                 "execution targeted the wrong box instance")
    elif skill in ("retrieve_cup", "tilt_empty"):
        wanted = profile["tables"]["cup_ids"][scope["target"]]
        _require(arguments.get("item_id") == wanted, "execution targeted the wrong cup instance")
    elif skill in ("place_seat", "place_water"):
        area = "seats" if skill == "place_seat" else "drinks"
        eligible = settings["guest_input"]["binding"]["eligible"][area]
        item = arguments.get("item_id")
        _require(item in eligible, "execution item absent from eligible inventory")
        bound = settings.setdefault("guest_items", {})
        _require(bound.setdefault(scope["call_id"], item) == item, "changed guest item during execution")


def _feedback(port, incoming, profile):
    needs = feedback_needs(port)
    scope = needs["scope"]
    batch = incoming["feedback"]
    _require(isinstance(batch["records"], list)
             and all(r["kind"] not in ("arrived", "skill_result") for r in batch["records"]),
             "module session requires original navigation and execution records")
    _require(batch["records"] or batch["clock_id"] == profile["clock_id"], "empty batch requires owner clock")
    rows = [dict(r, interval_s=_interval(profile, batch["clock_id"], r["interval_s"], r["source_ref"]))
            for r in batch["records"]]
    capture = incoming.pop("arrival", None)
    settings = port.run.state["guard_config"]
    if capture is not None:
        station = {"move_box": "mat", "retrieve_cup": "home"}.get(scope["skill"])
        _require(station is not None, "unexpected station navigation")
        incoming["navigation"] = profile[station]
        rows.append(arrival(scope, capture, profile[station], clock_id=profile["clock_id"],
                            alignment=profile.get("alignment")))
        settings[station + "_trace"] = capture["correlation"]
    tool = incoming.pop("tool_events", None)
    journal = []
    if tool is not None:
        rows.append(tool_result(scope, tool, profile))
        _bind_item(port.run.state, profile, scope, tool["started"]["payload"]["arguments"])
        native = tool["binding"]["native_call_id"]
        mapping = settings.setdefault("native_calls", {})
        _require(mapping.get(native, scope["call_id"]) == scope["call_id"]
                 and all(k == native or v != scope["call_id"] for k, v in mapping.items()),
                 "native call mapped to another preview")
        mapping[native] = scope["call_id"]
        journal = [tool["started"]["id"], tool["finished"]["id"], tool["binding"]["source_ref"]]
        _require(len(set(journal)) == 3, "tool binding and event sources must be distinct")
        settings.setdefault("module_tool_refs", []).extend(journal)
    lower = (settings["desk_before"]["end_s"] if scope["skill"] == "stage_blue"
             else settings["observed_until"])
    refs = {ref for key in ("return_refs", "cleanup_process_refs", "sensor_refs", "table_span_refs")
            for ref in settings.get(key, ())}
    refs.update(_process_refs(settings))
    _require(all(r["interval_s"][0] > lower and r["source_ref"] not in refs for r in rows)
             and not refs.intersection(journal)
             and (tool is None or _interval(profile, tool["binding"]["clock_id"],
                  [tool["started"]["timestamp"]]*2, tool["started"]["id"])[0] > lower),
             "feedback predates its input or reuses return evidence")
    incoming["feedback"] = dict(batch, clock_id=profile["clock_id"], records=rows)


def _confirmed(entry, kind):
    rows = [row for row in entry["records"] if _matches(row, kind=kind, status="completed", verified=True)]
    _require(len(rows) == 1, "missing confirmed " + kind)
    return rows[0]


def _return_arrival(settings, profile, scope, trip):
    clock, desk = profile["clock_id"], profile["desk"]
    arrived = arrival(scope, trip["arrival"], desk, clock_id=clock, alignment=profile.get("alignment"))
    outbound, inbound = settings["mat_trace"], trip["arrival"]["correlation"]
    _require(all(inbound[k] != outbound[k] for k in ("request_id", "navigation_call_id", "source_action_id"))
             and (not outbound.get("ros_goal_uuid") or inbound.get("ros_goal_uuid") != outbound["ros_goal_uuid"]),
             "return reused the outbound navigation call")
    end, start = outbound["ros_interval"][1], inbound["ros_interval"][0]
    if "ros_clock_id" in outbound or "ros_clock_id" in inbound:
        prior = _interval(profile, outbound["ros_clock_id"], _seconds_bounds(_ns(end)), outbound["source_ref"])
        following = _interval(profile, inbound["ros_clock_id"], _seconds_bounds(_ns(start)), inbound["source_ref"])
        _require(prior[1] < following[0], "aligned desk ROS interval overlaps mat navigation")
    else:
        _require(_ns(end) < _ns(start), "desk ROS interval overlaps mat navigation")
    distance, yaw = pose_errors(desk["goal"], arrived["final_pose"])
    _require(distance <= desk["position_tolerance_m"] and yaw <= desk["yaw_tolerance_rad"],
             "return pose outside desk tolerance")
    return arrived


_RETURN = ("arrival", "StopMove", "BalanceStand")


def _return_rows(settings, profile, scope, receiver, trip, *, previous=(), lower_s=None):
    """Normalize just the next contiguous records. Never store raw TCP packets in the checkpoint."""
    _require(isinstance(trip, dict) and trip and set(trip) == set(_RETURN[len(previous):len(previous)+len(trip)]),
             "expected the next desk return records in order")
    clock = profile["clock_id"]
    rows = list(previous)
    if not rows:
        rows.append(_return_arrival(settings, profile, scope, trip))
        if profile.get("require_process"):
            rows[0]["navigation_call_id"] = trip["arrival"]["correlation"]["navigation_call_id"]
    for key in _RETURN[len(rows):]:
        if key in trip:
            row = trip[key]
            if profile.get("require_process"):
                _require(_matches(row, navigation_call_id=rows[0]["navigation_call_id"],
                                  navigation_source_ref=rows[0]["source_ref"]),
                         "desk stop belongs to a different navigation call")
            rows.append(dict(row, clock_id=clock, interval_s=_interval(
                profile, row["clock_id"], row["interval_s"], row["source_ref"])))
    prev = max(receiver["interval_s"][1], settings["observed_until"] if lower_s is None else lower_s)
    used = {r["source_ref"] for e in settings["execution_feedback"].values() for r in e["records"]}
    used.update(settings.get("module_tool_refs", ()))
    used.update(settings.get("sensor_refs", ()))
    used.update(_process_refs(settings))
    for name, row in zip(("arrived", "StopMove", "BalanceStand"), rows):
        interval = row["interval_s"]
        _require(_matches(row, **scope, kind=name, verified=True, status="completed")
                 and (name == "arrived" or row["clock_id"] == clock)
                 and _vector(interval, 2) and prev < interval[0] <= interval[1]
                 and _id(row["source_ref"]) and row["source_ref"] not in used,
                 "unconfirmed, reused or unordered desk return: " + name)
        prev = interval[1]
        used.add(row["source_ref"])
    return rows


def _return_trip(settings, profile, scope, receiver, trip, *, lower_s=None):
    _require(settings.setdefault("return_digest", digest(trip)) == digest(trip),
             "return evidence changed on reobservation")
    rows = _return_rows(settings, profile, scope, receiver, trip, lower_s=lower_s)
    return _return_records(settings, profile, scope, receiver, rows)


def _return_records(settings, profile, scope, receiver, rows):
    _require(len(rows) == len(_RETURN), "incomplete return trip")
    clock = profile["clock_id"]
    arrived, *stops = rows
    settings["return_refs"] = [r["source_ref"] for r in rows]
    settings["desk_arrival"] = arrived
    records = {}
    for key, event in (("receiver_accepted", receiver), ("returned_to_desk", arrived),
                       ("settled_at_desk", stops[-1])):
        records[key] = dict(scope, kind=key, verified=True, value=True, clock_id=clock,
                            source_ref=event["source_ref"], interval_s=event["interval_s"])
    return records, stops[-1]


def return_missing(task, settings, pending):
    if (task == "05" and settings.get("module_profile", {}).get("require_process")
            and pending.get("subgoal_id") == "stage" and pending.get("kind") == "observe"):
        return list(_RETURN[len(settings.get("desk_return_rows", ())):])
    return None


def accept_return(port, trip):
    """Advance the return evidence only, keeping the same pending V6 observation."""
    settings = port.run.state["guard_config"]
    pending = port.run.state["pending"] or {}
    missing = return_missing(port.run.task, settings, pending)
    _require(missing, "no staged desk return is pending")
    profile = settings["module_profile"]
    after = pending["after_call"]
    scope = dict(run_id=port.run_id, task_id=pending["task_id"], box_call_id=after, desk_id=profile["desk_id"])
    receiver = _confirmed(settings["execution_feedback"][after], "receiver_accepted")
    try:
        rows = _return_rows(settings, profile, scope, receiver, trip, previous=settings.get("desk_return_rows", ()))
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid desk return record: " + str(exc)) from exc
    settings["desk_return_rows"] = rows
    if len(rows) == len(_RETURN):
        _return_records(settings, profile, scope, receiver, rows)
    return dict(kind="desk_return", call_id=pending["call_id"], box_call_id=after,
                accepted=missing[:len(trip)], missing=missing[len(trip):])


def _desk_times(view, profile):
    """Widen exposure bounds, but shrink guaranteed continuous motion coverage."""
    from .v6_alignment import _convert_interval
    clock = profile["clock_id"]
    view = dict(view)
    for key, ref in (("rgb_s", "frame_ref"), ("depth_s", "depth_ref")):
        view[key] = _interval(profile, view["clock_id"], view[key], view[ref])
    view["clock_id"] = clock
    if view.get("motion") is not None:
        motion = view["motion"]
        span = _convert_interval(motion["interval_s"], source_clock_id=motion["clock_id"], clock_id=clock,
                                 alignment=profile.get("alignment"), source_ref=motion["source_ref"], inner=True)
        view["motion"] = dict(motion, clock_id=clock, interval_s=span)
    return view


def _white_history(settings, profile, scope, view):
    """Join the protected interval before placement to the later motion evidence."""
    from .v6_alignment import _convert_interval
    from .v6_sensor_input import desk_obstruction

    record = view.get("white_history")
    if desk_obstruction({"kind": "observe"}, view):
        return view
    initial = settings["placement_policy"]["white_start"]
    _require(_matches(record, **scope, item_id=initial["id"], before=initial["frame_ref"], after=view["frame_ref"],
                      independent_of_executor=True, verified=True, identity_verified=True, continuous=True)
             and _id(record.get("source_ref")) and type(record.get("motion_detected")) is bool,
             "missing independent white cup history")
    ref = record["source_ref"]
    used = {row["source_ref"] for entry in settings["execution_feedback"].values() for row in entry["records"]}
    for key in ("return_refs", "module_tool_refs", "sensor_refs"):
        used.update(settings.get(key, ()))
    used.update(_process_refs(settings))
    _require(ref not in used and ref != view.get("survey", {}).get("source_ref"), "reused white cup evidence")
    span = _convert_interval(record["interval_s"], source_clock_id=record["clock_id"], clock_id=profile["clock_id"],
                             alignment=profile.get("alignment"), source_ref=ref, inner=True)
    _require(span[0] <= settings["white_from_s"] and settings["last_capture_end"] <= span[1],
             "white cup coverage gap before placement")
    settings["sensor_refs"].append(ref)
    settings["white_history"] = dict(record, interval_s=span, clock_id=profile["clock_id"])
    # A positive summary cannot erase recorded movement, even if the cup came back.
    return dict(view, independent=dict(view.get("independent", {}), white_unchanged=not record["motion_detected"]))


def _desk(port, incoming, profile):
    from .v6_rgbd import attach_rgbd
    settings = port.run.state["guard_config"]
    req = port.run.state["pending"]
    after = req["after_call"]
    entry = settings["execution_feedback"][after]
    receiver = _confirmed(entry, "receiver_accepted")
    config = incoming["config"]
    view = _desk_times(incoming["view"], profile)
    _require(set(config) == {"desk_id", "calibration"} and config["desk_id"] == profile["desk_id"]
             and view["clock_id"] == entry["clock_id"] == profile["clock_id"] and "settle" not in view,
             "expected bound desk view without prefilled stop")
    view = attach_rgbd(view, config["calibration"], *incoming.pop("rgbd"))
    begin = min(view["depth_s"][0], view["rgb_s"][0])
    _require(begin > settings.get("last_capture_end", -1), "stale desk exposure")
    settings["last_capture_end"] = max(view["depth_s"][1], view["rgb_s"][1])
    scope = dict(run_id=port.run_id, task_id=req["task_id"])
    if req["kind"] == "observe":
        scope["box_call_id"] = after
        desk_scope = dict(scope, desk_id=profile["desk_id"])
        if profile.get("require_process"):
            records, stop = _return_records(settings, profile, desk_scope, receiver, settings["desk_return_rows"])
            _require(begin > stop["interval_s"][1], "desk exposure predates confirmed stop")
            view = _white_history(settings, profile, desk_scope, view)
        else:
            records, stop = _return_trip(settings, profile, desk_scope, receiver, incoming.pop("return_trip"))
        incoming["config"] = dict(config, records=records)
    else:
        scope["action_id"] = after
        stop = _confirmed(entry, "BalanceStand")
        _require(begin > receiver["interval_s"][1], "effect frame predates handoff")
        if profile.get("require_process") and view.get("motion"):
            _require(view["motion"]["source_ref"] not in settings["sensor_refs"],
                     "placement motion reuses previous observation")
    settle = dict(scope, verified=True, clock_id=profile["clock_id"], source_ref=stop["source_ref"],
                  upper_s=stop["interval_s"][1])
    incoming["view"] = dict(view, settle=settle)


def _simple_view(settings, req, incoming, profile):
    view = incoming.get("view")
    _require(isinstance(view, dict) and _id(view.get("source_ref")) and _id(view.get("clock_id"))
             and _vector(view.get("interval_s"), 2), "expected timed independent observation")
    lower = settings.get("observed_until", -1)
    if req["after_call"]:
        entry = settings["execution_feedback"][req["after_call"]]
        lower = max(lower, _confirmed(entry, "receiver_accepted")["interval_s"][1])
    seen = settings.setdefault("sensor_refs", [])
    _require(view["source_ref"] not in seen and view["source_ref"] not in _process_refs(settings)
             and view["source_ref"] not in settings.get("module_tool_refs", ())
             and view["source_ref"] not in settings.get("table_span_refs", ())
             and all(view["source_ref"] != row["source_ref"] for e in settings.get("execution_feedback", {}).values()
                     for row in e["records"]), "repeated observation source")
    start, end = _interval(profile, view["clock_id"], view["interval_s"], view["source_ref"])
    _require(0 <= start <= end and start > lower, "observation predates previous evidence")
    settings["observed_until"] = end
    if profile.get("require_process") and "tables" in profile:
        settings.setdefault("cup_frame_intervals", {})[view["frame_id"]] = [start, end]
    if profile.get("require_process") and req["subgoal_id"] == "shelf" and req["kind"] == "observe":
        # The same transaction validates or creates the policy from this frame.
        _require(settings.get("placement_policy") or incoming.get("config"), "missing first white cup measurement")
        settings["white_from_s"] = start
    seen.append(view["source_ref"])


def sensor_required(task, profile, pending):
    if "sensor_calibrations" not in profile or pending.get("kind") not in ("observe", "verify_effect"):
        return False
    return (task == "04" and pending["fields"] != ["bowl_ready"]) or (
        task == "05" and pending["subgoal_id"] == "stage")


def _sensor(port, pending, incoming, profile):
    from .v6_exchange import PROTOCOL
    from .v6_joint import provider_request
    from .v6_sensor_input import prepare_sensor_view

    task = port.run.task
    _require("config" not in incoming and "rgbd" in incoming and isinstance(incoming.get("view"), dict),
             "expected original RGB-D and view with owner-registered calibration")
    packet = dict(protocol=PROTOCOL, run_id=port.run_id, request=provider_request(pending))
    if task == "04":
        from .v6_cup_binding import _scope
        role = _scope(packet)[2]
        key = profile["tables"][role]["table_id"]
    else:
        key = profile["desk_id"]
    calibration = profile["sensor_calibrations"][key]
    if profile.get("require_visual"):
        from .v6_visual_input import prepare_visual_view
        _require("visual" in incoming, "missing registered visual evidence")
        sensor = prepare_visual_view(task, packet, incoming["view"], calibration, incoming["rgbd"],
                                     incoming.pop("visual"))
    else:
        sensor = prepare_sensor_view(task, packet, incoming["view"], calibration, incoming["rgbd"])
    _require(sensor["status"] == "ready", "missing sensor evidence: " + ", ".join(sensor["missing"]))
    view = incoming["view"] = sensor["view"]
    if task == "04":
        incoming.pop("rgbd")
    else:
        incoming["config"] = dict(desk_id=key, calibration=calibration)
    settings = port.run.state["guard_config"]
    capture = settings.setdefault("sensor_captures", {})[pending["call_id"]] = dict(
        sensor["capture"], calibration_id=calibration["id"], registration_ref=view["registration_ref"],
        clock_id=view["clock_id"], rgb_s=view["rgb_s"], depth_s=view["depth_s"], table_id=key)
    if profile.get("require_visual"):
        diagnostics = sensor["visual_diagnostics"]
        prior = {r["source_ref"] for old in settings["sensor_captures"].values()
                 for r in old.get("visual_diagnostics", {}).get("confirmed_proposals", [])}
        _require(not any(r["source_ref"] in prior for r in diagnostics["confirmed_proposals"]),
                 "reused visual confirmation from a previous observation")
        capture["visual_diagnostics"] = diagnostics


def _process_refs(settings):
    return {ref for record in settings.get("process_evidence", {}).values() for ref in record["source_refs"]}


def process_adapter(task, profile, pending):
    if not profile.get("require_process"):
        return None
    if task == "04":
        from . import v6_cup_process as adapter
    elif task == "05":
        from . import v6_box_process as adapter
    else:
        return None
    return adapter if adapter.requires(pending) else None


def adapt(port, incoming):
    """Prepare in the private transaction. Discard the port on any error."""
    settings = port.run.state["guard_config"]
    profile = settings.get("module_profile")
    try:
        if profile:
            _require("navigation" not in incoming, "station is fixed by the owner profile")
            pending = port.run.state["pending"] or {}
            _require(not return_missing(port.run.task, settings, pending), "complete the desk return before observation")
            adapter = process_adapter(port.run.task, profile, pending)
            if adapter:
                _require("process" in incoming and "view" in incoming, "missing independent process records")
                view, evidence = adapter.prepare(port, pending, incoming["view"], incoming.pop("process"), profile)
                _require(not _process_refs(settings).intersection(evidence["source_refs"]), "reused process evidence")
                settings.setdefault("process_evidence", {})[pending["call_id"]] = evidence
                incoming["view"] = view
            _require("process" not in incoming, "unexpected process records")
            if sensor_required(port.run.task, profile, pending):
                _sensor(port, pending, incoming, profile)
            if feedback_needs(port):
                _feedback(port, incoming, profile)
            elif not pending and port.run.task == "01":
                _require(set(incoming) == {"clarification"}, "expected scoped clarification only")
                incoming["regions"] = profile["regions"]
            elif pending.get("subgoal_id") == "stage":
                _require(all(k in incoming for k in ("view", "config", "rgbd"))
                         and (pending["kind"] != "observe" or "return_trip" in incoming or profile.get("require_process")),
                         "missing desk image files, calibration or return trip")
                _desk(port, incoming, profile)
            elif pending.get("kind") in ("observe", "verify_effect"):
                _simple_view(settings, pending, incoming, profile)
                view = incoming["view"]
                if port.run.task == "01":
                    _require(digest(view.get("layout")) == digest(profile["layout"]),
                             "guest layout differs from registered layout")
                    region = view.get("conditions", {}).get("values", {}).get("water_region")
                    _require(region is None or region in profile["regions"], "unregistered water region")
                    if pending["kind"] == "verify_effect" and view.get("effect"):
                        _require(view["effect"].get("item_id") == settings["guest_items"][pending["after_call"]],
                                 "observed item differs from the executed guest item")
                elif port.run.task == "02":
                    from . import v6_table_modules
                    v6_table_modules.prepare(port, incoming, profile)
                elif port.run.task == "03":
                    from . import v6_cleanup_modules
                    v6_cleanup_modules.prepare(port, incoming, profile)
                elif port.run.task == "04":
                    _require("config" not in incoming, "cup tables are fixed by the owner profile")
                    _require(_matches(view, verified=True, method="independent_observation")
                             and all(type(v) is bool for v in view.get("independent", {}).values()),
                             "invalid independent cup check")
                    incoming["config"] = profile["tables"]
                elif port.run.task == "05" and pending["subgoal_id"] == "box":
                    if pending["kind"] == "observe" and "control" in view:
                        settings["box_input"] = {k: view[k] for k in ("frame_id", "box_id", "mat_id")}
                    elif pending["kind"] == "verify_effect":
                        _require(_matches(view, **{k: settings["box_input"][k] for k in ("box_id", "mat_id")}),
                                 "landing differs from the observed box or mat")
        elif "arrival" in incoming:
            batch = incoming["feedback"]
            row = arrival(feedback_needs(port)["scope"], incoming.pop("arrival"),
                          incoming["navigation"], clock_id=batch["clock_id"])
            incoming["feedback"] = dict(batch, records=[*batch["records"], row])
        _require(not set(incoming).intersection({"rgbd", "tool_events", "arrival", "return_trip", "visual", "process"}),
                 "unexpected module attachment")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("incomplete or malformed module evidence: " + str(exc)) from exc
