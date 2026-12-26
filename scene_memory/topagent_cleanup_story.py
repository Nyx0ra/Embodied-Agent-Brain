"""Review task 03 drawer, pedal bin, box landing and desk observations."""
from .action_evidence import _id
from .meeting_cleanup import _FIXTURES, _PEDAL_PHASES, _identified
from .station_frame import exposure_bounds
from .topagent_effect import _external
from .v6_cleanup_guard import _discard_before, _discard_result, _flags, _identity, _result
from .box_landing import _order


_DISCARD = ("discard_carton", "discard_right")
_KINDS = {"bowl_id": "bowl", "carton_id": "carton", "box_id": "box", "drawer_id": "drawer",
          "cabinet_id": "cabinet", "bin_id": "bin", "mat_id": "mat"}
_NOUNS = {"bowl": ("bowl",), "carton": ("carton", "paper carton", "box"),
          "box": ("box",), "drawer": ("drawer",), "cabinet": ("cabinet",),
          "bin": ("bin", "trash bin", "pedal bin"), "mat": ("mat", "floor mat")}
_OK = (True, "cleanup_confirmed")


def discard_bindings(skill, bindings):
    """Translate only the two reviewed local roles into the registered native skill's argument names."""
    if skill == "discard_right":
        return dict(object_id=bindings["carton_id"], bin_id=bindings["bin_id"])
    return bindings


def _review(confirmed, state, decision, reason, **details):
    return dict(decision=decision, reason=reason, confirmed=list(confirmed),
                drawer_effects=state.get("drawer_effects", {}),
                drawer_origin=state.get("drawer_origin"), placed_bowl=state.get("bowl_stored", False),
                disposed_carton=state.get("carton_disposed", False), landed_box=state.get("landing") is not None,
                **details)


def _blocked(confirmed, state, check, *, action=False, **details):
    status, reason = check
    if status is False and action:
        details["failure"] = True
    if status is None:
        details["missing"] = [reason]
    return _review(confirmed, state, "pause" if status is False else "observe", reason, **details)


def _observe(reason, station_id):
    return dict(decision="observe", reason=reason, station_id=station_id, missing=[reason])


def _object(row, local, nouns=(), *, physical=None, inside=None):
    obj = row["data"]["objects"].get(local) if _id(local) else None
    return (_external(obj) and obj.get("occluded", False) is False and obj.get("visible", True) is True
            and obj.get("id", local) == local and obj.get("identity_verified", True) is True
            and (not physical or obj.get("instance_id", physical) == physical)
            and not obj.get("held_by") and (not obj.get("inside") or obj["inside"] == inside)
            and obj.get("placement_status") != "conflict"
            and obj.get("station", row["station_id"]) == row["station_id"]
            and (not nouns or obj.get("noun", obj.get("label")) in nouns))


def _binding(row, view, keys):
    """Resolve native local bindings using the current independent physical IDs."""
    bindings = {}
    for key in keys:
        stem = key.removesuffix("_id")
        local = view.get(stem + "_object_id")
        inside = view.get("drawer_object_id") if key == "bowl_id" and view.get("bowl_inside") is True else None
        if not _object(row, local, _NOUNS[_KINDS[key]], physical=view.get(key), inside=inside):
            return None
        bindings[key] = local
    return bindings if len(set(bindings.values())) == len(bindings) else None


def _attrs(ids, facts):
    if not _external(facts) or not _id(facts.get("source_ref")):
        return None, "independent_cleanup_evidence_required"
    expected = {key: ids[key] for key in facts.keys() & ids.keys()}
    return _identity(facts, expected)


def _survey(row):
    facts = row["facts"]
    layout, inventory, equipment = facts.get("layout"), facts.get("inventory"), facts.get("equipment")
    if (not _external(facts) or not _external(layout) or not isinstance(inventory, list) or not isinstance(equipment, list)
            or not equipment or facts.get("inventory_visible") is not True
            or facts.get("method") != "independent_observation" or not _id(facts.get("source_ref"))):
        return {}, (None, "survey_inventory_and_equipment_required")
    subjects = {kind + "_id": [item for item in inventory if _identified(item, kind)]
                for kind in ("bowl", "carton", "box")}
    if any(len(items) != 1 for items in subjects.values()):
        return {}, (None, "cleanup_objects_ambiguous")
    ids = {key: layout.get(key) for key in _FIXTURES}
    ids.update({key: items[0]["id"] for key, items in subjects.items()})
    for row_item in [items[0] for items in subjects.values()] + equipment:
        if not _external(row_item):
            return {}, (None, "cleanup_inventory_binding_unknown")
        uid, local = row_item.get("id"), row_item.get("object_id")
        kind = row_item.get("kind")
        if (not _id(uid) or uid in row["data"]["objects"] or not _object(row, local, _NOUNS.get(kind, ()), physical=uid)
                or row_item.get("identity_verified", True) is not True
                or row_item.get("identity_method") not in ("physical_marker", "independent_review")
                or not _id(row_item.get("identity_ref"))):
            return {}, (None, "cleanup_physical_identity_unverified")
    for items in (subjects["carton_id"], subjects["box_id"]):
        obj = row["data"]["objects"][items[0]["object_id"]]
        if obj.get("color") and items[0].get("color") and obj["color"] != items[0]["color"]:
            return {}, (False, "cleanup_object_appearance_conflict")
    physical = [*ids.values(), *(item["id"] for item in equipment)]
    locals_ = [*(items[0]["object_id"] for items in subjects.values()), *(item["object_id"] for item in equipment)]
    if (not all(map(_id, physical)) or len(set(physical)) != len(physical)
            or len(set(locals_)) != len(locals_)):
        return {}, (False, "cleanup_identity_collision")
    stations = {key: layout.get(key) for key in ("desk_station", "bin_station")}
    if not all(map(_id, stations.values())) or row.get("station_id") != stations["desk_station"]:
        return {}, (None, "desk_and_bin_station_required")
    if (facts.get("zone_id") != ids["zone_id"] or facts.get("occluded_by") != ids["box_id"]):
        return {}, (False, "cleanup_occluded_zone_scope_conflict")
    equipment_types = {item["id"]: row["data"]["objects"][item["object_id"]].get("noun")
                       for item in equipment}
    if not all(map(_id, equipment_types.values())):
        return {}, (None, "equipment_identity_required")
    return dict(ids=ids, stations=stations, equipment=equipment_types,
                equipment_reference=row["observation_id"], phase="drawer"), _OK


def _drawer(row, state):
    ids = state["ids"]
    view = row["facts"].get("drawer")
    check = _attrs(ids, view)
    if check[0] is not True:
        return check, None, ()
    expected = {key: ids[key] for key in ("drawer_id", "cabinet_id", "bowl_id")}
    check = _identity(view, expected)
    if check[0] is not True:
        return check, None, ()
    opened = view.get("drawer_open")
    if type(opened) is not bool:
        return (None, "drawer_open_unknown"), None, ()
    if not opened:
        state["drawer_was_closed"] = True
        if state.get("drawer_origin") or state.get("bowl_stored"):
            return (False, "drawer_closed_before_storage_verified"), None, ()
        return _OK, "open_drawer", ("drawer_id", "cabinet_id")
    if not state.get("drawer_origin"):
        if view.get("assistance") == "manual_open" and _id(view.get("assistance_ref")):
            state["drawer_origin"] = "human"
        elif state.get("drawer_was_closed") or view.get("assistance") is not None:
            return (None, "drawer_open_provenance_required"), None, ()
        else:
            state["drawer_origin"] = "already_open"
    if state.get("bowl_stored"):
        return _flags(view, "bowl_inside", "bowl_stable", "hands_clear"), "close_drawer", ("drawer_id", "cabinet_id")
    return _flags(view, "space_for_bowl"), "put_bowl", ("bowl_id", "drawer_id")


def _combined_storage(before, row, state):
    """One invocation may store and close. A closed front hides the bowl."""
    action, data = row["action"], row["data"]
    control, view = action["control"], row["facts"]["drawer"]
    if control.get("drawer_operation") != "store_and_close":
        return None, "combined_drawer_invocation_required"
    expected = {key: data[key] for key in ("run_id", "task_id", "clock_id")}
    expected.update({key: state["ids"][key] for key in ("bowl_id", "drawer_id", "cabinet_id")})
    expected.update(action_id=action["call_id"], method="independent_observation",
                    before=action.get("preaction_observation_id", before["observation_id"]),
                    after=row["observation_id"])
    refs = {before["data"]["evidence_ref"], data["evidence_ref"], view["source_ref"], view.get("retention_ref")}
    events = view.get("events")
    if not isinstance(events, list) or len(events) != 2:
        return None, "drawer_storage_and_close_records_required"
    end = control["operation_start_ns"]
    for event, kind in zip(events, ("bowl_stable_inside", "drawer_closed")):
        if (not _external(event) or event.get("kind") != kind
                or any(event.get(k) != v for k, v in expected.items())
                or not _id(event.get("source_ref")) or event["source_ref"] in refs):
            return None, "drawer_process_unlinked"
        window = event.get("interval_ns")
        if (not isinstance(window, list) or len(window) != 2 or not all(type(t) is int for t in window)
                or not end <= window[0] < window[1] <= control["execution_ended_ns"] < exposure_bounds(data)[0]):
            return None, "drawer_process_timing_unverified"
        end = window[1]
        refs.add(event["source_ref"])
        if kind == "bowl_stable_inside":
            check = _flags(event, "drawer_open", "bowl_inside", "bowl_stable", "released")
            if check[0] is not True:
                return check
        elif event.get("drawer_open") is not False:
            return None, "independent_closure_required"
    check = _flags(view, "bowl_retained", "hands_clear", negative=("drawer_open",))
    if check[0] is not True:
        return check
    if not _id(view.get("retention_ref")) or view["retention_ref"] == view["source_ref"]:
        return None, "bowl_retention_evidence_required"
    state.update(bowl_stored=True, phase="bin")
    state["drawer_effects"] = dict.fromkeys(("bowl_stored", "drawer_closed"), action["call_id"])
    return _OK


def _drawer_effect(row, state, skill, before):
    view, ids = row["facts"].get("drawer"), state["ids"]
    check = _attrs(ids, view)
    if check[0] is not True:
        return check
    check = _identity(view, {key: ids[key] for key in ("drawer_id", "cabinet_id", "bowl_id")})
    if check[0] is not True:
        return check
    if skill == "open_drawer":
        check = _flags(view, "drawer_open", "hands_clear")
        if check[0] is True:
            state["drawer_origin"] = "robot"
    elif skill == "put_bowl":
        if view.get("drawer_open") is False or row["action"]["control"].get("drawer_operation") == "store_and_close":
            return _combined_storage(before, row, state)
        check = _flags(view, "drawer_open", "bowl_inside", "bowl_stable", "hands_clear")
        if check[0] is True and not _binding(row, view, ("bowl_id", "drawer_id")):
            return None, "placed_bowl_identity_unresolved"
        if check[0] is True:
            state["bowl_stored"] = True
            state["drawer_effects"] = dict(bowl_stored=row["action"]["call_id"])
    else:
        check = _flags(view, "bowl_retained", "hands_clear", negative=("drawer_open",))
        if check[0] is True and not _id(view.get("retention_ref")):
            return None, "bowl_retention_evidence_required"
        if check[0] is True:
            state["phase"] = "bin"
            state["drawer_effects"]["drawer_closed"] = row["action"]["call_id"]
    return check


def _process_phases(before, row, view):
    action = row["action"]
    control, data = action["control"], row["data"]
    try:
        exposure = exposure_bounds(data)[0]
    except ValueError:
        return None, "pedal_timing_unknown", []
    expected = {key: data[key] for key in ("run_id", "task_id", "clock_id")}
    expected.update({key: view[key] for key in ("carton_id", "bin_id", "box_id")})
    expected.update(action_id=action["call_id"], before=action.get("preaction_observation_id", before["observation_id"]),
                    after=row["observation_id"],
                    method="independent_observation")
    seen = {}
    references = {row["data"]["evidence_ref"], before["data"]["evidence_ref"], view["source_ref"],
                  before["facts"]["discard"]["source_ref"]}
    events = view.get("events")
    if not isinstance(events, list):
        return None, "pedal_phases_required", []
    for event in events:
        if not _external(event) or any(event.get(key) != value for key, value in expected.items()):
            return None, "pedal_process_unlinked", []
        phase, ref = event.get("kind"), event.get("source_ref")
        window = event.get("interval_ns")
        if (phase not in _PEDAL_PHASES or phase in seen or not _id(ref) or ref in references
                or not isinstance(window, (list, tuple)) or len(window) != 2
                or not all(type(value) is int for value in window)
                or not control["operation_start_ns"] <= window[0] <= window[1] < exposure):
            return None, "pedal_process_timing_unverified", []
        if ((phase not in ("balanced", "lid_closed") and window[1] > control["execution_ended_ns"])
                or phase == "balanced" and window[0] < control["standstill_ns"]):
            return None, "pedal_process_timing_unverified", []
        seen[phase] = window
        references.add(ref)
    order = _order(seen, _PEDAL_PHASES)
    if order is not True:
        return order, "pedal_order_conflict" if order is False else "pedal_order_unknown", []
    return True, "pedal_phases_verified", list(_PEDAL_PHASES)


def _discard(row, state, before=None):
    ids = state["ids"]
    view = row["facts"].get("discard")
    check = _attrs(ids, view)
    if check[0] is not True:
        return check
    check = _identity(view, {key: ids[key] for key in ("carton_id", "bin_id", "box_id")})
    if check[0] is not True:
        return check
    large = view.get("box_object_id")
    if not _object(row, large, _NOUNS["box"], physical=ids["box_id"]):
        return None, "large_box_identity_required"
    if not _object(row, view.get("bin_object_id"), _NOUNS["bin"], physical=ids["bin_id"]):
        return None, "pedal_bin_identity_required"
    if before is None:
        carton = view.get("carton_object_id")
        if large == carton or row["data"]["objects"].get(carton, {}).get("discardable") is False:
            return False, "unsafe_discard_target"
        container = row["data"]["objects"].get(view.get("bin_object_id"), {})
        if container.get("side", "right") != "right" or container.get("foot_pedal") is False:
            return False, "pedal_bin_conflict"
        return _result(_discard_before(view), _flags(view, "box_on_table", "right_pedal_bin"))
    status, reason, phases = _process_phases(before, row, view)
    observed = dict(view, phases=phases if status is True else None)
    return _result((status, reason), _discard_result(before["facts"]["discard"], observed),
                   _flags(view, "box_on_table", "right_pedal_bin"))


def _equipment_return(row, state):
    records = row["facts"].get("equipment")
    if not isinstance(records, dict):
        return None, "equipment_comparison_missing"
    if records.keys() - set(state["equipment"]):
        return False, "unexpected_equipment"
    expected = dict(before=state["equipment_reference"], after=row["observation_id"],
                    action_id=state["landing"]["action"]["call_id"], method="independent_comparison",
                    run_id=row["data"]["run_id"], task_id=row["data"]["task_id"])
    missing, seen = False, set()
    for uid, noun in state["equipment"].items():
        item = records.get(uid)
        if not _external(item) or not _id(item.get("source_ref")):
            missing = True
            continue
        if item.get("id") != uid or any(item.get(key) != value for key, value in expected.items()):
            return False, "equipment_comparison_scope_conflict"
        if item.get("unchanged") is False:
            return False, "equipment_moved"
        local = item.get("object_id")
        if item.get("unchanged") is not True or not _object(row, local, (noun,), physical=uid):
            missing = True
        elif local in seen:
            return False, "equipment_identity_collision"
        else:
            seen.add(local)
    return (None, "equipment_comparison_missing") if missing else _OK


def _returned(row, state):
    from .topagent_desk_story import review_box_return

    geometry = review_box_return(state["landing"], row, navigation=state.get("return_navigation"))
    if geometry[0] is True and row.get("navigation"):
        state["return_navigation"] = row["navigation"]
    view = row["facts"].get("desk")
    check = _attrs(state["ids"], view)
    if check[0] is not True:
        return _result(geometry, check)
    identity = _identity(view, {key: state["ids"][key] for key in ("mat_id", "drawer_id", "bowl_id")})
    checked = _flags(view, "desk_clear", "zone_visible", "box_on_mat", "bowl_retained", negative=("drawer_open",))
    retained = _OK if _id(view.get("retention_ref")) else (None, "bowl_retention_evidence_required")
    return _result(geometry, identity, _equipment_return(row, state), checked, retained)


def _box(row, state, before=None):
    from .topagent_desk_story import box_check

    view = row["facts"].get("box")
    check = _attrs(state["ids"], view)
    if check[0] is not True:
        return check
    expected = {key: state["ids"][key] for key in ("box_id", "mat_id", "desk_id", "zone_id")}
    return _result(_identity(view, expected), box_check(row, before=before, require_pedal=True))


def review_cleanup(rows):
    """Trust the host for receipt transport and independently verify task outcomes."""
    confirmed, state = [], {}
    if not rows:
        return _review(confirmed, state, "observe", "cleanup_survey_required")
    for start, row in enumerate(rows):
        if row.get("action"):
            return _blocked(confirmed, state, (False, "cleanup_action_without_survey"), action=True)
        state, check = _survey(row)
        if check[0] is not None:
            break
    if check[0] is not True:
        return _blocked(confirmed, state, check)
    previous, before = None, None
    for row in rows[start:]:
        facts, action = row["facts"], row.get("action")
        phase = state["phase"]
        station = state["stations"]["bin_station" if phase == "bin" else "desk_station"]
        if not action and row.get("station_id") != station:
            if phase == "desk":
                state.pop("return_navigation", None)
            previous = _observe("inspect_" + phase, station)
            continue
        if action and phase in ("drawer", "bin") and (row.get("station_id") != station or row.get("navigation")):
            return _blocked(confirmed, state, (False, "cleanup_action_at_wrong_station"), action=True)
        if row["data"].get("held") is not None or facts.get("hands_clear") is False:
            return _blocked(confirmed, state, (False, "cleanup_hands_occupied"), action=bool(action))
        if not _external(facts) or facts.get("method") != "independent_observation" or not _id(facts.get("source_ref")):
            previous = _observe("independent_cleanup_evidence_required", station)
            if action:
                break
            continue
        if action:
            aliases = _DISCARD if previous and previous.get("next_skill") in _DISCARD else ()
            if (not previous or previous["decision"] != "review_action"
                    or action["skill"] not in (previous["next_skill"], *aliases)
                    or action["args"] != discard_bindings(action["skill"], previous["bindings"])):
                return _blocked(confirmed, state, (False, "cleanup_action_binding_conflict"), action=True)
            if phase == "drawer":
                check = _drawer_effect(row, state, action["skill"], before)
            elif phase == "bin":
                check = _discard(row, state, before)
            else:
                check = _box(row, state, before)
            if check[0] is not True:
                return _blocked(confirmed, state, check, action=True)
            confirmed.append(action["call_id"])
            if phase == "bin":
                state.update(phase="box", carton_disposed=True)
            elif phase == "box":
                state.update(phase="desk", landing=row)
            if phase != state["phase"]:
                next_phase = state["phase"]
                station = state["stations"]["bin_station" if next_phase == "bin" else "desk_station"]
                previous = dict(decision="observe", reason="inspect_" + next_phase, station_id=station)
                continue
        if phase == "desk":
            check = _returned(row, state)
            if check[0] is False:
                return _blocked(confirmed, state, check, station_id=station)
            previous = (_observe(check[1], station) if check[0] is None
                        else dict(decision="complete", reason="cleanup_evidence_complete"))
            continue
        if phase == "drawer":
            check, skill, keys = _drawer(row, state)
        elif phase == "bin":
            check, skill, keys = _discard(row, state), "discard_carton", ("carton_id", "bin_id")
        else:
            check, skill, keys = _box(row, state), "move_box", ("box_id", "mat_id")
        if check[0] is False:
            return _blocked(confirmed, state, check, station_id=station)
        if check[0] is None:
            previous = _observe(check[1], station)
            continue
        if phase == "box":
            from .topagent_desk_story import box_bindings

            bindings = box_bindings(row)
        else:
            bindings = _binding(row, facts["discard" if phase == "bin" else phase], keys)
        if bindings is None:
            previous = _observe("latest_cleanup_local_bindings_required", station)
            continue
        previous = dict(decision="review_action", reason="cleanup_action_conditions_met", next_skill=skill,
                        target=state["ids"][keys[0]], bindings=bindings, station_id=station)
        before = row
    return _review(confirmed, state, **previous)
