"""Review the 619 two-table story over a trusted TopAgent observation journal."""
from .action_evidence import _id
from .desk_placement import _number
from .table_transfer import _SLOTS, _STORAGE, _SWAP, _read
from .topagent_effect import _external
from .topagent_memory import _visible, reviewed_identity
from .v6_chains import _swap_step
from .v6_log import _matches


def _inventory(row):
    """Join independently identified slots to the objects visible in this frame."""
    facts, data = row["facts"], row["data"]
    table = facts.get("table_id")
    if (not _id(row["station_id"]) or data.get("robot_station", row["station_id"]) != row["station_id"]
            or not _id(facts.get("table_instance_id")) or facts["table_instance_id"] in data["objects"]
            or facts["table_instance_id"] == row["station_id"] or not _id(facts.get("viewpoint"))
            or not _id(row.get("review_ref"))
            or facts.get("cup_area_visibility") != "full" or not _visible(data, table)
            or not _matches(data["objects"][table], noun="table")):
        return None
    raw = facts.get("slots")
    if not isinstance(raw, dict):
        return None
    slot_rows, local_ids = {}, {}
    for slot, cup in raw.items():
        if cup is None:
            slot_rows[slot] = None
            continue
        if not reviewed_identity(data, cup):
            return None
        local = cup.get("object_id")
        if not _visible(data, local) or local in local_ids.values():
            return None
        observed = data["objects"][local]
        if not _external(observed) or not _matches(observed, noun="cup", on=table, placement_status="direct"):
            return None
        item = cup["instance_id"]
        slot_rows[slot] = dict(id=item, kind="cup", color=observed.get("color"), stable=cup.get("stable"))
        local_ids[item] = local
    if set(local_ids.values()) != {oid for oid, item in data["objects"].items() if _matches(item, noun="cup", on=table)}:
        return None
    keys = _SLOTS + _STORAGE if row["stage"] == "long" else _SLOTS
    positions, colors, stop = _read(dict(slots=slot_rows), keys)
    if stop:
        return None
    return dict(positions=positions, colors=colors, locals=local_ids, table=facts["table_instance_id"],
                view=facts["viewpoint"], observation=row["observation_id"], station=row["station_id"])


def _order(view):
    return [view["colors"].get(view["positions"].get(slot)) for slot in _SLOTS]


def slot_bindings(slots):
    """Compare both physical occupants and their same-image detections with the P0 check."""
    if isinstance(slots, dict):
        slots = [slots[key] for key in _SLOTS]
    if not isinstance(slots, list) or len(slots) != len(_SLOTS):
        raise ValueError("three_slot_bindings_required")
    return [None if item is None else [item["instance_id"], item["object_id"]] for item in slots]


def _candidate(skill, view, src, dst, facts, geometry):
    item = view["positions"][src]
    if skill == "move_slot":
        args = dict(cup_id=view["locals"][item], src=_SLOTS.index(src), dst=_SLOTS.index(dst))
    else:
        args = dict(cup_id=view["locals"][item], destination=dst)
    required = ("hands_clear", "path_clear", "same_surface", geometry)
    missing = [key for key in required if facts.get(key) is not True]
    if skill == "move_slot":
        offset = facts.get("offset_m")
        if facts.get("axis_verified") is not True or not _number(offset) or not .06 <= abs(offset) <= .16:
            missing.append("measured_axis_and_offset")
    if dst in view["positions"] or any(facts.get(k) is False for k in required):
        return dict(decision="pause", reason="move_geometry_conflict", target=item)
    if missing:
        return dict(decision="observe", reason="move_geometry_required", missing=missing)
    result = dict(decision="review_action", reason=geometry, next_skill=skill, target=item, bindings=args)
    if skill == "move_slot":
        result["offset_m"] = offset
        result["slot_bindings"] = slot_bindings(facts["slots"])
        result["table_instance_id"] = view["table"]
    return result


def _move_effect(action, view, previous, candidate, facts):
    """Compare exact slot occupancy and the independently reviewed movement list."""
    if candidate.get("decision") != "review_action" or not previous:
        return None, "pre_action_table_evidence_required"
    if (action["skill"] != candidate["next_skill"]
            or action["args"].keys() != candidate["bindings"].keys()
            or not _matches(action["args"], **candidate["bindings"])):
        return False, "unexpected_cup_action"
    target = candidate["target"]
    positions = previous["positions"].copy()
    if action["skill"] == "move_slot":
        src, dst = (_SLOTS[candidate["bindings"][k]] for k in ("src", "dst"))
    else:
        src = next(slot for slot, item in positions.items() if item == target)
        dst = candidate["bindings"]["destination"]
    positions[dst] = positions.pop(src)
    if view["positions"] != positions:
        return False, "cup_slot_transition_conflict"
    p0 = (action["skill"] == "move_slot" and action.get("verified") is True
          and action.get("reason") == "single_cup_placement_confirmed")
    moved = facts.get("moved_object_ids")
    if moved is not None and moved != [target]:
        return False, "unexpected_cup_movement"
    flags = ("hands_clear", "released", "protected_stationary")
    if any(facts.get(key) is False for key in (*flags, "other_table_unchanged")):
        return False, "cup_release_or_protection_conflict"
    if not p0 and (moved != [target] or any(facts.get(key) is not True for key in flags)):
        return None, "independent_table_effect_required"
    if action["skill"] == "move_slot":
        offset = facts.get("final_plan_offset_m")
        if offset is not None or not p0:
            if not _number(offset):
                return None, "final_plan_offset_required"
            if abs(offset - candidate["offset_m"]) > 1e-6:
                return False, "final_plan_offset_conflict"
        gate = candidate["reason"]
        process_flag = {"bypass_clear": "bypassed_protected_cup", "regrasp_clear": "regrasp_observed"}.get(gate)
        if process_flag and facts.get(process_flag) is False:
            return False, "bypass_or_regrasp_conflict"
        if process_flag and facts.get(process_flag) is not True:
            return None, "independent_bypass_or_regrasp_required"
    return True, "cup_slot_transition_confirmed"


def review_table(rows):
    """Follow the observed order, cup identities, effects, and final sign-in clearance."""
    confirmed, views = [], {}
    phase, demo_anchor, sign_in = "reference", None, None
    result = dict(decision="observe", reason="long_table_reference_required", station="long")

    def finish(decision, reason, **details):
        return dict(decision=decision, reason=reason, confirmed=confirmed.copy(), **details)

    for row in rows:
        facts, action = row["facts"], row["action"]
        expected = "brown" if phase in ("arrange", "final") else "long"
        if row["stage"] != expected:
            if action:
                return finish("pause", "action_at_wrong_table", failure=True)
            if result.get("decision") == "review_action":
                result = dict(decision="observe", reason="recheck_current_table_before_action", station=expected)
            continue
        view = _inventory(row)
        if view is None:
            if action:
                return finish("observe", "current_two_cup_inventory_required", station=expected)
            result = dict(decision="observe", reason="current_two_cup_inventory_required", station=expected)
            continue
        previous = views.get(expected)
        if previous and any(view[k] != previous[k] for k in ("colors", "table", "view", "station")):
            return finish("pause" if action else "clarify", "table_or_cup_identity_changed",
                          **({"failure": True} if action else {}))
        other = views.get("long" if expected == "brown" else "brown")
        if other:
            if (view["table"] == other["table"] or view["station"] == other["station"]
                    or view["colors"].keys() & other["colors"].keys()):
                return finish("clarify", "four_distinct_cups_on_distinct_tables_required")
            if view["view"] != other["view"]:
                return finish("observe", "matched_table_viewpoint_required", station=expected)
            anchor = demo_anchor if expected == "long" else sign_in if phase == "final" else other["observation"]
            key = "brown_unchanged_since" if expected == "long" else "long_unchanged_since"
            if facts.get(key) != anchor or facts.get("other_table_unchanged") is not True:
                if facts.get("other_table_unchanged") is False:
                    return finish("pause", "other_table_changed", **({"failure": True} if action else {}))
                if action:
                    return finish("observe", "other_table_continuity_required", station=expected, missing=[key])
                result = dict(decision="observe", reason="other_table_continuity_required", station=expected,
                              missing=[key])
                continue
        if action:
            status, reason = _move_effect(action, view, previous, result, facts)
            if status is not True:
                if status is False:
                    return finish("pause", reason, failure=True)
                return finish("observe", reason, station=expected)
            confirmed.append(action["call_id"])
        elif (previous and previous["positions"] != view["positions"]):
            return finish("clarify", "unrequested_table_change")
        if not previous and set(view["positions"]) != {"left", "right"}:
            return finish("pause", "initial_table_slots_conflict")
        views[expected] = view
        if action:
            result = dict(decision="observe", reason="refresh_table_after_verified_move", station=expected)
            continue
        if phase == "reference":
            reference = _order(view)
            phase = "arrange"
            result = dict(decision="observe", reason="brown_table_layout_required", station="brown",
                          reference_order=reference)
        elif phase in ("arrange", "final"):
            demo = _order(view)
            if demo == reference:
                if facts.get("grasp_clear") is not True:
                    result = dict(decision="observe", reason="demo_grasp_clearance_required", station="brown")
                    continue
                if phase == "final":
                    return finish("complete", "demo_and_sign_in_verified", reference_order=reference)
                demo_anchor, phase = row["observation_id"], "store"
                result = dict(decision="observe", reason="long_table_availability_required", station="long",
                              reference_order=reference, demo_order=demo)
                continue
            move = _swap_step(reference, demo)
            if phase == "final" or move is None:
                return finish("pause", "demo_order_conflict")
            src, dst = move
            geometry = next(gate for s, d, gate in _SWAP if (s, d) == (_SLOTS[src], _SLOTS[dst]))
            result = _candidate("move_slot", view, _SLOTS[src], _SLOTS[dst], facts, geometry)
        elif facts.get("in_use") is not False:
            if facts.get("in_use") is True:
                result = dict(decision="wait", reason="long_table_in_use", station="long")
            else:
                result = dict(decision="observe", reason="long_table_availability_required", station="long")
        elif view["positions"].keys() == set(_STORAGE):
            if facts.get("signup_clear") is True:
                sign_in, phase = row["observation_id"], "final"
                result = dict(decision="observe", reason="final_brown_table_required", station="brown")
            else:
                result = dict(decision="observe", reason="sign_in_clearance_required", station="long")
        else:
            src, dst = ("left", "store1") if "left" in view["positions"] else ("right", "store2")
            result = _candidate("store_old_cup", view, src, dst, facts, "storage_clear")
    return dict(result, confirmed=confirmed.copy())
