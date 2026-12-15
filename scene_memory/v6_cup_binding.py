"""Bind task 04 table inventories to the current offline V6 request.

The provider owns the calibrated table footprints and independent two-cup
registry. Each observation must contain measured centres and physical IDs.
No trust is placed in a detector track or in the colour of a missing item.
"""
from math import dist

from .action_evidence import _id
from .desk_placement import _number, _vector
from .v6_cup import COLORS
from .v6_log import digest


def _scope(packet):
    req = packet["request"]
    fields = set(req["fields"])
    roles = [k for k in ("home", "long", "small") if k + "_cups" in fields]
    if (packet.get("protocol") != "619-v6-offline/1" or not _id(packet.get("run_id"))
            or req.get("execution_authorized") is not False
            or not all(_id(req.get(k)) for k in ("task_id", "call_id"))
            or type(req["scene_version"]) is not int or req["scene_version"] < 0):
        raise ValueError("invalid V6 request")
    if req["kind"] == "observe" and len(roles) == 1:
        role = roles[0]
    elif req["kind"] == "verify_effect" and not roles and "used_cup_id" in fields:
        role = "home"
    else:
        raise ValueError("expected a task 04 cup request")
    first = req["kind"] == "observe" and req["subgoal_id"] == "retrieve"
    if (req["subgoal_id"] not in ("retrieve", "demo") or (not first and role != "home")
            or (first and (req["scene_version"] != 0 or req["after_call"] is not None))
            or (not first and (req["scene_version"] < 1 or not _id(req["after_call"])))):
        raise ValueError("inconsistent task 04 stage")
    return req, fields, role, first


def bind_cups(packet, observation, *, tables, previous=None):
    """Return requested cup facts only, plus an owner-held binding for later calls.

    Keep the last accepted binding per run. Unusable frames and conflicts must
    not advance it. Carry permission, continuous protection, audience readiness
    and action success remain external. A verified nonempty cup yields False.
    A ready inventory can therefore also be a reason for the host to stop.
    """
    missing, conflicts, facts = [], [], {}
    obs = observation

    def result(binding=None):
        status = "conflict" if conflicts else "unknown" if missing else "ready"
        return dict(status=status, facts={} if conflicts else facts, missing=missing,
                    conflicts=conflicts, binding=binding if status == "ready" else None)

    def require(row, key, test, name=None):
        value = row.get(key)
        if value is None:
            missing.append(name or key)
        elif not test(value):
            conflicts.append(name or key)

    try:
        req, fields, role, first = _scope(packet)
        layout = digest(tables)
        digest(obs)
        if not isinstance(obs, dict):
            raise ValueError
        for key in ("task_id", "call_id", "subgoal_id", "scene_version", "after_call"):
            if key not in obs or type(obs[key]) is not type(req[key]) or obs[key] != req[key]:
                conflicts.append(key)
        if obs.get("run_id") != packet["run_id"]:
            conflicts.append("run_id")
        require(obs, "frame_id", _id)
        require(obs, "frame_seq", lambda x: type(x) is int and x >= 0)
        if obs.get("usable") is not True:
            missing.append("usable")
        if missing or conflicts:
            return result()

        departure = first and role == "home"
        phase = role if first else ("returned" if req["subgoal_id"] == "retrieve"
                                    else "demo" if req["kind"] == "observe" else "tilt")
        history = []
        if previous is not None:
            if (previous["run_id"] != packet["run_id"] or previous["task_id"] != req["task_id"]
                    or previous["layout"] != layout or previous["frame_seq"] >= obs["frame_seq"]
                    or previous["scene_version"] > req["scene_version"]
                    or req["call_id"] in previous["calls"] or obs["frame_id"] in previous["frames"]):
                conflicts.append("stale_or_foreign_binding")
                return result()
            history = previous["frames"]
            # Keep corroborated inventories in order. The host still owns
            # action sequencing, re-observation budgets and verification.
            required = {"long": "home", "small": "long", "returned": "small",
                        "demo": "returned", "tilt": "demo"}
            prior = previous["phase"]
            if (previous["protected"] not in COLORS or prior not in (phase, required.get(phase))
                    or (prior != phase and not previous["can_continue"])
                    or (previous["scene_version"] == req["scene_version"]
                        and previous["after_call"] != req["after_call"])):
                conflicts.append("inconsistent_cup_history")
                return result()
        elif not departure:
            missing.append("departure_binding")
            return result()

        registry = tables["cup_ids"]
        names = ("home", "long", "small")
        ids = [tables[k]["table_id"] for k in names]
        if (not all(map(_id, ids)) or len(set(ids)) != len(ids)
                or not _id(tables["map_version"]) or tables["unit"] != "m"
                or set(registry) != COLORS or not all(map(_id, registry.values()))
                or len(set(registry.values())) != 2):
            raise ValueError
        table = tables[role]
        bounds = table["bounds_m"]
        if (not _vector(bounds, 4) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]
                or not _id(table["coordinate_frame"])):
            raise ValueError
        for key in ("map_version", "unit", "table_id", "coordinate_frame"):
            expected = tables[key] if key in ("map_version", "unit") else table[key]
            require(obs, key, lambda value: value == expected)
        for key in ("table_verified", "inventory_complete"):
            if obs.get(key) is not True:
                missing.append(key)
        cups = obs.get("cups")
        if not isinstance(cups, list):
            missing.append("cups")
            return result()
        inventory, regions = {}, []
        for cup in cups:
            if cup.get("frame_ref") != obs["frame_id"]:
                conflicts.append("cup.frame_ref")
            if (cup.get("color_confirmed") is not True or cup.get("occluded") is not False
                    or cup.get("support_verified") is not True):
                missing.append("visible_supported_color")
            if (cup.get("identity_method") not in ("physical_marker", "independent_review")
                    or not _id(cup.get("identity_ref")) or cup.get("identity_verified") is not True):
                missing.append("independent_identity")
            color, uid = cup.get("color"), cup.get("id")
            if color is None or uid is None:
                missing.append("cup_identity")
            elif color not in COLORS or uid != registry[color] or color in inventory:
                conflicts.append("cup_identity")
            else:
                inventory[color] = uid
            xy, radius, error = cup.get("xy_m"), cup.get("radius_m"), cup.get("xy_error_m")
            if xy is None or radius is None or error is None:
                missing.append("footprint")
                continue
            if (not _vector(xy, 2) or not _number(radius) or radius <= 0 or not _number(error)
                    or error < 0 or not _number(radius + error)):
                raise ValueError
            for axis, x in enumerate(xy):
                margin = min(x - bounds[axis], bounds[axis + 2] - x)
                if margin + error < radius:
                    conflicts.append("outside_table")
                elif margin < radius + error:
                    missing.append("table_boundary")
            if any(dist(xy, center) <= total + radius + error for center, total in regions):
                missing.append("unresolved_cup_regions")
            regions.append((xy, radius + error))
        if missing or conflicts:
            return result()

        if departure:
            if len(inventory) != 1:
                facts["home_cups"] = sorted(inventory)
                missing.append("unique_departure")
                return result()
            protected = next(iter(inventory))
            if previous and previous["protected"] != protected:
                conflicts.append("protected_identity_changed")
        else:
            protected = previous["protected"]
        target = next(iter(COLORS - {protected}))
        if first and role != "home" and protected in inventory:
            conflicts.append("protected_at_wrong_table")
        if not first and set(inventory) != COLORS:
            conflicts.append("home_inventory_changed")
        if conflicts:
            return result()
        facts[role + "_cups"] = sorted(inventory)
        facts[role + "_ids"] = inventory
        if not first:
            facts["protected_cup_id"] = inventory[protected]
        if "cup_empty" in fields and target in inventory:
            check = obs.get("contents")
            if not isinstance(check, dict):
                missing.append("cup_empty")
            elif check.get("id") != inventory[target] or check.get("frame_ref") != obs["frame_id"]:
                conflicts.append("contents_binding")
            elif (check.get("interior_visible") is not True or check.get("verified") is not True
                  or not _id(check.get("source_ref")) or type(check.get("empty")) is not bool):
                missing.append("cup_empty")
            else:
                facts["cup_empty"] = check["empty"]
                if check["empty"]:
                    facts["empty_cup_id"] = inventory[target]
        if "used_cup_id" in fields:
            action = obs.get("action_identity")
            if not isinstance(action, dict) or action.get("verified") is not True or not _id(action.get("source_ref")):
                missing.append("used_cup_id")
            elif action.get("call_id") != req["after_call"] or action.get("id") != inventory[target]:
                conflicts.append("action_identity")
            else:
                facts.update(used_cup=target, used_cup_id=inventory[target])
        can_continue = ((phase != "long" or not inventory)
                        and (phase not in ("small", "demo") or facts.get("cup_empty") is True))
        facts = {k: v for k, v in facts.items() if k in fields}
        return result(dict(task_id=req["task_id"], run_id=packet["run_id"], layout=layout,
                           phase=phase, after_call=req["after_call"], can_continue=can_continue,
                           scene_version=req["scene_version"], frame_seq=obs["frame_seq"],
                           calls=[*(previous["calls"] if previous else []), req["call_id"]],
                           frames=[*history, obs["frame_id"]], protected=protected))
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        conflicts.append("invalid_input")
        return result()
