"""Read-only decisions over TopAgent observations, including across replans.

Use the host session as the journal. A verified call stays in the progress
list even when its object binding expires. No step or observation is edited.
"""
from .cup_memory_trial import SLOTS, choose, remember
from .topagent_preflight import before_action


def _named(value):
    return isinstance(value, str) and value and value.strip() == value


def reviewed_identity(data, item, *, key="instance_id"):
    """Keep physical IDs separate from image-local IDs, colour and tracker labels."""
    from .topagent_effect import _external

    if not _external(item):
        return False
    uid = item.get(key)
    oid = item.get("object_id")
    objects = data.get("objects", {})
    return (_named(uid) and _named(oid) and oid in objects and uid not in objects
            and uid.lower() not in ("blue", "white", "pink", "cup", "bowl")
            and objects[oid].get("visible", True) is True
            and item.get("identity_method") in ("physical_marker", "independent_review")
            and _named(item.get("identity_ref")) and item.get("identity_verified") is True)


def _placement_conflict(source, oid):
    return (source.get("relation_review", {}).get("placement", {}).get(oid) == "conflict"
            or source.get("objects", {}).get(oid, {}).get("placement_status") == "conflict")


def _visible(source, oid):
    item = source.get("objects", {}).get(oid) if _named(oid) else None
    return (isinstance(item, dict) and item.get("id", oid) == item.get("object_id", oid) == oid
            and not _placement_conflict(source, oid)
            and item.get("occluded", False) is False and item.get("inside") is None
            and item.get("held_by") is None)


def review_group(source, *, nouns=("water bottle",), count=3, destination="seat_side"):
    """Inventory capacity for a single observation, never proof of physical identity.

    The caller supplies the goal. Destination denotes intent only. The same
    candidate cannot fill multiple positions in the goal.
    """
    if (not isinstance(nouns, (tuple, list)) or not nouns or not all(map(_named, nouns))
            or type(count) is not int or count <= 0 or not _named(destination)
            or len(source.get("frames", ())) > 1 or source.get("source_kind") == "map"):
        raise ValueError("Expected a positive count, named goal and single observation")
    candidates = [oid for oid, item in source["objects"].items()
                  if _visible(source, oid) and item.get("noun", item.get("label")) in nouns]
    shortfall = max(0, count - len(candidates))
    return dict(candidate_ids=candidates, count=count, destination=destination,
                shortfall=shortfall, execution_authorized=False,
                decision="needs_distinct_items" if shortfall else "check_task_conditions")


def _cups(data):
    """Slots are in a common desk-local frame. Only explicit None means vacant."""
    slots = data.get("cup_slots")
    if (data.get("cup_area_visibility") != "full" or not isinstance(slots, dict)
            or set(slots) != set(SLOTS) or not _named(data.get("station_id"))):
        return "?"
    view = ""
    for slot in SLOTS:
        oid = slots[slot]
        if oid is None:
            view += "0"
            continue
        if not _visible(data, oid):
            return "?"
        item = data["objects"][oid]
        if item.get("noun", item.get("label")) != "cup":
            return "?"
        view += {"blue": "B", "white": "W"}.get(item.get("color"), "?")
    return view


def _station_view(observation, reviews):
    """Join trusted slot coverage when the host stores only the objects."""
    data = observation["data"]
    linked = [r for r in reviews if r["observation_id"] == observation["observation_id"]]
    if not linked:
        return data
    fields = ("station_id", "cup_area_visibility", "cup_slots")
    keys = ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")
    if (len(linked) != 1 or linked[0].get("verified") is not True
            or any(not _named(data.get(k)) or linked[0].get(k) != data[k] for k in keys)
            or any(k not in linked[0] or k in data and linked[0][k] != data[k] for k in fields)):
        raise ValueError("Conflicting or unlinked cup slots")
    return dict(data, **{k: linked[0][k] for k in fields})


def _distinct_history(state, observations, completed, current, role, identities, policy):
    """Resolve only separately verified association records for this run.

    Neither equality nor inequality of frame-local IDs says anything about
    whether the previous step moved the current object.
    """
    links = {}
    for row in identities:
        if (row.get("verified") is not True or row.get("run_id") != state["run_id"]
                or row.get("task_id") != state["task_id"]
                or not all(_named(row.get(k)) for k in
                           ("observation_id", "object_id", "instance_id", "evidence_ref"))):
            continue
        key = (row["observation_id"], row["object_id"])
        if links.setdefault(key, row["instance_id"]) != row["instance_id"]:
            return "needs_identity"
    seen = set()
    for call in completed:
        obs = next((o for o in reversed(observations) if o["seq"] < call["seq"]), None)
        oid = call["args"].get(role)
        if (not obs or obs["scene_version"] != call["scene_version"]
                or oid not in review_group(obs["data"], **policy)["candidate_ids"]):
            return "needs_identity"
        instance = links.get((obs["observation_id"], oid))
        if not instance:
            return "needs_identity"
        if instance in seen:
            return "duplicate_history"
        seen.add(instance)
    if current is None:
        return "group_complete"
    if current not in links:
        return "needs_identity"
    if links[current] in seen:
        return "already_used"
    return "check_task_conditions"


def review_action(session, step_id, *, group=None, departure=None, invalidated_seq=None,
                  identities=(), slot_reviews=()):
    """Extend before_action with optional group or borrowed-cup constraints.

    group specifies skill, role (e.g. water_id) and review_group options.
    departure identifies the original covered cup observation in this session.
    Supply the host sequence at a wait or external change as invalidated_seq.
    Only host progress is reported, never a physical success judgement.
    """
    if group is not None and departure is not None:
        raise ValueError("Use one action policy per step")
    if invalidated_seq is not None and (type(invalidated_seq) is not int or invalidated_seq < 0):
        raise ValueError("Invalid observation cutoff")
    state = session.state
    observations = [o for o in state["observations"]
                    if o["subject"] == "world" or "objects" in o["data"]]
    verified = list(dict.fromkeys(state["verified_actions"]))
    report = dict(before_action(session, step_id), verified_calls=verified)
    if departure is not None:
        start = next((o for o in observations if o["observation_id"] == departure), None)
        departure_data = _station_view(start, slot_reviews) if start else {}
        report["memory"] = remember(_cups(departure_data))
    if report["decision"] not in ("bindings_current", "rebind", "inspect_roles"):
        return report
    step = next(s for s in state["steps"] if s["id"] == step_id)
    obs = observations[-1]
    data = obs["data"]
    completed = [state["calls"][cid] for cid in verified]
    cutoff = max([invalidated_seq or 0] + [c["settled_seq"] for c in state["calls"].values()
                 if c.get("role") == "action" and c.get("settled_seq") is not None])
    if obs["seq"] <= cutoff:
        return dict(report, decision="observe")
    if report["decision"] != "bindings_current":
        return report
    if any(_placement_conflict(data, step["args"][k]) for k in report["binding_calls"]):
        return dict(report, decision="recheck_placement")
    if departure is not None:
        data = _station_view(obs, slot_reviews)
        if (not report["memory"] or start["seq"] >= obs["seq"]
                or departure_data["station_id"] != data.get("station_id")):
            return dict(report, decision="needs_departure_or_return")
        choice = choose(report["memory"], _cups(data))
        if not choice:
            return dict(report, decision="recheck_cups")
        target = data["cup_slots"][choice["selected"]]
        protected = data["cup_slots"][choice["leave"]]
        correct = (step["args"].get("cup_id") == target
                   and step["args"].get("protected_id", protected) == protected)
        return dict(report, target_id=target, protected_id=protected,
                    decision="check_task_conditions" if correct else "rebind_cups")
    if group is None:
        return report
    policy = dict(group)
    skill, role = policy.pop("skill"), policy.pop("role")
    if skill != step["skill"] or role not in report["binding_calls"]:
        return dict(report, decision="inspect_roles")
    capacity = review_group(data, **policy)
    prior = [call for call in completed if call["skill"] == skill]
    report.update(group=capacity, verified_group_calls=[c["call_id"] for c in prior])
    args = step["args"]
    if any(a.get("destination") != capacity["destination"]
           for a in [args] + [c["args"] for c in prior]):
        return dict(report, decision="check_destination")
    current = None if len(prior) >= capacity["count"] else (obs["observation_id"], args[role])
    if prior:
        result = _distinct_history(state, observations, prior, current, role, identities, policy)
        if result != "check_task_conditions":
            return dict(report, decision=result)
    if args[role] not in capacity["candidate_ids"]:
        return dict(report, decision="rebind")
    if capacity["shortfall"] > len(prior):
        return dict(report, decision="needs_distinct_items")
    return dict(report, decision="check_task_conditions")
