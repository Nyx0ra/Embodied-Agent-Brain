"""Task 03 observation provider for the offline V6 host.

Each accepted image carries its own observed fields and bounded exposure
in seconds. Process records come from independent observations of the
action, never from the skill receipt. Delivery order has no time meaning.
"""
from .action_evidence import _id
from .desk_placement import _vector
from .meeting_cleanup import _PEDAL_PHASES
from .v6_cleanup_guard import _history
from .v6_host_provider import _pending, _send
from .v6_log import digest

_LANDING = ("lift", "contact", "stable", "release", "withdraw")
_RETURN = ("returned", "settled")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _interval(value):
    _require(_vector(value, 2) and 0 <= value[0] <= value[1], "invalid time bounds")
    return value


def _order(events, names):
    """False for a proven reversal, None for missing or overlapping bounds."""
    known = [(i, events[k]) for i, k in enumerate(names) if k in events]
    if any(a[0] > b[1] for i, a in known for j, b in known if i < j):
        return False
    if len(known) == len(names) and all(a[1] < b[0] for (_, a), (_, b) in zip(known, known[1:])):
        return True
    return None


def _events(view, names, ids, anchor):
    facts = view["observed"]
    records = view.get("events", [])
    _require(isinstance(records, list), "invalid event list")
    events, seen, sources = {}, set(), set()
    for item in records:
        key = item.get("kind")
        ref = item.get("source_ref")
        _require(key in names and key not in seen and _id(ref) and ref not in sources,
                 "invalid or duplicate event")
        seen.add(key)
        sources.add(ref)
        _require(item.get("method") == "independent_observation"
                 and all(item.get(k) == view[k] for k in ("run_id", "task_id", "clock_id"))
                 and item.get("action_id") == view["after_call"]
                 and all(_id(item.get(k)) and item[k] == facts.get(k) for k in ids),
                 "unlinked process evidence")
        if item.get("verified") is not True or item.get("interval_s") is None:
            continue
        start, end = _interval(item["interval_s"])
        if anchor is None:
            continue
        _require(anchor["clock_id"] == view["clock_id"] and anchor["upper_s"] < start
                 and end < view["exposure_s"][0], "process outside measurement window")
        events[key] = (start, end)
    return events


def _pedal(view, anchor):
    events = _events(view, _PEDAL_PHASES, ("carton_id", "bin_id", "box_id"), anchor)
    order = _order(events, _PEDAL_PHASES)
    if order is None:
        return {}
    # Include only observed phases. Even a partial proven reversal blocks.
    return dict(phases=sorted(events, key=events.get))


def _landing(view, anchor):
    events = _events(view, (*_LANDING, "continuous_two_hand_hold"), ("box_id", "mat_id"), anchor)
    hold = events.get("continuous_two_hand_hold")
    held = None
    if hold and "lift" in events and "contact" in events:
        lift, contact = events["lift"], events["contact"]
        if hold[0] <= lift[0] and hold[1] >= contact[1]:
            held = True
    return dict(held_with_both_hands=held, stable_before_release=_order(events, _LANDING))


def _return(view, anchor, source):
    events = _events(view, _RETURN, ("box_id", "mat_id", "zone_id"), anchor)
    result = dict(returned_and_settled=_order(events, _RETURN))
    records = view.get("equipment", {})
    _require(isinstance(records, dict), "invalid equipment observations")
    unchanged = {}
    for key, item in records.items():
        _require(_id(key) and _id(item.get("source_ref")) and item.get("id") == key
                 and item.get("method") == "independent_comparison"
                 and item.get("before") == source["frame_id"] and item.get("after") == view["frame_id"]
                 and item.get("action_id") == view["after_call"]
                 and item.get("run_id") == view["run_id"] and item.get("task_id") == view["task_id"],
                 "unlinked equipment comparison")
        if item.get("verified") is True and type(item.get("unchanged")) is bool:
            unchanged[key] = item["unchanged"]
    if unchanged:
        result.update(equipment_reference=source["frame_id"], equipment_unchanged=unchanged)
    return result


def accept_cleanup_view(port, view):
    """Consume a scoped synthetic view, leaving skill scheduling to the host.

    observed contains directly observed V6 fields only. Event intervals
    bound phase times on the image clock, strictly between source and
    result exposures. Return uses landing as its source, while equipment
    comparisons use the last pre-move frame. A continuous hold
    interval certifies support throughout its duration. A stable end pose
    alone cannot establish stability before release. Unmeasured facts remain
    unknown. Invalid provenance is rejected without consuming the request.
    """
    packet = _pending(port, "03", view, "frame_id")
    req = packet["request"]
    state = port.run.state
    inputs = state["guard_config"].get("cleanup_sources", {})
    _require(_id(view.get("clock_id")) and _id(view.get("source_ref"))
             and view.get("method") == "independent_observation"
             and view.get("verified") is True and isinstance(view.get("observed"), dict),
             "missing observation provenance")
    start, end = _interval(view.get("exposure_s"))
    _require(all(view["clock_id"] == row["clock_id"] and start > row["upper_s"]
                 and view["source_ref"] != row["source_ref"] for row in inputs.values()),
             "reused image, wrong clock or stale exposure")
    observed = view["observed"]
    _require(not observed.keys() & {"control_accepted", "phases", "held_with_both_hands", "stable_before_release",
                                   "returned_and_settled", "equipment_reference", "equipment_unchanged"},
             "unverified process summary")
    goal, kind = req["subgoal_id"], req["kind"]
    returning = goal == "box" and "equipment_reference" in req["fields"]
    process = returning or (goal in ("discard", "box") and kind == "verify_effect")
    _require((returning or "equipment" not in view) and (process or "events" not in view),
             "unexpected process records")
    derived = {}
    if "control" in view:
        # This confirmation is a prerequisite to scheduling. A future
        # move_box call does not exist yet and cannot be credited here.
        control = view["control"]
        _require("control_accepted" in req["fields"] and isinstance(control, dict)
                 and _id(control.get("source_ref")) and control["source_ref"] != view["source_ref"]
                 and all(control.get(k) == view[k] for k in ("run_id", "task_id", "call_id", "frame_id"))
                 and all(_id(control.get(k)) and control[k] == observed.get(k) for k in ("box_id", "mat_id")),
                 "unlinked control confirmation")
        if control.get("verified") is True and type(control.get("accepted")) is bool:
            derived["control_accepted"] = control["accepted"]
    if process:
        _, actions, effects, _ = _history(state)
        call = req["after_call"]
        source = actions.get(call)
        _require(source and (not returning or call in effects), "unlinked action")
        prior = effects[call] if returning else source
        anchor = inputs.get(prior["frame_id"])
        try:
            if returning:
                derived = _return(view, anchor, source)
            elif goal == "discard":
                derived = _pedal(view, anchor)
            else:
                derived = _landing(view, anchor)
        except (TypeError, AttributeError, KeyError) as exc:
            raise ValueError("invalid process record") from exc
    evidence = dict(source_ref=view["source_ref"], clock_id=view["clock_id"], upper_s=end,
                    sha256=digest(view))
    result = _send(port, packet, view, view["frame_id"], observed, derived)
    state["guard_config"].setdefault("cleanup_sources", {})[view["frame_id"]] = evidence
    return result
