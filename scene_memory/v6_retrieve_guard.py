"""Check task 04 instance continuity within an offline V6 observation journal."""

from .action_evidence import _id


_FIELDS = {
    ("retrieve", "observe"): ("cup_empty", "small_ids"),
    ("retrieve", "verify_effect"): ("home_ids", "used_cup_id", "protected_cup_id"),
    ("demo", "observe"): ("home_ids", "empty_cup_id", "protected_cup_id"),
    ("demo", "verify_effect"): ("home_ids", "used_cup_id", "protected_cup_id"),
}
_CONFIRMED = (True, "cup_evidence_confirmed")


def fields(goal, kind) -> tuple[str, ...]:
    """Add evidence fields to a small-table, demo, or cup-effect view request."""
    return _FIELDS.get((goal, kind), ())


def _result(*checks):
    for status in (False, None):
        for check in checks:
            if check[0] is status:
                return check
    return _CONFIRMED


def _identity(actual, expected, role):
    if not _id(actual) or not _id(expected):
        return None, f"{role}_identity_unknown"
    if actual != expected:
        return False, f"{role}_identity_changed"
    return _CONFIRMED


def _flag(facts, key, conflict, missing):
    if facts.get(key) is False:
        return False, conflict
    if facts.get(key) is not True:
        return None, missing
    return _CONFIRMED


def _instance(facts, key, color):
    items = facts.get(key)
    return items.get(color) if isinstance(items, dict) else None


def _inventory(facts, key, colors):
    items = facts.get(key)
    if not isinstance(items, dict):
        return None, "cup_inventory_unknown"
    ids = [value for value in items.values() if _id(value)]
    if items.keys() - colors or len(ids) != len(set(ids)):
        return False, "cup_inventory_conflict"
    if items.keys() != colors or len(ids) != len(colors):
        return None, "cup_inventory_unknown"
    return _CONFIRMED


def _journal(state):
    # V6 validates the view envelope before recording an observation. Pair it
    # with its request to distinguish a source view from an action-effect view.
    requests, views, passed = {}, [], set()
    for row in state["log"]:
        if row["event"] == "request":
            requests[row["request"]["call_id"]] = row
        elif row["event"] == "observation":
            request_row = requests.get(row["call_id"])
            request = request_row["request"] if request_row else {}
            if (request.get("subgoal_id") == row["subgoal"]
                    and request.get("scene_version") == row["scene_version"]
                    and request.get("after_call") == row["after_call"]):
                views.append((request, row))
        elif row["event"] == "verification" and row["verdict"] == "passed":
            passed.add((row["action_id"], row["evidence_id"], row["frame_id"]))
    return requests, views, passed


def _input_frame(views, action):
    request = action.get("request", {})
    return next((row["observed"] for view, row in views
                 if view["kind"] == "observe" and view["subgoal_id"] == request.get("subgoal_id")
                 and row["frame_id"] == action.get("input_frame")
                 and row["scene_version"] == request.get("scene_version")
                 and row["after_call"] == request.get("after_call")), {})


def _home(facts, target, protected, target_id, protected_id, *, before):
    involved_id = "empty_cup_id" if before else "used_cup_id"
    return _result(
        _inventory(facts, "home_ids", {target, protected}),
        _identity(_instance(facts, "home_ids", target), target_id, "target"),
        _identity(_instance(facts, "home_ids", protected), protected_id, "protected"),
        _identity(facts.get(involved_id), target_id, "target"),
        _identity(facts.get("protected_cup_id"), protected_id, "protected"),
        _flag(facts, "other_unchanged", "protected_cup_moved", "protected_motion_unknown"),
        _flag(facts, "cup_empty", "cup_nonempty", "cup_empty_unknown") if before else _CONFIRMED,
    )


def check(goal, kind, state, facts) -> tuple[bool | None, str]:
    """Return a verdict from the current same-frame facts and accepted history."""
    if not fields(goal, kind):
        return True, "not_applicable"
    if kind == "observe" and facts.get("cup_empty") is False:
        return False, "cup_nonempty"
    if (goal == "demo" or kind == "verify_effect") and facts.get("other_unchanged") is False:
        return False, "protected_cup_moved"

    requests, views, passed = _journal(state)
    departures = [row["observed"] for request, row in views
                  if request["subgoal_id"] == "retrieve" and request["kind"] == "observe"
                  and request["after_call"] is None and "home_cups" in request["fields"]
                  and row["observed"].get("home_cups") in (["blue"], ["white"])]
    if not departures:
        return None, "departure_identity_unknown"
    protected = departures[0]["home_cups"][0]
    target = "white" if protected == "blue" else "blue"
    departure_ids = [_instance(view, "home_ids", protected) for view in departures]
    protected_id = next((value for value in departure_ids if _id(value)), None)
    if any(view["home_cups"] != [protected] for view in departures) or any(
            _id(value) and value != protected_id for value in departure_ids):
        return False, "protected_identity_changed"
    departure = next((_inventory(view, "home_ids", {protected}) for view in departures
                      if _id(_instance(view, "home_ids", protected))), (None, "protected_identity_unknown"))

    source_ids = [_instance(row["observed"], "small_ids", target) for request, row in views
                  if request["subgoal_id"] == "retrieve" and request["kind"] == "observe"
                  and "small_cups" in request["fields"] and row["observed"].get("small_cups") == [target]]
    target_id = next((value for value in source_ids if _id(value)), None)
    if any(_id(value) and value != target_id for value in source_ids):
        return False, "target_identity_changed"
    if target_id is not None and target_id == protected_id:
        return False, "cup_inventory_conflict"

    def source_check(view):
        cups = view.get("small_cups")
        candidate = ((None, "small_table_cup_unknown") if not isinstance(cups, list) else
                     _CONFIRMED if cups == [target] else (False, "small_table_cup_conflict"))
        return _result(candidate, _inventory(view, "small_ids", {target}),
                       _identity(_instance(view, "small_ids", target), target_id, "target"),
                       _flag(view, "cup_empty", "cup_nonempty", "cup_empty_unknown"))

    if goal == "retrieve" and kind == "observe":
        return _result(departure, source_check(facts))

    if goal == "retrieve":
        retrieval = requests.get(state["after_call"], {})
    else:
        retrieval = next((row for row in requests.values()
                          if row["request"].get("skill") == "retrieve_cup"), {})
    retrieval_request = retrieval.get("request", {})
    source = source_check(_input_frame(views, retrieval) if retrieval_request.get("skill") == "retrieve_cup" else {})
    if goal == "retrieve":
        return _result(departure, source, _home(facts, target, protected, target_id, protected_id, before=False))

    action_id = retrieval_request.get("call_id")
    returned = next((row["observed"] for request, row in reversed(views)
                     if request["kind"] == "verify_effect" and request["after_call"] == action_id
                     and (action_id, request["call_id"], row["frame_id"]) in passed), {})
    return_check = _home(returned, target, protected, target_id, protected_id, before=False)
    before = kind == "observe"
    current = _home(facts, target, protected, target_id, protected_id, before=before)
    if before:
        return _result(departure, source, return_check, current)
    tilt = requests.get(state["after_call"], {})
    tilt_view = _input_frame(views, tilt) if tilt.get("request", {}).get("skill") == "tilt_empty" else {}
    pre_tilt = _home(tilt_view, target, protected, target_id, protected_id, before=True)
    return _result(departure, source, return_check, pre_tilt, current)
