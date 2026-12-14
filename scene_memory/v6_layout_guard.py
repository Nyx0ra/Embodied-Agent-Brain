"""Task 02: verify the two cup pairs against the accepted V6 observation journal.

IDs denote the cups still on each table. A movement record covers the entire
action. The clear-phase observation also spans any waiting since layout approval.
"""
from .action_evidence import _id
from .v6_chains import _cups, _flags, _swap_step
from .v6_retrieve_guard import _input_frame, _inventory, _journal, _result


_BOTH = {"blue", "white"}
_IDS = ("long_ids", "demo_ids", "viewpoint_id")
_MOTION = ("moved_object_ids", "independent_of_executor")
_FIELDS = {
    ("layout", "observe"): _IDS,
    ("layout", "verify_effect"): _IDS + _MOTION + ("reference_slots",),
    ("clear", "observe"): _IDS + ("demo_unchanged", "demo_unchanged_since", "independent_of_executor"),
    ("clear", "verify_effect"): _IDS + _MOTION + ("demo_slots",),
}
_OK = True, "table_evidence_confirmed"


def fields(goal, kind):
    return _FIELDS.get((goal, kind), ())


def _binding(initial):
    # Keep the first valid identity for each role even when that frame needs
    # a retry. The current view must still supply all IDs at once.
    bound = {"long_ids": {}, "demo_ids": {}}
    for data in initial:
        if _id(data.get("viewpoint_id")):
            bound.setdefault("viewpoint_id", data["viewpoint_id"])
        for key in ("long_ids", "demo_ids"):
            if isinstance(data.get(key), dict):
                for color, value in data[key].items():
                    if color in _BOTH and _id(value):
                        bound[key].setdefault(color, value)
    return bound


def _identities(data, bound, remaining):
    checks = []
    ids = []
    for key, colors in (("long_ids", remaining), ("demo_ids", _BOTH)):
        checks.append(_inventory(data, key, colors))
        if not isinstance(data.get(key), dict):
            continue
        for color, item in data[key].items():
            if _id(item):
                ids.append(item)
                if color not in bound[key]:
                    checks.append((None, "missing_initial_cup_identity"))
                elif item != bound[key][color]:
                    return False, "cup_instance_changed"
    if len(set(ids)) != len(ids):
        return False, "shared_cup_identity"
    if not _id(data.get("viewpoint_id")) or "viewpoint_id" not in bound:
        checks.append((None, "missing_viewpoint"))
    elif data["viewpoint_id"] != bound["viewpoint_id"]:
        return False, "viewpoint_changed"
    return _result(*checks)


def _wait_conflict(views, after, bound, reference, remaining, ready):
    # Compare each accepted busy view against the cups remaining at that
    # point. A later continuous record can resolve gaps but not undo a change.
    for req, row in views:
        data = row["observed"]
        if (req["kind"] != "observe" or row["subgoal"] != "clear"
                or row["after_call"] != after or data.get("old_in_use") is not True):
            continue
        old = _cups(data.get("old_cups"))
        if (data.get("demo_unchanged") is False or data.get("demo_ready") is False
                or (data.get("demo_slots") is not None and data["demo_slots"] != reference)
                or (_id(data.get("demo_unchanged_since")) and data["demo_unchanged_since"] != ready)
                or (old is not None and set(old) != remaining)
                or _identities(data, bound, remaining)[0] is False):
            return True
    return False


def _view(goal, data, bound, reference, demo, remaining, *, moved=None, ready=None):
    checks = [_identities(data, bound, remaining)]
    if goal == "layout":
        if data.get("reference_slots") is None:
            checks.append((None, "missing_long_table_order"))
        elif data["reference_slots"] != reference:
            return False, "long_table_order_changed"
        if moved is None:
            checks.append((_flags(data, "same_viewpoint", "distinct_tables", "reach_clear"), "table_binding"))
            if demo == reference:
                checks.append((_flags(data, "demo_ready"), "demo_not_ready"))
    else:
        if demo != reference:
            return False, "layout_unfinished"
        checks.append((_flags(data, "demo_ready"), "demo_not_ready"))
        old = _cups(data.get("old_cups"))
        if old is None:
            checks.append((None, "old_cups_unknown"))
        elif set(old) != remaining:
            return False, "long_inventory_changed"
        if moved is None:
            checks.append((_flags(data, "storage_free" if remaining else "sign_in_ready",
                                  negative=("old_in_use",)), "long_table_unavailable"))
            checks.append((_flags(data, "demo_unchanged"), "demo_continuity"))
            if not _id(ready) or not _id(data.get("demo_unchanged_since")):
                checks.append((None, "missing_layout_anchor"))
            elif data["demo_unchanged_since"] != ready:
                return False, "wrong_layout_anchor"
    if data.get("demo_slots") is None:
        checks.append((None, "missing_demo_order"))
    elif data["demo_slots"] != demo:
        return False, "demo_transition_conflict"
    if moved is not None:
        color = data.get("moved_cup" if goal == "layout" else "stored_cup")
        if color is None:
            checks.append((None, "missing_moved_color"))
        elif color != moved:
            return False, "wrong_moved_color"
        item = bound["demo_ids" if goal == "layout" else "long_ids"].get(moved)
        motion = data.get("moved_object_ids")
        if not isinstance(motion, list) or not all(_id(obj) for obj in motion) or not item:
            checks.append((None, "missing_movement_record"))
        elif motion != [item]:
            return False, "unexpected_movement"
    if (moved is not None or goal == "clear") and data.get("independent_of_executor") is not True:
        checks.append((None, "missing_independent_evidence"))
    status, reason = _result(*checks)
    return _OK if status else (status, reason)


def check(goal, kind, state, facts):
    """Replay the verified prefix, then test the proposed observation or effect."""
    if not fields(goal, kind):
        return True, "not_applicable"
    if goal == "layout" and kind == "observe" and _flags(facts, "same_viewpoint", "distinct_tables") is False:
        return False, "table_binding"
    requests, views, passed = _journal(state)
    initial = [row["observed"] for req, row in views if req["kind"] == "observe"
               and row["subgoal"] == "layout" and row["after_call"] is None
               and _flags(row["observed"], "same_viewpoint", "distinct_tables") is True
               and _cups(row["observed"].get("reference_slots"), slots=True)
               and _cups(row["observed"].get("demo_slots"), slots=True)]
    if not initial:
        return None, "missing_initial_layout"
    bound = _binding(initial)
    reference, demo = initial[0]["reference_slots"], initial[0]["demo_slots"].copy()
    if reference[1] is not None or demo[1] is not None:
        return False, "initial_middle_occupied"
    remaining = _BOTH.copy()
    ready = None
    if goal == "clear":
        anchor = next((row for req, row in reversed(views)
                       if req["kind"] == "observe" and row["subgoal"] == "layout"), None)
        if not anchor:
            return None, "missing_layout_anchor"
        status, reason = _view("layout", anchor["observed"], bound, reference, reference, _BOTH)
        if status is not True:
            return status, reason
        ready = anchor["call_id"]
    verified = state["actions_verified"]
    actions = verified + [state["after_call"]] if kind == "verify_effect" else verified
    after = None
    for action in actions:
        event = requests.get(action, {})
        req = event.get("request", {})
        before = _input_frame(views, event)
        if not before or req.get("after_call") != after:
            return None, "missing_action_source"
        scope = req["subgoal_id"]
        if scope == "clear" and _wait_conflict(views, after, bound, reference, remaining, ready):
            return False, "table_changed_while_waiting"
        status, reason = _view(scope, before, bound, reference, demo, remaining, ready=ready)
        if status is not True:
            return status, reason
        if scope == "layout":
            step = _swap_step(reference, demo)
            params = req["parameters"]
            if (not step or req["skill"] != "move_slot" or type(params.get("src")) is not int
                    or type(params.get("dst")) is not int or step != (params["src"], params["dst"])):
                return False, "unexpected_swap_step"
            src, dst = step
            moved = demo[src]
            if req["target"] != "brown." + moved:
                return False, "wrong_demo_target"
            demo[src], demo[dst] = None, moved
        else:
            if not remaining or req["skill"] != "store_old_cup":
                return False, "unexpected_storage"
            moved = before["old_cups"][0]
            if req["target"] != "long." + moved:
                return False, "wrong_storage_target"
            remaining.remove(moved)
        if action not in verified:
            if scope != goal:
                return False, "wrong_effect_goal"
            return _view(goal, facts, bound, reference, demo, remaining, moved=moved)
        result = next((row["observed"] for view, row in views if view["kind"] == "verify_effect"
                       and row["after_call"] == action and row["subgoal"] == scope
                       and (action, row["call_id"], row["frame_id"]) in passed), None)
        if result is None:
            return None, "missing_verified_effect"
        status, reason = _view(scope, result, bound, reference, demo, remaining, moved=moved)
        if status is not True:
            return status, reason
        after = action
    if kind == "verify_effect" or after != state["after_call"]:
        return None, "missing_action_link"
    if goal == "clear" and _wait_conflict(views, after, bound, reference, remaining, ready):
        return False, "table_changed_while_waiting"
    return _view(goal, facts, bound, reference, demo, remaining, ready=ready)
