"""Shared pre-lift check for 03/05 and task 03 cleanup and return checks."""
from .action_evidence import _id
from .meeting_cleanup import _PEDAL_PHASES, _check
from .v6_log import digest


_BIN = ("carton_id", "box_id", "bin_id")
_STATION = ("box_id", "bin_id", "mat_id", "zone_id")
DESK_CHECKS = ("workspace_clear", "all_other_unchanged")
_FIELDS = {
    ("drawer", "observe"): ("bowl_stable", "hands_clear"),
    ("discard", "observe"): _BIN + ("stance_stable", "pedal_reachable", "turn_clear"),
    ("discard", "verify_effect"): _BIN + ("phases", "carton_intact", "pedal_released", "stance_stable"),
    ("box", "observe"): _STATION + ("equipment_ids", "contents_visible", "mat_fits", "pedal_outside_landing"),
    ("box", "verify_effect"): ("box_id", "mat_id", "held_with_both_hands", "stable_before_release") + DESK_CHECKS,
    ("box", "return"): ("box_id", "mat_id", "zone_id", "previously_occluded_by", "equipment_reference",
                        "equipment_unchanged", "returned_and_settled", "zone_visible", "desk_clear",
                        "box_on_mat", "bowl_retained", "drawer_open") + DESK_CHECKS,
}
_OK = (True, "cleanup_confirmed")


def fields(goal, kind) -> tuple[str, ...]:
    return _FIELDS.get((goal, kind), ())


def _result(*checks):
    for status in (False, None):
        for check in checks:
            if check[0] is status:
                return check
    return _OK


def _flags(facts, *positive, negative=()):
    result = _check(facts, *positive, negative=negative)
    if not result:
        return _OK
    if result["status"] == "blocked":
        return False, result["reason"]
    return None, "missing_" + result["required"][0]


def _identity(facts, expected):
    for key, value in expected.items():
        if _id(value) and _id(facts.get(key)) and value != facts[key]:
            return False, key + "_changed"
    if any(not _id(value) or not _id(facts.get(key)) for key, value in expected.items()):
        return None, "identity_unknown"
    return _OK


def _unique(values):
    known = [item for item in values if _id(item)]
    if len(known) != len(set(known)):
        return False, "cleanup_identity_collision"
    return _OK if len(known) == len(values) else (None, "identity_unknown")


def _discard_before(facts):
    return _result(_unique([facts.get(key) for key in _BIN]),
                   _flags(facts, "carton_unique", "bin_available", "large_box_distinct",
                          "stance_stable", "pedal_reachable", "turn_clear"))


def _discard_result(source, facts):
    phases = facts.get("phases")
    order = ((None, "pedal_order_unknown") if not isinstance(phases, list)
             else _OK if phases == _PEDAL_PHASES else (False, "pedal_order_conflict"))
    return _result(_discard_before(source), _identity(facts, {key: source.get(key) for key in _BIN}),
                   order, _flags(facts, "carton_in_bin", "lid_closed", "large_box_kept", "carton_intact",
                                 "pedal_released", "stance_stable"))


def box_preconditions(facts):
    """A visible item vetoes a lift even when the remaining interior is hidden."""
    return _result(_flags(facts, "box_empty", "box_bound", "mat_free", "control_accepted"),
                   _OK if facts.get("contents_visible") is True else (None, "box_contents_occluded"))


def _before_box(discard, facts):
    equipment = facts.get("equipment_ids")
    known = isinstance(equipment, list) and bool(equipment)
    ids = [facts.get(key) for key in _STATION] + [discard.get("carton_id")]
    return _result(_identity(facts, {key: discard.get(key) for key in ("box_id", "bin_id")}),
                   _unique(ids + (equipment if known else [])),
                   _OK if known else (None, "equipment_reference_missing"),
                   box_preconditions(facts), _flags(facts, "mat_fits", "pedal_outside_landing"))


def _landed(source, facts):
    # A known problem already rules out completion. Missing desk evidence
    # must be measured after returning from the mat, not guessed here.
    if any(facts.get(key) is False for key in DESK_CHECKS):
        return False, "workspace_conflict"
    return _result(_identity(facts, {key: source.get(key) for key in ("box_id", "mat_id")}),
                   _flags(facts, "held_with_both_hands", "stable_before_release", "box_off_table",
                          "released", "withdrawn", "stable", "inside_mat", "pedal_clear"))


def _equipment(source, facts):
    ids = source.get("equipment_ids")
    unchanged = facts.get("equipment_unchanged")
    if not isinstance(unchanged, dict) or not isinstance(ids, list) or not ids or not all(map(_id, ids)):
        return None, "equipment_comparison_missing"
    if any(unchanged.get(k) is False for k in ids):
        return False, "equipment_moved"
    if set(unchanged) - set(ids):
        return False, "unexpected_equipment"
    if not all(unchanged.get(k) is True for k in ids):
        return None, "equipment_comparison_missing"
    return _OK


def _history(state):
    """Bind each preview to its input frame and its accepted, passed effect."""
    requests, observations, actions, effects = {}, {}, {}, {}
    for row in state["log"]:
        if row["event"] == "request":
            req = row["request"]
            requests[req["call_id"]] = req
            if req["kind"] == "skill_preview":
                source = observations.get(row["input_frame"])
                if (source and requests[source["call_id"]]["kind"] == "observe"
                        and source["scene_version"] == req["scene_version"]
                        and source["subgoal"] == req["subgoal_id"]
                        and source["after_call"] == req["after_call"]):
                    actions[req["call_id"]] = source
        elif row["event"] == "observation":
            req = requests.get(row["call_id"], {})
            if (req.get("subgoal_id") == row["subgoal"] and req.get("scene_version") == row["scene_version"]
                    and req.get("after_call") == row["after_call"]):
                observations[row["frame_id"]] = row
        elif row["event"] == "verification" and row["verdict"] == "passed":
            view = observations.get(row["frame_id"])
            call = row["action_id"]
            if (view and call in actions and call in state["actions_verified"]
                    and view["call_id"] == row["evidence_id"] and view["after_call"] == call
                    and requests[view["call_id"]]["kind"] == "verify_effect"
                    and view["scene_version"] == actions[call]["scene_version"] + 1
                    and view["subgoal"] == actions[call]["subgoal"]):
                effects[call] = view
    return requests, actions, effects, observations


def _returned(state, source, landing, current, facts):
    if (not current or not landing or current["subgoal"] != "box" or current["after_call"] != state["after_call"]
            or current["scene_version"] != landing["scene_version"] or current["frame_id"] == landing["frame_id"]
            or current["frame_seq"] <= landing["frame_seq"] or current["frame_seq"] != state["frame_seq"]
            or digest(current["observed"]) != digest(facts)):
        return None, "fresh_desk_observation_required"
    before = source["observed"]
    expected = {key: before.get(key) for key in ("box_id", "mat_id", "zone_id")}
    expected.update(previously_occluded_by=before.get("box_id"), equipment_reference=source["frame_id"])
    return _result(_identity(facts, expected), _equipment(before, facts),
                   _flags(facts, "returned_and_settled", "desk_clear", "box_on_mat", "bowl_retained", *DESK_CHECKS,
                          negative=("drawer_open",)),
                   _OK if facts.get("zone_visible") is True else (None, "desk_zone_occluded"))


def check(goal, kind, state, facts) -> tuple[bool | None, str]:
    """The host checks reply envelopes. Return views must already be accepted."""
    if not fields(goal, kind):
        return True, "not_applicable"
    if goal == "drawer":
        return _flags(facts, "bowl_stable", "hands_clear")
    if goal == "discard" and kind == "observe":
        return _discard_before(facts)

    requests, actions, effects, observations = _history(state)
    call = state["after_call"]
    box = actions.get(call) if goal == "box" and kind != "observe" else None
    if goal == "box" and kind != "observe" and (not box or requests[call]["skill"] != "move_box"):
        return None, "box_input_unknown"
    discard = box["after_call"] if box else call
    if discard not in actions or requests[discard]["skill"] != "discard_white_carton":
        return None, "discard_input_unknown"
    source = actions[discard]["observed"]
    if goal == "discard":
        return _discard_result(source, facts)
    if discard not in effects or "discard" not in state["done"]:
        return None, "discard_not_verified"
    prior = _discard_result(source, effects[discard]["observed"])
    if kind == "observe":
        return _result(prior, _before_box(source, facts))
    prior = _result(prior, _before_box(source, box["observed"]))
    if kind == "verify_effect":
        return _result(prior, _landed(box["observed"], facts))
    current = observations.get(state["frame_id"])
    if not current or requests[current["call_id"]]["kind"] != "observe" or call not in effects:
        return None, "fresh_desk_observation_required"
    landing = effects[call]
    return _result(prior, _landed(box["observed"], landing["observed"]),
                   _returned(state, box, landing, current, facts))
