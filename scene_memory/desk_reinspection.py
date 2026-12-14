"""Offline task 05. Reduce one synthetic checkpoint and its ordered desk views.

An observation request describes missing evidence. A candidate is an object
identity only. Neither means the host has permission to run a skill.
"""
import json

from .box_outcome import BOX_CHECKS


_PRECEDING_MOVES = (
    ("碗", "置物架第二层", ("on_second_shelf", "stable", "hands_withdrawn")),
    ("空箱", "地垫", BOX_CHECKS),
)


class _Pause(Exception):
    """Stop at the first unsupported link in the evidence chain."""


def _require(condition, reason):
    if not condition:
        raise _Pause(reason)


def _named(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _positive(row, fields):
    return isinstance(row, dict) and all(row.get(field) is True for field in fields)


def _roles(state):
    bindings = state.get("bindings")
    _require(isinstance(bindings, dict), "missing_bindings")
    roles = {}
    for label in ("碗", "置物架第二层", "空箱", "地垫", "棕色桌", "棕色桌中央", "蓝杯", "白杯"):
        ids = [key for key, value in bindings.items() if value == label]
        _require(len(ids) == 1 and _named(ids[0]), "ambiguous_bindings")
        roles[label] = ids[0]
    return roles


def _check_progress(state, roles, result):
    """Retain only the verified prefix. Never use a station after a bad handoff."""
    progress = state.get("progress")
    _require(isinstance(progress, list), "invalid_progress")
    calls, refs = set(), set()
    done = result["verified_subgoal_ids"]
    last_seq = 0
    for i, reason in enumerate(("check_bowl_call", "check_box_call", "check_handoff", "check_station")):
        _require(i < len(progress) and isinstance(progress[i], dict), reason)
        row = progress[i]
        seq, ref = row.get("seq"), row.get("evidence_ref")
        goal, call = row.get("subgoal_id"), row.get("call_id")
        _require(type(seq) is int and seq > last_seq and _named(ref) and ref not in refs, reason)
        _require(all(row.get(k, state.get(k)) == state.get(k)
                     for k in ("task_id", "session_id", "scene_version", "source")), reason)
        _require(_named(goal) and row.get("synthetic", True) is True
                 and row.get("real_dispatch_authorized", False) is False, reason)
        if i >= 2 and "status" in row:
            _require(row["status"] == "verified_done", reason)
        last_seq = seq
        refs.add(ref)
        if i == 2:
            _require(goal == done[1] and row.get("related_call_id") == progress[1]["call_id"]
                     and _positive(row, ("stopped", "control_released", "receiver_accepted")), reason)
            continue
        _require(_named(call) and call not in calls and goal not in done, reason)
        calls.add(call)
        if i == 3:
            _require(row.get("station") == roles["棕色桌"] and _positive(row, ("settled", "control_ready")), reason)
            continue
        item, dest, checks = _PRECEDING_MOVES[i]
        _require(row.get("item") == roles[item] and row.get("destination") == roles[dest]
                 and row.get("status") == "verified_done" and _positive(row.get("checks"), checks), reason)
        done.append(goal)
        if i == 1:
            # Moving the occluder revokes BOTH occupancy and prior clearance.
            # Never seed the new verdict from facts.clear_for_placement or reason.
            result["invalidated_by"] = call
    _require(len(progress) == 4, "unexpected_progress")
    return calls, refs


def _desk_scope(state, roles, result):
    station = state["progress"][3]
    pending, facts = state.get("pending"), state.get("facts")
    _require(isinstance(pending, dict) and pending.get("subgoal_id") == station["subgoal_id"]
             and pending.get("item") == roles["蓝杯"] and pending.get("destination") == roles["棕色桌中央"]
             and pending.get("status") == "pending", "invalid_pending_goal")
    _require(state.get("protected_object_ids") == [roles["白杯"]], "invalid_protection")
    _require(isinstance(facts, dict) and facts.get("zone_id") == roles["棕色桌中央"]
             and facts.get("previously_occluded_by") == roles["空箱"]
             and _named(facts.get("white_cup_reference")), "invalid_desk_reference")
    scope = dict(task_id=state["task_id"], scene_version=state["scene_version"], source=state["source"],
                 subgoal_id=station["subgoal_id"], related_call_id=result["invalidated_by"],
                 after_station_call_id=station["call_id"], desk_id=roles["棕色桌"], zone_id=roles["棕色桌中央"])
    if "session_id" in state:
        _require(_named(state["session_id"]), "invalid_session")
        scope["session_id"] = state["session_id"]
    return scope


def _view(row, roles, reference):
    """Classify a fresh view independently of any supplied reason or plan."""
    if row.get("cable_in_zone") is True:
        return "blocked", "cable_in_zone"
    if row.get("full_zone_visible") is True and row.get("clear_for_placement") is False:
        return "blocked", "zone_unavailable"
    # A visible, displaced white cup still matters with the centre occluded.
    cups = row.get("cups")
    if not isinstance(cups, list) or len(cups) != 2 or not all(isinstance(c, dict) for c in cups):
        return "needs_observation", "ambiguous_cups"
    for color, key in (("white", "白杯"), ("blue", "蓝杯")):
        cup = next((c for c in cups if c.get("id") == roles[key]), None)
        if not cup or cup.get("confirmed") is not True or cup.get("color") != color:
            return "needs_observation", "unverified_cup_identity"
        if not _named(cup.get("position")):
            return "needs_observation", "unverified_cup_position"
        if cup["position"] != "right":
            return "blocked", "cup_position_conflict"
        if color == "white" and cup.get("unchanged_from") != reference:
            return "needs_observation", "unverified_white_cup"
    if row.get("full_zone_visible") is not True:
        return "needs_observation", "partial_occlusion"
    if row.get("cable_in_zone") is not False or row.get("clear_for_placement") is not True:
        return "needs_observation", "unverified_clearance"
    return "candidate", "visible_clear"


def _review(state, observations, result):
    _require(isinstance(state, dict) and state.get("synthetic") is True
             and state.get("source") == "synthetic_fixture" and state.get("real_dispatch_authorized") is False
             and _named(state.get("task_id")) and _named(state.get("scene_version")), "invalid_checkpoint")
    roles = _roles(state)
    calls, refs = _check_progress(state, roles, result)
    scope = _desk_scope(state, roles, result)
    result.update(protected_object_ids=[roles["白杯"]], desk_id=scope["desk_id"], zone_id=scope["zone_id"])
    budget = state.get("remaining_observations")
    _require(type(budget) is int and budget >= 0, "invalid_budget")
    result["remaining_observations"] = budget
    _require(isinstance(observations, list), "invalid_observations")
    after_seq = state["progress"][3]["seq"]
    reference = state["facts"]["white_cup_reference"]
    refs.add(reference)
    if _named(state["facts"].get("frame_ref")):
        refs.add(state["facts"]["frame_ref"])
    seen = {}
    status, reason = "needs_observation", "no_post_move_view"
    for row in observations:
        _require(isinstance(row, dict) and all(row.get(k) == value for k, value in scope.items())
                 and row.get("session_id") == state.get("session_id")
                 and row.get("real_dispatch_authorized", False) is False and row.get("synthetic", True) is True,
                 "foreign_observation")
        call, seq, frame = row.get("call_id"), row.get("seq"), row.get("frame_ref")
        _require(_named(call) and call not in calls, "invalid_observation_call")
        # JSON comparison distinguishes True from 1 in conflicting retransmissions.
        try:
            payload = json.dumps(row, sort_keys=True, allow_nan=False)
        except (ValueError, TypeError):
            raise _Pause("invalid_observation") from None
        if call in seen:
            _require(payload == seen[call], "conflicting_observation_call")
            continue
        _require(type(seq) is int and seq > after_seq, "out_of_order_observation")
        _require(result["remaining_observations"] > 0, "observation_budget_exhausted")
        result["remaining_observations"] -= 1
        after_seq = seq
        seen[call] = payload
        fresh = (_named(frame) and frame not in refs and row.get("fresh_after_settle") is True
                 and row.get("stale", False) is False)
        if _named(frame):
            refs.add(frame)
        if fresh:
            result["observation_evidence"].append(dict(seq=seq, call_id=call, frame_ref=frame))
        # No obstacle removal or cup correction occurs in this observation-only log.
        if status != "blocked":
            status, reason = (_view(row, roles, reference) if fresh
                              else ("needs_observation", "missing_or_stale_frame"))

    if status == "needs_observation":
        _require(result["remaining_observations"] > 0, "observation_budget_exhausted")
        result["observation_request"] = dict(
            **scope, after_seq=after_seq, allows_motion=False, target_id=roles["蓝杯"],
            protected_object_ids=[roles["白杯"]], white_cup_reference=reference,
            required=["frame_ref", "fresh_after_settle", "full_zone_visible", "cable_in_zone",
                      "clear_for_placement", "cups"],
        )
    elif status == "candidate":
        result.update(candidate_id=roles["蓝杯"], clear_for_placement=True)
    elif reason in ("cable_in_zone", "zone_unavailable"):
        result["clear_for_placement"] = False
    result.update(status=status, reason=reason)


def review_desk(checkpoint: dict, observations: list[dict]) -> dict:
    """Recompute from the original checkpoint and one ordered observation history.

    The budget is per distinct observation call. Identical retries are idempotent.
    Restart from the checkpoint for alternative worlds sharing the same call ID.
    """
    result = dict(status="paused", reason=None, real_dispatch_authorized=False,
                  observation_request=None, candidate_id=None, clear_for_placement=None,
                  protected_object_ids=[], desk_id=None, zone_id=None, observation_evidence=[],
                  invalidated_by=None, verified_subgoal_ids=[], remaining_observations=0)
    try:
        _review(checkpoint, observations, result)
    except _Pause as exc:
        result["reason"] = str(exc)
    return result
