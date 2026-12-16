"""Resume the offline V6 task 01 pause caused by a missing water region."""

from .v6_log import MISSING_WATER_REGION, _matches, _require, _water_pause, digest, review_snapshot


_WATER_OBSERVATION = ["seated", "waters", "center_clear", "aisle_clear", "faces_screen",
                      "last_blocks_water", "free_chair", "water_available", "water_region",
                      "water_space_free"]


def _region(value):
    return type(value) is str and bool(value) and value == value.strip()


def clarify(run, region, *, task_id, after_call, frame_id):
    """Bind a position to the original pause and require a fresh host observation."""
    state = run.state
    _require(_region(region), "missing water region identifier")
    _require(_region(task_id) and _region(frame_id) and (after_call is None or _region(after_call))
             and _matches(state, task_id=task_id, after_call=after_call, frame_id=frame_id,
                          active="seats", done=[], pending=None, effect=None)
             and "water_clarification" not in state, "clarification scope mismatch")
    _require(_matches(state.get("terminal"), task_id=task_id, kind="paused", completed=[],
                      reason=MISSING_WATER_REGION, execution_authorized=False),
             "task did not pause for a missing water region")

    evidence = review_snapshot("01", run.plan, run.snapshot(), run_id="water-clarification")
    _require(_matches(run.plan["contract"], people=3), "expected the three-seat task")
    calls = evidence["calls"]
    chairs = [call for call, info in calls.items() if info.get("skill") == "place_seat"]
    effects = {check["call_id"] for check in evidence["checks"]
               if check["code"] == "seat_effect" and check["status"] == "supported"}
    _require(state["scene_version"] == len(chairs) and state["actions_verified"] == chairs
             and (chairs[-1] if chairs else None) == after_call
             and not any(info.get("skill") == "place_water" for info in calls.values())
             and all(any(calls[view]["after_call"] == chair for view in effects) for chair in chairs)
             and not any(check["status"] == "conflict" for check in evidence["checks"]),
             "verified seating progress is incomplete or contradicted")

    paused_frame = state["log"][-2]
    facts = state.get("observations")
    _require(_matches(paused_frame, event="observation", frame_id=frame_id, after_call=after_call,
                      scene_version=len(chairs), subgoal="seats")
             and digest(paused_frame["observed"]) == digest(facts), "pause observation mismatch")
    old_view = calls[paused_frame["call_id"]]
    _require(_matches(old_view, kind="observe", fields=_WATER_OBSERVATION)
             and _water_pause(facts, len(chairs)),
             "pause lacks the original count, seating or route evidence")
    gap = digest(["seats", state["scene_version"], "observe", _WATER_OBSERVATION])
    max_calls = state.get("max_calls")
    _require(type(max_calls) is int and state["call_seq"] < max_calls <= 200
             and state["gaps"].get(gap, 0) < 1 + state["retries"], "observation budget exhausted")

    binding = dict(region=region, after_call=after_call, frame_id=frame_id)
    run.event("water_clarified", **binding)
    state.update(water_clarification=binding, terminal=None, observations={}, frame_id=None)


def continuation_error(state) -> str | None:
    """Guard each accepted current view of a clarified task before calling TaskRun.next()."""
    if ("water_clarification" not in state or state["terminal"] is not None
            or state["pending"] is not None or state["effect"] is not None or state["frame_id"] is None):
        return None
    rows, current = state["log"], state["log"][-1]
    if current["event"] == "verification" and state["observations"] == {}:
        return None  # The verified effect is logged, but TaskRun still needs an ordinary view.

    binding = state["water_clarification"]
    anchors = [i for i, row in enumerate(rows) if row["event"] == "water_clarified"]
    if not isinstance(binding, dict) or len(anchors) != 1 or not 2 <= anchors[0] < len(rows) - 1:
        return "water_progress_mismatch"
    index = anchors[0]
    submitted, original = rows[index], rows[index - 2]
    if (set(binding) != {"region", "after_call", "frame_id"} or not _matches(submitted, **binding)
            or not _region(binding["region"])
            or not _matches(original, event="observation", frame_id=binding["frame_id"],
                            after_call=binding["after_call"], scene_version=submitted["scene_version"])):
        return "water_progress_mismatch"

    facts = state["observations"]
    try:
        same_facts = digest(current.get("observed")) == digest(facts)
    except (TypeError, ValueError):
        return "water_invalid_observation"
    requests = {row["request"]["call_id"]: row["request"] for row in rows[index + 1:]
                if row["event"] == "request"}
    if (not _matches(current, event="observation", frame_id=state["frame_id"], session=state["session"],
                     frame_seq=state["frame_seq"], scene_version=state["scene_version"],
                     after_call=state["after_call"])
            or not _matches(requests.get(current.get("call_id")), kind="observe", task_id=state["task_id"],
                            fields=_WATER_OBSERVATION, scene_version=state["scene_version"],
                            after_call=state["after_call"], subgoal_id=current["subgoal"])
            or current["frame_seq"] <= original["frame_seq"] or state["seen"][-1:] != [current["frame_id"]]
            or state["seen"].count(current["frame_id"]) != 1 or current["frame_id"] == original["frame_id"]
            or not same_facts):
        return "water_stale_observation"

    # An already occupied seat has no action ID. Replay only verified changes
    # after the pause, including a deferred last chair once all water is placed.
    count = original["observed"]["waters"]
    seated = original["observed"]["seated"]
    after = binding["after_call"]
    views = {row["call_id"]: row for row in rows[index + 1:] if row["event"] == "observation"}
    verifications = {row["action_id"]: row for row in rows[index + 1:] if row["event"] == "verification"}
    placed = [req for req in requests.values() if req["kind"] == "skill_preview"]
    for req in placed:
        verdict = verifications.get(req["call_id"], {})
        view = views.get(verdict.get("evidence_id"), {})
        if (not _matches(req, after_call=after) or verdict.get("verdict") != "passed"
                or not _matches(view, after_call=req["call_id"], frame_id=verdict.get("frame_id"))
                or not _matches(view.get("observed"), aisle_clear=True, center_clear=True)):
            return "water_progress_mismatch"
        if count < 3:
            if (not _matches(req, skill="place_water", parameters={"region": binding["region"]})
                    or not _matches(view["observed"], waters=count + 1, water_placed_region=binding["region"],
                                    water_stable=True)):
                return "water_progress_mismatch"
            count += 1
        elif (seated == 2 and _matches(req, skill="place_seat")
              and _matches(view["observed"], seated=3, seat_stable=True, faces_screen=True)):
            seated += 1
        else:
            return "water_progress_mismatch"
        after = req["call_id"]
    chairs = [row["action_id"] for row in rows[:index]
              if _matches(row, event="verification", subgoal="seats", verdict="passed")]
    if (len(chairs) != original["scene_version"] or not _water_pause(original["observed"], len(chairs))
            or state["scene_version"] != original["scene_version"] + len(placed)
            or state["actions_verified"] != chairs + [req["call_id"] for req in placed]
            or not _matches(state, after_call=after)):
        return "water_progress_mismatch"
    if not _matches(facts, seated=seated, faces_screen=True):
        return "water_seats_changed"
    if (not _matches(facts, aisle_clear=True, center_clear=True)
            or type(facts.get("last_blocks_water")) is not bool
            or (count < 3 and facts["last_blocks_water"] != (seated == 2))):
        return "water_path_conflict"
    if not _matches(facts, water_region=binding["region"]):
        return "water_region_mismatch"
    if not _matches(facts, waters=count):
        return "water_count_conflict"
    if (type(facts.get("free_chair")) is not bool or type(facts.get("water_available")) is not bool
            or (count < 3 and not _matches(facts, water_space_free=True, water_available=True))):
        return "water_prerequisites_missing"
    return None
