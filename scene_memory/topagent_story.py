"""Join independent 619 reviews to one native session, then apply the story rules.

A review accompanies exactly one original observation; these functions do not
record a second plan or accept completed steps from a camera or a model.
"""
from copy import deepcopy

from .action_evidence import EvidenceError, _id, require_evidence as _require, review_fault
from .desk_placement import _vector
from .station_frame import exposure_bounds, same_camera_service
from .topagent_cycle import cycle_advice, handoff_problem, observation_cutoff, original_receipt, stopped
from .topagent_effect import _coral, _external
from .topagent_protection import validate_story_protection
from .v6_log import _matches, digest
from .v6_navigation import _STATION, _check_station_bounds, _navigation as check_station


_FRAME = ("run_id", "task_id", "observation_call_id", "after_call_id", "image_sha256",
          "evidence_ref", "map_version", "clock_id", "exposure_ns", "scene_version")
_DECISIONS = {"review_action", "observe", "wait", "clarify", "pause", "report", "complete"}


class _NavigationIssue(ValueError):
    """Keep the original failed handoff visible even if no valid new view exists."""

    def __init__(self, reason, report):
        super().__init__(reason)
        keys = ("request_id", "transport_request_id", "controller_session", "controller_run", "transport_status",
                "action_arrived", "motion_state", "motion_ref", "transform_version", "internal_error_m",
                "settled_estimate_in_tolerance", "physical_stop_confirmed", "control_handoff_confirmed",
                "transport_reason", "blocked_at", "arrival_verified", "stop_verified",
                "control_returned", "fresh_frame", "nav_evidence_ref")
        self.details = {k: report[k] for k in keys if k in report}


def _rules(number):
    # Load only the requested story; the minimal observe-only bridge needs no
    # host or robot dependencies at import time.
    if number == "01":
        from .topagent_guest_story import review_guest
        return review_guest
    if number == "02":
        from .topagent_table_story import review_table
        return review_table
    if number == "03":
        from .topagent_cleanup_story import review_cleanup
        return review_cleanup
    if number == "04":
        from .topagent_borrow_story import review_borrow
        return review_borrow
    if number == "05":
        from .topagent_desk_story import review_desk
        return review_desk
    raise EvidenceError("unknown_story")


def _navigation(review, prev, data, stations):
    nav = review.get("navigation")
    station = review["station_id"]
    if nav is None and (not prev or prev["station_id"] == station):
        return None
    _require(_external(nav) and _matches(nav, run_id=data["run_id"], task_id=data["task_id"],
                                         station_id=station, map_version=data["map_version"],
                                         clock_id=data["clock_id"])
             and all(_id(nav.get(k)) for k in ("navigation_call_id", "arrival_ref", "stop_ref"))
             and nav["arrival_ref"] != nav["stop_ref"]
             and (not prev or nav.get("from_station") == prev["station_id"]),
             "station_arrival_and_stop_required")
    lower = exposure_bounds(prev["data"])[1] if prev else -1
    _require(type(nav.get("arrived_ns")) is int and type(nav.get("standstill_ns")) is int
             and lower < nav["arrived_ns"] <= nav["standstill_ns"] < exposure_bounds(data)[0],
             "station_arrival_stop_exposure_order")
    profile = (stations or {}).get(station)
    _require(profile is not None, "registered_station_required")
    check_station(profile)
    errors = nav.get("alignment_error_m_rad")
    _require(_matches(nav, measured=True, **{k: profile[k] for k in _STATION})
             and _vector(errors, 2) and min(errors) >= 0, "measured_station_and_frame_required")
    try:
        _check_station_bounds(profile, nav.get("final_pose"), errors, "measured arrival")
    except ValueError as exc:
        raise EvidenceError(str(exc)) from exc
    scope = {key: nav[key] for key in ("run_id", "task_id", "navigation_call_id", "clock_id")}
    _require(stopped(nav.get("stop_events"), scope, nav["arrived_ns"], nav["standstill_ns"],
                     {nav["arrival_ref"]}), "navigation_stop_move_and_balance_stand_required")
    return deepcopy(nav)


def _reviewed_world(session, obs, review, previous, stations):
    data = obs["data"]
    _require(_coral(data) and _id(data.get("map_version")) and _id(data.get("clock_id"))
             and type(data.get("exposure_ns")) is int and data["exposure_ns"] >= 0
             and _matches(data, run_id=session.run_id, task_id=session.task_id, synthetic=False,
                          observation_call_id=obs["after_call"], after_call_id=obs["target_call_id"],
                          timestamp_source="exposure", scene_version=obs["scene_version"]),
             "current_coral_world_with_exposure_required")
    observed = session.state["calls"][obs["after_call"]]
    _require(_matches(observed, status="ok", role="observe", target_call_id=obs["target_call_id"])
             and observed["settled_seq"] < obs["seq"], "unlinked_native_observation")
    earliest = exposure_bounds(data)[0]
    if previous:
        old = previous["data"]
        _require(same_camera_service(old, data)
                 and _matches(data, **{k: old[k] for k in ("map_version", "clock_id", "camera_session", "source_id")})
                 and earliest > exposure_bounds(old)[1]
                 and all(data[k] > old[k] for k in ("device_timestamp_ms", "frame_id", "scene_version"))
                 and obs["seq"] > previous["seq"], "replayed_or_changed_observation_source")
    _require(_external(review) and review.get("source_kind") in ("visual_review", "rgbd", "sensor_review")
             and _matches(review, observation_id=obs["observation_id"], independent_of_executor=True,
                          **{k: data[k] for k in _FRAME})
             and all(_id(review.get(k)) for k in ("stage", "review_ref", "station_id"))
             and _external(review.get("facts"))
             and data.get("robot_station", review["station_id"]) == review["station_id"],
             "independent_same_frame_review_required")
    capture = review.get("navigation_capture")
    checked = None
    change = previous and previous["station_id"] != review["station_id"]
    if session.state.get("story_context") and (capture is not None or review.get("navigation") or change):
        from .posnav_review import review_posnav

        # A failed request can leave the robot at the old station. Do not lose
        # that request just because the station label did not change.
        if not isinstance(capture, dict):
            nav = review.get("navigation") or {}
            raise _NavigationIssue("original_navigation_capture_required",
                                   dict(blocked_at="request", request_id=nav.get("navigation_call_id")))
        checked = review_posnav(capture, handoff=review.get("navigation"), stations=stations,
                                inventory=data, require_controller=True)
        if checked.get("status") != "confirmed":
            raise _NavigationIssue(checked.get("reason") or "navigation_receipt_and_handoff_required", checked)
    try:
        navigation = _navigation(review, previous, data, stations)
    except ValueError as exc:
        if checked:
            raise _NavigationIssue(str(exc), dict(checked, blocked_at="story_station")) from exc
        raise
    arrival = previous.get("arrival") if previous else None
    arrival_seq = previous.get("arrival_seq") if previous else None
    if previous and previous["data"].get("pose_id") != data.get("pose_id"):
        # A later return to the same pose ID cannot revalidate the old handoff.
        arrival, arrival_seq = None, obs["seq"]
    if checked:
        arrival, arrival_seq = checked, obs["seq"]
    return dict(observation_id=obs["observation_id"], seq=obs["seq"], stage=review["stage"],
                data=deepcopy(data), facts=deepcopy(review["facts"]), action=None,
                arrival=arrival, arrival_seq=arrival_seq, operation_envelope=review.get("operation_envelope"),
                source_kind=review["source_kind"], review_ref=review["review_ref"],
                station_id=review["station_id"], navigation=navigation)


def _action(session, obs, before, receipt_for, checked):
    call_id = obs["target_call_id"]
    action = session.state["calls"][call_id]
    _require(_id(action.get("approved_by")) and before and before["seq"] < action["seq"]
             and action["seq"] < action["settled_seq"] < obs["seq"]
             and before["data"]["scene_version"] == action["scene_version"]
             and _matches(action.get("return_fields"), control_returned=True), "unlinked_action_input")
    original = original_receipt(session, action, receipt_for)
    data = obs["data"]
    before_ns = exposure_bounds(before["data"])[1]
    problem = handoff_problem(original, before_ns=before_ns, clock_id=data["clock_id"],
                              exposure_ns=exposure_bounds(data)[0])
    if problem:
        raise EvidenceError(problem)
    control = original["result"]["data"]
    _require(before_ns < control["operation_start_ns"]
             and _matches(control, **action["return_fields"]), "action_before_its_observation")
    verified = call_id in session.state["verified_actions"]
    verdict = next((event for event in reversed(session.audit)
                    if event["event"] == "verification" and event["target"] == call_id), {})
    if verified:
        _require(verdict.get("verdict") == "success" and obs["observation_id"] in verdict["evidence"],
                 "verified_step_has_different_evidence")
    reason = verdict.get("reason")
    # A trusted P0 verifier may just have returned in this very verify_effect
    # invocation. The host alone will *commit* it after the chain check.
    if (checked and checked["call_id"] == call_id and checked["observation_id"] == obs["observation_id"]):
        verified, reason = True, checked["reason"]
    skill, args = action["skill"], deepcopy(action["args"])
    if skill == "dexhand_grasp":
        from .topagent_native_slot import _slot_proposal
        used = next((e.get("proposal") for e in reversed(session.audit)
                     if _matches(e, event="skill_io", stage="review_used", skill=skill,
                                 call_id=call_id, action_step=action["step_id"])), None)
        _require(_slot_proposal(used, args, run_id=session.run_id, task_id=session.task_id,
                               step_id=action["step_id"], scene_version=action["scene_version"],
                               observation_id=before["observation_id"]), "matching_slot_review_required")
        skill, args = "move_slot", dict(cup_id=args["object_id"], src=used["src"], dst=used["dst"])
    return dict(call_id=call_id, skill=skill, step_id=action["step_id"], native_skill=action["skill"],
                args=args, verified=verified, reason=reason, control=deepcopy(control),
                preaction_observation_id=before["observation_id"])


def _refresh_matches(previous, row, *, number=None):
    """Corroborate the same task facts without counting preflight as another story step."""
    if (previous is None or row["navigation"] or row["stage"] != previous["stage"]
            or row["station_id"] != previous["station_id"]):
        return False
    # Pixel boxes and camera references naturally change between exposures.
    # Preserve object IDs, instance evidence, occupancy, relations and measured geometry.
    frame_keys = {"bbox_xyxy", "review_ref", "image_sha256", "frame_id", "observation_call_id",
                  "scene_version", "device_timestamp_ms", "after_call_id", "evidence_ref"}

    def objects(frame):
        return {oid: {k: v for k, v in item.items() if k not in frame_keys}
                for oid, item in frame["data"]["objects"].items()}

    if digest(objects(previous)) != digest(objects(row)):
        return False
    for key in ("held", "robot_station", "pose_id"):
        if digest(previous["data"].get(key)) != digest(row["data"].get(key)):
            return False

    def normalized(frame):
        facts = deepcopy(frame["facts"])
        if number == "02" and "slot_axis_m" in facts and _id(facts.get("measurement_ref")):
            # A fresh measurement may have a new source ID. Its signed values,
            # coordinate frame, axis and every slot still have to agree.
            facts["measurement_ref"] = "current_slot_measurement"
        for history in (facts.get("desk", {}).get("white_history"), facts.get("protection_history")):
            if history is None:
                continue
            span = history.get("interval_ns") if isinstance(history, dict) else None
            earliest, latest = exposure_bounds(frame["data"])
            if (not isinstance(span, list) or len(span) != 2 or any(type(t) is not int for t in span)
                    or not 0 <= span[0] <= earliest <= latest <= span[1]):
                return None
            # Only the moving endpoint is relative to this exposure. The
            # protected interval's starting point and the underlying facts
            # still have to match across both frames.
            span[1] = "current_exposure"

        def ref(value):
            if isinstance(value, dict):
                return {key: ref(item) for key, item in value.items()}
            if isinstance(value, list):
                return [ref(item) for item in value]
            return {"self_observation": True} if value == frame["observation_id"] else value

        return digest(ref(facts))

    original = normalized(previous)
    return original is not None and original == normalized(row)


def _linked_rows(session, review_for, receipt_for, checked, stations, number):
    history = [o for o in session.state["observations"] if o["subject"] == "world"]
    _require(history and history[-1]["scene_version"] == session.state["scene_version"],
             "current_observation_required")
    latest = {o["target_call_id"]: o["observation_id"] for o in history if o["target_call_id"]}
    pinned = {}
    for event in session.audit:
        if event["event"] == "skill_io" and event.get("stage") == "story_review_used":
            pinned.update(event["sources"])
    rows, sources = [], {}
    seen_frames, seen_refs, nav_ids, controller_runs = set(), set(), set(), set()
    requests, phase_sources = set(), set()
    prior, refreshes = None, {}
    used = {c["preflight"]["observation_id"] for c in session.state["calls"].values()
            if c.get("preflight") and c.get("role") == "action" and c.get("attempted")}
    for obs in history:
        oid = obs["observation_id"]
        target = obs["target_call_id"]
        preaction = session.state["calls"][obs["after_call"]].get("host") == "preaction"
        if preaction and oid not in pinned and oid not in used and obs is not history[-1] and not target:
            continue  # a later view supersedes an unused, blocked preflight
        if target and latest[target] != oid:
            continue   # one current postcondition per action, never count a retry twice
        review = review_for(deepcopy(obs))
        row = _reviewed_world(session, obs, review, prior, stations)
        _require(row["data"]["image_sha256"] not in seen_frames and row["review_ref"] not in seen_refs
                 and oid not in sources, "reused_frame_or_review")
        seen_frames.add(row["data"]["image_sha256"])
        seen_refs.add(row["review_ref"])
        if row["navigation"]:
            nav_id = row["navigation"]["navigation_call_id"]
            _require(nav_id not in nav_ids and nav_id not in session.state["calls"], "reused_navigation_record")
            nav_ids.add(nav_id)
            if row["arrival"]:
                identity = (row["arrival"]["controller_session"], row["arrival"]["controller_run"])
                if identity in controller_runs:
                    raise _NavigationIssue("reused_controller_run", dict(row["arrival"], blocked_at="controller"))
                controller_runs.add(identity)
                arrival = row["arrival"]
                if "transport_request_id" in arrival:
                    request = arrival["transport_request_id"]
                    phases = {arrival["nav_evidence_ref"], arrival["motion_ref"]}
                    if request in requests or phases & phase_sources:
                        raise _NavigationIssue("reused_navigation_phase", dict(arrival, blocked_at="transport"))
                    requests.add(request)
                    phase_sources.update(phases)
        if target:
            row["action"] = _action(session, obs, prior, receipt_for, checked)
            if row["action"]["skill"] == "move_slot" and row["action"]["verified"]:
                from .topagent_table_story import slot_bindings

                verify_id = (checked["verify_id"] if checked and checked["call_id"] == target else
                             next(e["call_id"] for e in reversed(session.audit)
                                  if e["event"] == "verification" and e["target"] == target))
                slots = next((e["slots"] for e in reversed(session.audit)
                              if e["event"] == "skill_io" and e.get("stage") == "confirmed_slots"
                              and e["call_id"] == verify_id), None)
                _require(slot_bindings(slots) == slot_bindings(row["facts"]["slots"]),
                         "step_and_table_inventory_disagree")
        sources[oid] = digest(dict(review=review, control=row["action"]["control"] if target else None))
        _require(pinned.get(oid, sources[oid]) == sources[oid], "accepted_review_changed")
        if preaction:
            _require(not target and _refresh_matches(prior, row, number=number),
                     "preaction_scene_changed")
            refreshes[oid] = rows[-1]["observation_id"]
        else:
            rows.append(row)
        prior = row
    _require(set(pinned).issubset(sources), "missing_accepted_observation")
    return rows, sources, prior, refreshes


def _issuer_answer(session, clarification):
    """Only consume an issuer reply after the matching native clarification, in this task."""
    if not clarification:
        return True
    link = clarification.get("clarification_id")
    if not _id(link) or not _matches(clarification, run_id=session.run_id, task_id=session.task_id):
        return False
    pending = question_text = None
    for event in reversed(session.audit):
        if event["event"] == "user_reply" and event.get("clarification_id") == link:
            if (event.get("source") != "issuer" or event.get("answer") != clarification.get("region_id")
                    or pending is not None):
                return False
            pending = "reply"
        elif event["event"] == "clarification_requested" and event.get("clarification_id") == link:
            if pending != "reply" or event.get("source") != "model" or event.get("tool") != "clarification":
                return False
            question_text = event.get("question")
            pending = "question"
        elif event["event"] == "skill_io" and event.get("stage") == "story_recommendation" and pending:
            asked = event.get("question")
            return (pending == "question" and event.get("decision") == "clarify"
                    and _id(question_text) and question_text == event.get("question_text")
                    and bool(asked) and _matches(clarification, **asked))
    return False


def _evaluate(session, number, *, review_for, receipt_for, invalidated_seq=None, options=None,
              checked=None, stations=None, verifying=False, prepare_action=None):
    state = session.state
    verified = list(state["verified_actions"])
    base = dict(story=number, run_id=session.run_id, task_id=session.task_id,
                verified_calls=verified, execution_authorized=False, sent=False)

    def stop(reason, decision="observe", **extra):
        return dict(base, confirmed=verified.copy(), decision=decision, reason=reason, **extra)

    pending = state["pending"]
    if pending:
        unknown = pending["kind"] in ("unknown_outcome", "external")
        return stop("query_original_call" if unknown else "host_pending", "wait",
                    pending=deepcopy(pending), resend=False)
    failed = next((s for s in state["steps"] or () if s["role"] == "action"
                   and s["state"] in ("failed", "denied")), None)
    if failed:
        why = next((e["reason"] for e in reversed(session.audit) if e["event"] == "verification"
                    and e["target"] == failed["call_id"]), None)
        return stop(why or "action_unresolved", "report", call_id=failed["call_id"])
    try:
        rule = _rules(number)
        if state.get("story_context"):
            from .topagent_integration import goal_configuration
            if goal_configuration(options) != state["story_context"]["goal"]:
                return stop("changed_task_configuration", "pause")
        _require(not options or number == "01", "options_only_for_guest_setup")
        if options and not _issuer_answer(session, options.get("clarification")):
            return stop("linked_issuer_clarification_required", "clarify")
        invalidated_seq = observation_cutoff(session, invalidated_seq)
        if not verifying:
            # Never let a generic end photo hide a partial DexHand result or
            # substitute for shelf timing while the host still awaits its verdict.
            active = next((s for s in state["steps"] or () if s["skill"] in ("shelve_bowl", "move_slot", "dexhand_grasp")
                           and s["state"] in ("executed", "uncertain", "unknown")), None)
            if active:
                step = cycle_advice(session, active["id"], invalidated_seq=invalidated_seq, receipt_for=receipt_for)
                kind = step["decision"]
                decision = {"report_partial": "report", "change_view_or_pause": "pause",
                            "check_control_records": "wait", "query_original_call": "wait",
                            "verify_effect": "wait"}.get(kind, "observe")
                return stop(step.get("missing") or step.get("reason") or kind, decision,
                            step=step, call_id=step["call_id"], resend=False)
        rows, sources, latest, refreshes = _linked_rows(session, review_for, receipt_for, checked, stations, number)
        if latest["seq"] <= (invalidated_seq or 0):
            return stop("observe_after_change")
        actions = [r["action"]["call_id"] for r in rows if r["action"]]
        expected = [c["call_id"] for c in state["calls"].values()
                    if c["role"] == "action" and c["status"] == "ok"]
        if actions != expected or actions[:len(verified)] != verified:
            return stop("fresh_post_action_observation_required")
        result = rule(rows, **(options or {}))
        confirmed = result["confirmed"]
        _require(result.get("decision") in _DECISIONS and isinstance(confirmed, list)
                 and actions[:len(confirmed)] == confirmed, "unlinked_story_progress")
        if confirmed[:len(verified)] != verified:
            return stop(result.get("reason", "earlier_evidence_inconsistent"), "pause")
        assisted = (result.get("drawer_origin") == "human" or result.get("assisted_return") is True
                    or any(r["source_kind"] == "visual_review" or r["data"].get("relation_source") == "visual_review"
                           or (r["action"] or {}).get("skill") == "shelve_bowl" for r in rows))
        result = dict(result, **base, sources=sources, observation_id=latest["observation_id"],
                      scene_version=latest["data"]["scene_version"],
                      assisted=assisted)
        if number == "02" and result.get("next_skill") == "move_slot":
            result["measurement_ref"] = latest["facts"]["measurement_ref"]
        links = result.get("protection", {}).get("observations", {})
        for fresh, prior in refreshes.items():
            if prior in links:
                links[fresh] = links[prior]
        if verifying or result["decision"] == "complete" or (state.get("goals") and result["decision"] == "review_action"):
            problem = validate_story_protection(result, state)
            if problem:
                return stop(problem, "pause")
        if not verifying and actions != verified:
            result["confirmed"] = verified.copy()
            if result["decision"] in ("complete", "review_action"):
                result.update(decision="observe", reason="native_verification_required")
                for key in ("next_skill", "bindings", "target"):
                    result.pop(key, None)
        if not verifying and result["decision"] == "review_action" and prepare_action:
            return prepare_action(result, latest, invalidated_seq)
        return result
    except _NavigationIssue as err:
        return stop(str(err), "pause", navigation_issue=err.details, resend=False, missing=[str(err)])
    except EvidenceError as err:
        return stop(str(err))
    except Exception as err:
        return stop("story_internal_error", "pause", **review_fault(err))


def review_story(session, number, *, review_for, receipt_for, invalidated_seq=None, options=None, stations=None):
    """Return a read-only recommendation; no additional record or plan is persisted.

    review_for(original_observation) supplies a separately obtained frame review.
    receipt_for(run_id, task_id, call_id) retrieves the original terminal envelope.
    invalidated_seq is a host-state sequence, not an audit event index.
    """
    return _evaluate(session, number, review_for=review_for, receipt_for=receipt_for,
                     invalidated_seq=invalidated_seq, options=options, stations=stations)
