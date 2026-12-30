"""Opt-in native hooks for the 619 stories. No actuator, transport or planning loop."""
from copy import deepcopy
from dataclasses import replace

from .action_evidence import EvidenceError, review_fault
from .topagent_binding import binding_specs
from .topagent_cycle import attach_native_returns
from .topagent_handoff import _latest
from .topagent_protection import cup_constraint, pending_protection_queries, validate_story_protection
from .topagent_steps import _check_return_provider, _recorded, _scope_matches, observation_handlers, reviewed_registry
from .topagent_story import _evaluate, _rules
from .v6_log import _matches, _require, digest


def _usable(spec):
    return (spec.role == "action" and spec.requires_approval is True
            and not getattr(spec.handler, "synthetic", False)
            and spec.meta.get("provider") == "external"
            and _matches(spec.meta.get("return_fields"), control_returned=True))


def _signature(advice):
    fields = ("story", "decision", "next_skill", "bindings", "target", "confirmed",
              "observation_id", "sources", "verified_calls", "protection")
    return digest({k: advice.get(k) for k in fields})


def _matches_advice(advice, skill, args):
    return (advice.get("decision") == "review_action" and advice.get("next_skill") == skill
            and bool(args) and digest(args) == digest(advice.get("bindings"))
            and advice["confirmed"] == advice["verified_calls"])


_SUBJECT = {
    "place_seat": "chair_id", "place_water": "water_id", "move_slot": "cup_id",
    "store_old_cup": "cup_id", "open_drawer": "drawer_id", "put_bowl": "bowl_id",
    "close_drawer": "drawer_id", "discard_carton": "carton_id", "discard_right": "object_id",
    "move_box": "box_id", "retrieve_cup": "cup_id", "place_demo_bowl": "bowl_id",
    "tilt_empty": "cup_id", "shelve_bowl": "bowl_id", "stage_blue": "cup_id",
}


def _working_range(session, intent, report, row, cutoff, budget):
    """Use the host's current task, original arrival and this exact camera exposure."""
    from .operation_view import review_arrived_view, review_stationary_view

    skill = intent["next_skill"]
    oid = intent["bindings"][_SUBJECT[skill]]
    arrival = row["arrival_seq"]
    key = digest([skill, row["station_id"], arrival, report["verified_calls"], report.get("target", oid)])
    prior = {e["observation_id"] for e in session.audit if e.get("stage") == "story_recommendation"
             and e.get("view_check") == key and e["decision"] == "observe"
             and e["observation_id"] != row["observation_id"]}
    params = dict(skill=skill, object_id=oid, envelope=row["operation_envelope"],
                  attempts=len(prior), budget=budget)
    if arrival is None:
        view = review_stationary_view(row["data"], **params)
    elif row["arrival"] is None or arrival <= cutoff:
        view = dict(status="paused", reason="current_station_handoff_required")
    else:
        view = review_arrived_view(row["data"], arrival=row["arrival"], **params)
    result = dict(report, operation_view=view, view_check=key)
    if _matches(view, status="host_review", target_id=oid, within_envelope=True):
        return result
    result.update(decision="observe" if view["status"] == "needs_observation" else "pause",
                  reason=view["reason"], missing=[view.get("blocked_reason") or view["reason"]],
                  required_skill=skill)
    result.pop("bindings")
    result.pop("next_skill")
    return result


def _available(report, specs, ctx):
    """Report a missing consumer, preserving progress and avoiding a repeat scene query."""
    from agent_v1.tools import SchemaError, validate

    if report.get("decision") != "review_action":
        return report
    name = report["next_skill"]
    args = report["bindings"]
    decision, missing = "report", []
    if report["story"] == "03" and name == "discard_carton" and name not in specs and "discard_right" in specs:
        from .topagent_cleanup_story import discard_bindings
        name = "discard_right"
        args = discard_bindings(name, args)
    if (report["story"] == "02" and name == "move_slot" and name not in specs and "dexhand_grasp" in specs
            and "slot_centers_torso_m" not in report):
        from .topagent_native_slot import project_slot_sequence
        try:
            args = project_slot_sequence(report)
        except ValueError as exc:
            outside = str(exc) == "remaining_moves_outside_side_range"
            result = dict(report, decision="report" if outside else "observe",
                          reason=str(exc) if outside else "measured_offset_required",
                          required_skill="move_slot", missing=["compatible_slot_skill" if outside
                                                              else "signed_three_slot_measurement"])
            for field in ("bindings", "next_skill"):
                result.pop(field, None)
            return result
        name = "dexhand_grasp"
    if name in specs:
        try:
            validate(args, specs[name].parameters)
            if specs[name].meta.get("native_return") and name in ("discard_right", "shelve_bowl", "dexhand_grasp"):
                # The workstation receives a task or a text label, not our instance ID.
                # Apply its actual ambiguity check before offering a doomed approval.
                from agent_v1 import observation
                from agent_v1.external import _unique
                objects = observation.frame_objects(_latest(ctx.observations))
                _unique({oid: dict(obj, noun=obj.get("noun", obj.get("label")))
                         for oid, obj in objects.items()}, args, name)
            if name in ("discard_right", "shelve_bowl"):
                from agent_v1.whole_body import check_roles
                data = _latest(ctx.observations)["data"]
                objects = data["objects"]
                items = {role: objects[oid] for role, oid in args.items() if role.endswith("_id")}
                stations = {item["station"] for item in items.values() if item.get("station")}
                if data.get("robot_station"):
                    stations.add(data["robot_station"])
                _require(len(stations) <= 1 and data.get("held", "unknown") is None, "check_station_and_hands")
                check_roles(name, items, args, objects)
            return dict(report, next_skill=name, bindings=args)
        except SchemaError:
            reason = "registered_skill_argument_mismatch"
        except ValueError as exc:
            decision, reason, missing = "observe", "workstation_preconditions_missing", [str(exc)]
    else:
        reason = "required_skill_not_registered"
    result = dict(report, decision=decision, reason=reason, required_skill=name, missing=missing)
    for field in ("bindings", "next_skill"):
        result.pop(field, None)
    return result


def _same_cup_plan(session, ctx, report):
    """Require independent slot geometry and the action review to select the same physical cup."""
    if ctx.skill not in ("move_slot", "dexhand_grasp"):
        return True
    from .topagent_table_story import slot_bindings
    from .topagent_fixed_slot import FIXED_SLOTS

    pre = _recorded(session, ctx.step_id, "step_review").get("proposal", {})
    if not _matches(pre, instance_id=report.get("target"), decision="review_plan",
                    table_instance_id=report.get("table_instance_id")):
        return False
    if pre["place"] == "fixed_slot" or any(k in report for k in FIXED_SLOTS):
        if (ctx.skill != "move_slot" or pre["place"] != "fixed_slot"
                or not all(k in report and digest(pre.get(k)) == digest(report[k]) for k in FIXED_SLOTS)):
            return False
        signed = pre["offset_m"]
    else:
        signed = pre["distance_cm"] * (1 if pre["place"] == "left" else -1) / 100
    return (abs(signed - report["offset_m"]) <= 1e-6
            and all(k in report and digest(pre.get(k)) == digest(report[k])
                    for k in ("axis_in_plan", "axis_frame_id", "slot_axis_m", "measurement_ref"))
            and slot_bindings(pre["slot_objects"]) == report["slot_bindings"])


def story_registry(number, *, actions, session_for, frame_for, inventory_for_frame,
                   receipt_for, review_for, still_current, effect_for=None, catalog=None,
                   cup_before=None, invalidated_seq=None, options_for=None, bindings=None, stations=None,
                   native_registry=None, view_budget=1):
    """Wrap only operator-approved SkillSpec instances supplied by the host.

    review_story is a passive host query. Its result must agree at approval
    with both the bound arguments and a fresh review. still_current is called
    at the approved handoff with the exact source observation and skill.
    The shelf and move_slot
    actions additionally require review_step and their dedicated P0 verifier.
    No automatic replan, invocation, retry or credential handling.
    """
    from agent_v1.tools import SkillSpec, ToolRegistry

    _rules(number)
    _require(type(view_budget) is int and view_budget >= 0, "invalid_view_budget")
    _require(all(callable(f) for f in (session_for, frame_for, inventory_for_frame, receipt_for,
                                       review_for, still_current)), "missing_story_providers")
    specs = tuple(actions)
    _require(specs and all(_usable(s) for s in specs) and len(set(s.name for s in specs)) == len(specs),
             "approved_external_skills_required")
    available = {s.name: s for s in specs}
    for spec in specs:
        _check_return_provider(spec, native_registry)
    single = {"05": "shelve_bowl", "02": "move_slot"}.get(number)
    if single == "move_slot" and single not in available:
        single = "dexhand_grasp"
    p0 = None
    if single and any(s.name == single for s in specs):
        _require(callable(effect_for), "independent_effect_provider_required")
        p0 = reviewed_registry(action=next(s for s in specs if s.name == single), session_for=session_for,
                               frame_for=frame_for, inventory_for_frame=inventory_for_frame,
                               receipt_for=receipt_for, effect_for=effect_for, still_current=still_current,
                               catalog=catalog, cup_before=cup_before, invalidated_seq=invalidated_seq,
                               native_registry=native_registry)

    def evaluate(ctx, checked=None):
        session = session_for()
        _require(_scope_matches(session, ctx), "foreign_host_context")

        def prepare(intent, latest, cutoff):
            report = _available(intent, available, ctx)
            if report["decision"] != "review_action" or not session.state.get("story_context"):
                return report
            return _working_range(session, intent, report, latest, cutoff, view_budget)

        return _evaluate(session, number, review_for=review_for, receipt_for=receipt_for,
                         invalidated_seq=invalidated_seq() if invalidated_seq else None,
                         options=options_for() if options_for else None, checked=checked, stations=stations,
                         verifying=ctx.skill == "verify_effect", prepare_action=prepare)

    def review(_, ctx):
        report = evaluate(ctx)
        session = session_for()
        if constraint := cup_constraint(report, session.state):
            report["protection_goal"] = constraint
        if number in ("04", "05") and session.state.get("object_requirements"):
            queries = pending_protection_queries(session.view()["object_checks"])
            if queries:
                report["protection_lookups"] = queries
        ctx.emit("story_recommendation", signature=_signature(report), decision=report["decision"],
                 reviewed_observation_id=(_latest(ctx.observations) or {}).get("observation_id"),
                 navigation_issue=report.get("navigation_issue"),
                 reason=report.get("reason"), missing=report.get("missing", []),
                 assisted=report.get("assisted"), next_skill=report.get("next_skill"),
                 station_id=report.get("station_id"), required_skill=report.get("required_skill"),
                 view_check=report.get("view_check"), operation_view=report.get("operation_view"),
                 sources=report.get("sources", {}),
                 confirmed=report["confirmed"], observation_id=report.get("observation_id"),
                 question=report.get("question"), question_text=report.get("question_text"),
                 **{key: report[key] for key in ("error_type", "error_source") if key in report})
        return dict(status="ok", data=report)

    def bind(args, ctx):
        result = original_bind.handler(args, ctx)
        data = result["data"]
        if ctx.clarification or data.get("status") != "ambiguous":
            return result
        # The planner may ask for "a chair" or "a bottle". Only narrow a
        # genuine ambiguity to the current, independently reviewed story role.
        report = evaluate(ctx)
        if report["decision"] != "review_action":
            return result
        roles = {v for k, v in report.get("bindings", {}).items() if k.endswith("_id")}
        candidates = roles.intersection(data.get("candidate_ids", ())).difference(ctx.exclusions)
        if len(candidates) != 1:
            return result
        oid, = candidates
        obs = _latest(ctx.observations)
        item = obs["data"]["objects"][oid]
        if (obs["observation_id"] != report["observation_id"]
                or not _matches(item, noun=args["target_label"], **args.get("attributes", {}))):
            return result
        ctx.emit("story_role", candidates=data["candidate_ids"], selected=oid,
                 observation_id=obs["observation_id"], reason=report["reason"])
        return dict(status="ok", data=dict(data, status="ready", candidate_ids=[oid],
                    selected_object_id=oid, needs_followup=False, followup=None))

    def shelf_pair(step_id, args):
        from .field_shared_shelf import review_story_shelf
        return review_story_shelf(session_for(), step_id=step_id, args=args,
                                  review_for=review_for, catalog=catalog)

    def guard(spec):
        def guarded(args, ctx):
            try:
                session = session_for()
                report = evaluate(ctx)
                if report["reason"] == "story_internal_error":
                    return dict(status="rejected", data=dict(reason=report["reason"], sent=False,
                                error_type=report["error_type"], error_source=report["error_source"]))
                last = next((e for e in reversed(session.audit) if e.get("stage") == "story_recommendation"
                             and e["event"] == "skill_io" and e["skill"] == "review_story"), {})
                if (validate_story_protection(report, session.state)
                        or not _matches_advice(report, spec.name, args) or last.get("signature") != _signature(report)
                        or not _same_cup_plan(session, ctx, report)):
                    return dict(status="rejected", data=dict(reason="review_current_story_before_action", sent=False))
                if spec.name == "shelve_bowl":
                    pair = shelf_pair(ctx.step_id, args)
                    if pair["status"] != "preview_only":
                        return dict(status="rejected", data=dict(reason=pair["reason"], sent=False))
                if spec.name != single and still_current(ctx, deepcopy(_latest(ctx.observations))) is not True:
                    return dict(status="rejected", data=dict(reason="review_current_story_before_action", sent=False))
                ctx.emit("story_review_used", sources=report["sources"])
            except EvidenceError as err:
                return dict(status="rejected", data=dict(reason=str(err), sent=False))
            except Exception as err:
                return dict(status="rejected", data=dict(reason="story_internal_error", sent=False,
                                                         **review_fault(err)))
            return spec.handler(args, ctx)
        return replace(spec, handler=guarded, version=spec.version + "-619-story1")

    def verify(args, ctx):
        single_result = None
        if ctx.target["skill"] == single:
            single_result = p0.get("verify_effect").handler(args, ctx)
            if single_result.get("conclusion") != "success":
                return single_result
        latest = _latest(ctx.observations)
        if not latest or latest["target_call_id"] != ctx.target["call_id"]:
            return dict(status="ok", conclusion="uncertain", reason="fresh_post_action_observation_required",
                        evidence=[])
        oid, call = latest["observation_id"], ctx.target["call_id"]
        checked = (dict(call_id=call, observation_id=oid, reason=single_result["reason"], verify_id=ctx.call_id)
                   if single_result else None)
        report = evaluate(ctx, checked)
        verdict, reason, evidence = "uncertain", report["reason"], []
        if call in report["confirmed"]:
            verdict, evidence = "success", [oid]
            reason = single_result["reason"] if single_result else "step_confirmed_by_independent_review"
            ctx.emit("story_review_used", sources=report["sources"])
        elif report.get("failure") is True:
            verdict, evidence = "failure", [oid]
        return dict(status="ok", conclusion=verdict, reason=reason, evidence=evidence)

    observe, _ = observation_handlers(session_for, frame_for, inventory_for_frame, receipt_for)
    registry = ToolRegistry(binding_specs() if bindings is None else bindings)
    original_bind = registry.get("bind_object")
    registry.register(replace(original_bind, handler=bind, version="619-story-role1"), replace=True)
    if p0:
        registry.register(p0.get("review_step"))
        if single == "shelve_bowl":
            registry.review_shelf_pair = shelf_pair
    for spec in specs:
        registry.register(guard(p0.get(spec.name) if spec.name == single else spec))
    schema = dict(type="object", properties={}, additionalProperties=False)
    for name, role, fn in (("observe", "observe", observe), ("verify_effect", "verify", verify),
                           ("review_story", "query", review)):
        registry.register(SkillSpec(name, "Check the current observations, step and remaining conditions.",
                                    schema, fn, role=role, meta=dict(provider="external", discovery=role == "query")))
    return attach_native_returns(registry, native_registry)
