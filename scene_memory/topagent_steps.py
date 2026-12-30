"""Optional providers for native TopAgent. No controller, planner or side-channel state."""
from copy import deepcopy
from dataclasses import replace

from .action_evidence import EvidenceError, _id, review_fault
from .station_frame import exposure_bounds
from .topagent_binding import binding_specs
from .topagent_cup_step import cup_verdict, review_cup_move
from .topagent_cycle import attach_native_returns, cycle_advice, handoff_problem, observation_cutoff, original_receipt
from .topagent_effect import shelf_control_returned
from .topagent_handoff import _before, _inventory_result, _latest, _missing, review_shelf_step
from .topagent_observation_needs import _project, observation_needs
from .topagent_readonly import _post_capture
from .topagent_skills import DOCUMENTED, SHELF
from .v6_log import _matches, _require, digest


def _recorded(session, step, stage, call_id=None):
    """A proposal lives only in the host journal, just like the action it qualifies."""
    for event in reversed(session.audit):
        if (event["event"] == "skill_io" and event["stage"] == stage and event.get("action_step") == step
                and (call_id is None or event["call_id"] == call_id)):
            return event
    return {}


def _fresh(data, previous):
    if not _matches(data, timestamp_source="exposure") or not _id(data.get("clock_id")):
        return False
    try:
        earliest, _ = exposure_bounds(data)
        return (not previous or _matches(previous, clock_id=data["clock_id"])
                and exposure_bounds(previous)[1] < earliest)
    except ValueError:
        return False


def _inventory(data, jpeg, inventory_for_frame):
    candidate = inventory_for_frame(jpeg, deepcopy(data))
    # Recompute every positive relation. Never accept free_layers, on or an
    # earlier cached projection in lieu of its aligned supporting facts.
    source = _project(candidate)
    result = _inventory_result(data, source)
    if "pose_id" in source:
        _require(_id(source["pose_id"]), "invalid_observation_pose")
        data["pose_id"] = source["pose_id"]
    for key in ("relation_evidence", "receipt_sha256", "evidence", "image_size", "detector_receipt", "model"):
        if key in source:
            data[key] = deepcopy(source[key])
    return result


def _scope_matches(session, ctx):
    return ((session.run_id, session.task_id) == (ctx.run_id, ctx.task_id)
            and session.state["scene_version"] == ctx.scene_version
            and ctx.call_id in session.state["calls"])


def _allowable(action):
    expected = dict(control_returned=True)
    if action.name == "shelve_bowl":
        expected.update(task=SHELF, step=DOCUMENTED[SHELF])
    return (action.name in ("shelve_bowl", "move_slot", "dexhand_grasp") and action.role == "action"
            and action.requires_approval is True and action.meta.get("provider") == "external"
            and not getattr(action.handler, "synthetic", False)
            and _matches(action.meta.get("return_fields"), **expected))


def _check_return_provider(action, registry):
    if action.meta.get("native_return"):
        original = registry.get(action.name) if registry is not None else None
        _require(original is action
                 and callable(getattr(registry, "accept_return", None)), "matching_native_registry_required")


def observation_handlers(session_for, frame_for, inventory_for_frame, receipt_for):
    """Share the same passive and targeted camera boundary across all five stories."""
    def lookup(session, ctx):
        original = original_receipt(session, ctx.target, receipt_for)
        if original is None:
            return None, "original_return_not_matched"
        if (ctx.target["skill"] == "shelve_bowl" and original["result"]["status"] == "ok"
                and not shelf_control_returned(ctx, original)):
            return None, "matching_control_return_required"
        before = next((o for o in reversed(ctx.observations) if o["subject"] == "world"
                       and o["seq"] < ctx.target["seq"]), None)
        if not before or not _fresh(before["data"], None):
            return None, "matching_pre_action_exposure_required"
        return original, handoff_problem(original, before_ns=exposure_bounds(before["data"])[1])

    def observe(_, ctx):
        session = session_for()
        _require(_scope_matches(session, ctx), "foreign_host_context")
        old = _latest(ctx.observations)
        if ctx.target is not None:
            original, problem = lookup(session, ctx)
            if problem:
                return dict(status="rejected", data=dict(reason=problem))
            meta, jpeg = frame_for(ctx)
            try:
                result = _post_capture(ctx, meta, jpeg)
            except (ValueError, TypeError, KeyError, OverflowError):
                return dict(status="rejected", data=dict(reason="invalid_post_action_camera_evidence"))
            data = result["observations"][0]["data"]
            problem = handoff_problem(original, clock_id=data.get("clock_id"),
                                      exposure_ns=exposure_bounds(data)[0] if _fresh(data, None) else None)
            if not _fresh(data, old["data"]) or problem:
                return dict(status="rejected", data=dict(reason=problem or "linked_exposure_required"))
            if ctx.target["skill"] != "shelve_bowl":
                return _inventory(data, jpeg, inventory_for_frame)
            return result
        meta, jpeg = frame_for(ctx)
        result = _before(ctx, meta, jpeg, verified_calls=session.state["verified_actions"])
        data = result["observations"][0]["data"]
        if not _id(data.get("map_version")):
            return dict(status="rejected", data=dict(reason="observation_map_version_required"))
        if not _fresh(data, old["data"] if old else None):
            return dict(status="rejected", data=dict(reason="fresh_exposure_required"))
        return _inventory(data, jpeg, inventory_for_frame)

    return observe, lookup


def reviewed_registry(*, action, session_for, frame_for, inventory_for_frame, receipt_for,
                      effect_for, still_current, catalog=None, cup_before=None, invalidated_seq=None,
                      bindings=None, native_registry=None):
    """Bind one existing, approval-gated skill. Never construct a dispatch request.

    session_for() must return the native session using this registry.
    frame_for(ctx) -> (metadata, JPEG). inventory_for_frame(jpeg, data) -> single-frame
    inventory and supporting relation receipt. receipt_for(run, task, call) -> original
    deliver envelope. effect_for(ctx) -> shelf {effect, review_bytes} or cup
    {raw, raw_plan, review}. cup_before(step_id, observation) -> (goal, review).
    still_current(ctx, observation) must confirm an unexpired, skill-specific
    preflight at handoff, after any dedicated shelf or cup review.
    invalidated_seq() optionally reports the last station change, wait or intervention.
    All providers are trusted host inputs, never fields from a model.
    """
    from agent_v1.tools import SkillSpec, ToolRegistry

    _require(_allowable(action), "expected_approved_external_skill_with_control_return")
    _check_return_provider(action, native_registry)
    shelf = action.name == "shelve_bowl"
    _require(catalog is not None if shelf else callable(cup_before), "missing_skill_preconditions")
    _require(all(callable(f) for f in (session_for, frame_for, inventory_for_frame,
                                       receipt_for, effect_for, still_current)), "missing_step_providers")
    if shelf:
        from .topagent_shelf_review import shelf_step_verdict

    def current(ctx):
        session = session_for()
        _require(_scope_matches(session, ctx), "foreign_host_context")
        return session

    def cutoff(session):
        return observation_cutoff(session, invalidated_seq() if invalidated_seq is not None else None)

    observe, lookup = observation_handlers(session_for, frame_for, inventory_for_frame, receipt_for)

    def review(args, ctx):
        session = current(ctx)
        sid = args["action_step"]
        step = next((s for s in session.state["steps"] or () if s["id"] == sid), None)
        if not step or step["skill"] != action.name:
            return dict(status="rejected", data=dict(reason="unknown_action_step"))
        limit = cutoff(session)
        report = cycle_advice(session, sid, invalidated_seq=limit, receipt_for=receipt_for)
        if report["decision"] != "bindings_current":
            return dict(status="ok", data=report)
        obs = _latest(ctx.observations)
        data = dict(obs["data"], observation_id=obs["observation_id"])
        if obs["target_call_id"] is not None or not _fresh(data, None):
            proposal = dict(decision="observe", missing=["new_inventory_with_exposure"])
        else:
            if shelf:
                needs = observation_needs(data, "05")
                proposal = review_shelf_step(session, sid, catalog, invalidated_seq=limit)
            else:
                goal, evidence = cup_before(sid, deepcopy(obs))
                needs = observation_needs(data, "02", cup_evidence=evidence)
                proposal = review_cup_move(session, sid, goal, evidence, invalidated_seq=limit)
                if proposal["decision"] == "review_plan":
                    proposal["goal_sha256"] = digest(goal)
            if needs["status"] != "facts_established":
                proposal = dict(decision="observe", followups=needs["followups"])
        ctx.emit("step_review", action_step=sid, proposal=deepcopy(proposal),
                 observation=obs["observation_id"], args_sha256=digest(step["args"]),
                 version=session.state["plan_version"])
        return dict(status="ok", data=dict(proposal, execution_authorized=False))

    def guarded(args, ctx):
        try:
            session = current(ctx)
            obs = _latest(ctx.observations)
            review = _recorded(session, ctx.step_id, "step_review")
            proposal = review.get("proposal", {})
            if (not obs or not _matches(review, observation=obs["observation_id"], args_sha256=digest(args),
                             version=session.state["plan_version"])
                    or not _matches(proposal, decision="review_with_operator" if shelf else "review_plan")
                    or obs["seq"] <= cutoff(session)
                    or any(c["seq"] > obs["seq"] and c["role"] == "action" and c["call_id"] != ctx.call_id
                           for c in session.state["calls"].values())):
                return dict(status="rejected", data=dict(reason="fresh_review_required", sent=False))
            if shelf:
                if _missing(obs, args, catalog, ctx.run_id, ctx.task_id, ctx.scene_version):
                    return dict(status="rejected", data=dict(reason="shelf_preconditions_changed", sent=False))
            else:
                goal, evidence = cup_before(ctx.step_id, deepcopy(obs))
                if (digest(evidence) != proposal["evidence_sha256"] or digest(goal) != proposal["goal_sha256"]):
                    return dict(status="rejected", data=dict(reason="cup_preconditions_changed", sent=False))
            if still_current(ctx, deepcopy(obs)) is not True:
                return dict(status="rejected", data=dict(reason="fresh_review_required", sent=False))
            ctx.emit("review_used", action_step=ctx.step_id, proposal=deepcopy(proposal))
        except EvidenceError as err:
            return dict(status="rejected", data=dict(reason=str(err), sent=False))
        except Exception as err:
            return dict(status="rejected", data=dict(reason="step_internal_error", sent=False, **review_fault(err)))
        # Exceptions from a handoff reach the native unknown-outcome path.
        return action.handler(args, ctx)

    def verify(_, ctx):
        session = current(ctx)
        original, problem = lookup(session, ctx)
        if not problem:
            obs = _latest(ctx.observations)
            if (not obs or obs["target_call_id"] != ctx.target["call_id"]
                    or obs["seq"] <= cutoff(session)):
                problem = "fresh_post_action_observation_required"
            else:
                pre = next(o for o in reversed(ctx.observations)
                           if o["subject"] == "world" and o["seq"] < ctx.target["seq"])
                fields = original["result"]["data"]
                if (not _matches(pre["data"], clock_id=fields["clock_id"])
                        or exposure_bounds(pre["data"])[1] >= fields["operation_start_ns"]):
                    problem = "matching_pre_action_exposure_required"
                elif not _fresh(obs["data"], pre["data"]):
                    problem = "fresh_post_action_observation_required"
                else:
                    problem = handoff_problem(original, clock_id=obs["data"]["clock_id"],
                                              exposure_ns=exposure_bounds(obs["data"])[0])
        if problem:
            return dict(status="ok", conclusion="uncertain", reason=problem, evidence=[])
        try:
            bundle = effect_for(ctx) or {}
        except FileNotFoundError:
            bundle = {}
        except (EvidenceError, OSError) as exc:
            reason = str(exc) if isinstance(exc, EvidenceError) else "invalid_effect_record"
            return dict(status="ok", conclusion="uncertain", reason=reason, evidence=[])
        except Exception as exc:
            ctx.emit("effect_review_error", **review_fault(exc))
            return dict(status="ok", conclusion="uncertain", reason="effect_review_internal_error", evidence=[])
        if shelf and isinstance(bundle, tuple) and len(bundle) == 2:
            bundle = dict(effect=bundle[0], review_bytes=bundle[1])
        if not isinstance(bundle, dict):
            return dict(status="ok", conclusion="uncertain", reason="invalid_effect_record", evidence=[])
        if shelf:
            return shelf_step_verdict(ctx, receipt=original, effect=bundle.get("effect"),
                                      review_bytes=bundle.get("review_bytes"),
                                      field_profile=(catalog.get(SHELF) or {}).get("field_profile"),
                                      process=bundle.get("process"))
        used = _recorded(session, ctx.step_id, "review_used", ctx.target["call_id"])
        if "cup_before" in bundle and (not isinstance(bundle["cup_before"], dict)
                or set(bundle["cup_before"]) != {"evidence_sha256", "goal_sha256"}
                or not _matches(used.get("proposal"), **bundle["cup_before"])):
            return dict(status="ok", conclusion="uncertain", reason="changed_cup_preflight", evidence=[])
        verdict = cup_verdict(ctx, proposal=used.get("proposal"), receipt=original, raw=bundle.get("raw"),
                              raw_plan=bundle.get("raw_plan"), review=bundle.get("review"),
                              fixed_folder=bundle.get("fixed_folder"))
        if verdict["conclusion"] == "success":
            ctx.emit("confirmed_slots", action_step=ctx.step_id, slots=deepcopy(bundle["review"]["slot_objects"]))
        return verdict

    registry = ToolRegistry(binding_specs() if bindings is None else bindings)
    registry.register(replace(action, handler=guarded, version=action.version + "-review1"))
    for name, role, handler in (("observe", "observe", observe), ("verify_effect", "verify", verify),
                                ("review_step", "query", review)):
        props = {"action_step": dict(type="string", maxLength=48)} if handler is review else {}
        registry.register(SkillSpec(name, "Review one step and its evidence. Never grants action authority.",
                                    dict(type="object", properties=props, required=list(props), additionalProperties=False),
                                    handler, role=role, meta=dict(provider="external", discovery=role == "query")))
    return attach_native_returns(registry, native_registry)
