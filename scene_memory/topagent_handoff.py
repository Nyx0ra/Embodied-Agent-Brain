"""Single-skill TopAgent integration for 05. All external I/O belongs to the caller."""
from copy import deepcopy
from dataclasses import replace
import re

from .action_evidence import _id
from .station_frame import same_camera_service
from .topagent_binding import binding_specs
from .topagent_effect import _coral, shelf_control_returned, shelf_verdict
from .topagent_memory import review_action
from .topagent_readonly import (_capture_result, _local_bindings, _result, initial_capture_result,
                                post_shelf_capture_result)
from .topagent_relations import _check_link
from .topagent_shelf import review_shelf
from .v6_log import _matches, _require, digest


def _latest(observations):
    return next((o for o in reversed(observations) if o["subject"] == "world"), None)


def _missing(obs, args, catalog, run_id, task_id, version):
    if not obs or not _matches(obs, scene_version=version, target_call_id=None):
        return ["observe_before_shelf"]
    data = obs["data"]
    if (not _coral(data) or not _id(data.get("map_version"))
            or not _matches(data, run_id=run_id, task_id=task_id, scene_version=version,
                            observation_call_id=obs["after_call"], after_call_id=None, synthetic=False)):
        return ["linked_coral_frame_and_map"]
    if data.get("inventory_scope") != "scene_relations" or not data.get("relation_evidence_sha256"):
        return ["independent_support_and_layer_evidence"]
    review = review_shelf(data, _local_bindings(obs), catalog)
    if review["missing"]:
        return review["missing"]
    ids = review["bound"]
    checks = data["relation_review"]
    if (checks["placement"].get(ids["bowl"]) != "direct"
            or checks["layers"].get(ids["rack"], {}).get("2") != "free"):
        return ["independent_support_and_layer_evidence"]
    if not _matches(args, bowl_id=ids["bowl"], rack_id=ids["rack"], layer=2):
        return ["rebind_shelf_roles"]
    if any(data["objects"][oid].get("placement_status") == "conflict" for oid in ids.values()):
        return ["recheck_placement"]
    if data.get("held") is not None:
        return ["empty_hands"]
    return []


def review_shelf_step(session, step_id, catalog, *, invalidated_seq=None):
    """Optional before-turn diagnosis. Host approval and the handler check still apply."""
    report = review_action(session, step_id, invalidated_seq=invalidated_seq)
    if report["decision"] != "bindings_current":
        return report
    step = next(s for s in session.state["steps"] if s["id"] == step_id)
    _require(step["skill"] == "shelve_bowl", "Expected a shelf action")
    missing = _missing(_latest(session.state["observations"]), step["args"], catalog,
                       session.run_id, session.task_id, session.state["scene_version"])
    return dict(report, missing=missing, decision="observe" if missing else "review_with_operator")


def _before(ctx, capture, jpeg, *, verified_calls=()):
    if not ctx.observations:
        return initial_capture_result(ctx, capture, jpeg)
    # A new inventory after an action needs a verified predecessor and
    # a different, untargeted capture. Never recycle the terminal image.
    previous = _latest(ctx.observations)
    _require(previous and (previous["target_call_id"] is None
                           or previous["target_call_id"] in verified_calls)
             and ctx.skill == "observe" and ctx.target is None and _id(ctx.call_id)
             and capture.get("after_call_id") is None, "expected_pre_action_refresh")
    old = previous["data"]
    _require(_coral(old) and same_camera_service(old, capture, capture=True) and _matches(
        old, run_id=ctx.run_id, task_id=ctx.task_id, source_id=capture["serial"],
        camera_session=capture["session"], map_version=capture.get("map_version"),
        scene_version=ctx.scene_version, synthetic=False)
        and old["frame_id"] <= capture["baseline_frame_id"]
        and old["device_timestamp_ms"] <= capture["baseline_timestamp_ms"]
        and all(o["after_call"] != ctx.call_id and o["data"].get("image_sha256") != capture["sha256"]
                for o in ctx.observations), "foreign_or_reused_refresh")
    data = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=None, scene_version=ctx.scene_version + 1, synthetic=False,
                objects={})
    return _capture_result(data, capture, jpeg, None, None, None)


def _inventory_result(data, inventory):
    _require(_matches(inventory, **{k: data[k] for k in ("run_id", "task_id", "observation_call_id")})
             and inventory.get("inventory_scope") in ("semantic_2d_only", "scene_relations"),
             "unlinked_observation_inventory")
    if inventory.get("inventory_scope") == "scene_relations":
        evidence = inventory["relation_evidence"]
        _check_link(inventory, evidence)
        _require(re.fullmatch("[0-9a-f]{64}", inventory["receipt_sha256"]),
                 "missing_detector_receipt")
        data.update(receipt_sha256=inventory["receipt_sha256"],
                    relation_source=evidence["source_kind"],
                    relation_evidence_sha256=digest(evidence),
                    relation_review=deepcopy(inventory["relation_review"]))
    return _result(data, inventory)


def shelf_registry(catalog, *, frame_for, inventory_for_frame, receipt_for, effect_for,
                   still_current=None, submit=None):
    """Build a dedicated registry for integration.start. No transport by default.

    frame_for(ctx) supplies (linked metadata, JPEG). inventory_for_frame(jpeg,
    data) supplies the trusted inventory for that frame. receipt_for(run_id,
    task_id, call_id) retrieves the original deliver envelope. effect_for(ctx)
    supplies (trusted ToolResult, review bytes) or None. Never use model arguments
    as inputs to these providers. A submission requires both explicit callbacks
    and normal TopAgent approval. Never retry an uncertain handoff here.
    """
    from agent_v1.tools import SkillSpec, ToolRegistry
    from agent_v1.workstation import register_workstation_skills

    def receipt(ctx):
        return receipt_for(ctx.run_id, ctx.task_id, ctx.target["call_id"]) if ctx.target else None

    def observe(_, ctx):
        if ctx.target is not None:
            original = receipt(ctx)
            if not shelf_control_returned(ctx, original):
                return dict(status="rejected", data=dict(reason="matching_control_return_required"))
            meta, jpeg = frame_for(ctx)
            return post_shelf_capture_result(ctx, meta, jpeg, receipt=original)
        meta, jpeg = frame_for(ctx)
        data = _before(ctx, meta, jpeg)["observations"][0]["data"]
        inventory = inventory_for_frame(jpeg, deepcopy(data))
        return _inventory_result(data, inventory)

    def verify(_, ctx):
        original = receipt(ctx)
        initial = shelf_verdict(ctx, receipt=original)
        if initial["reason"] != "independent_shelf_review_required":
            return initial
        bundle = effect_for(ctx)
        if bundle is None:
            return initial
        effect, raw = bundle
        return shelf_verdict(ctx, receipt=original, effect=effect, review_bytes=raw)

    native = register_workstation_skills(ToolRegistry(), submit=submit or (lambda _: False)).get("shelve_bowl")

    def guarded(args, ctx):
        obs = _latest(ctx.observations)
        try:
            missing = _missing(obs, args, catalog, ctx.run_id, ctx.task_id, ctx.scene_version)
            if not missing and (submit is None or still_current is None):
                missing = ["handoff_disabled"]
            if not missing and still_current(ctx, deepcopy(obs)) is not True:
                missing = ["observation_expired"]
        except (KeyError, ValueError, TypeError, AttributeError):
            missing = ["invalid_shelf_evidence"]
        if missing:
            ctx.emit("precondition_refused", missing=missing, sent=False)
            return dict(status="rejected", data=dict(missing=missing, sent=False))
        # The native handler owns dispatch. Exceptions after this boundary
        # must reach the host as unknown delivery, never as a preflight refusal.
        return native.handler(args, ctx)

    registry = ToolRegistry(binding_specs())
    registry.register(replace(native, handler=guarded, version="619-shelf-1"))
    for name, role, fn in (("observe", "observe", observe), ("verify_effect", "verify", verify)):
        registry.register(SkillSpec(name, "Check the current shelf task.",
                                    dict(type="object", properties={}, additionalProperties=False),
                                    fn, role=role, meta=dict(provider="external")))
    return registry
