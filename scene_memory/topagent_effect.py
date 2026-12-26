"""Read-only bridge from a trusted ShelfBowlEffect review to TopAgent.verify_effect."""
from hashlib import sha256
import re

from core.structured_output import strict_json
from .action_evidence import _id
from .station_frame import _time, camera_linked, same_camera_service
from .topagent_skills import DOCUMENTED, SHELF
from .v6_log import _matches


def _external(row):
    return (isinstance(row, dict) and row.get("source_kind") not in ("synthetic", "simulated", "map")
            and not any(row.get(k) for k in ("synthetic", "simulated", "archived", "preview_only")))


def shelf_control_returned(ctx, receipt):
    """Check the original deliver envelope for an observe or verify_effect call."""
    action = ctx.target
    if ctx.skill not in ("observe", "verify_effect") or not isinstance(action, dict):
        return False
    step_id = action.get("step_id") if ctx.skill == "observe" and ctx.step_id is None else ctx.step_id
    fields = dict(task=SHELF, step=DOCUMENTED[SHELF], control_returned=True)
    if (not _matches(action, role="action", skill="shelve_bowl", status="ok", step_id=step_id)
            or not _matches(action.get("return_fields"), **fields)
            or not _matches(action.get("args"), layer=2)
            or not all(_id(k) for k in (ctx.run_id, ctx.task_id, step_id, action.get("call_id"),
                                        action["args"].get("bowl_id"), action["args"].get("rack_id")))
            or type(action.get("scene_version")) is not int or type(ctx.scene_version) is not int
            or not 0 <= action["scene_version"] <= ctx.scene_version
            or type(action.get("settled_seq")) is not int or type(action.get("seq")) is not int
            or action["settled_seq"] <= action["seq"] or not _external(action)):
        return False
    if not _matches(receipt, run_id=ctx.run_id, task_id=ctx.task_id, call_id=action["call_id"],
                    scene_version=action["scene_version"]):
        return False
    result = receipt.get("result")
    return (_matches(result, status="ok") and _matches(result.get("data"), **fields)
            and ("scene_version" not in result or
                 type(result["scene_version"]) is int
                 and action["scene_version"] <= result["scene_version"] <= ctx.scene_version)
            and all(_external(row) for row in (receipt, result, result["data"])))


def _coral(data):
    """Legacy predicate shared by the shelf, cup and story evaluators."""
    return (_external(data) and camera_linked(data) and not data.get("before_control_return")
            and _id(data.get("source_id")) and _id(data.get("camera_session"))
            and _time(data.get("device_timestamp_ms"))
            and isinstance(data.get("image_sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", data.get("image_sha256", "")))


def _latest_frame(ctx):
    # Like the host, never search back past a newer world observation.
    latest = next((o for o in reversed(ctx.observations) if o["subject"] == "world"), None)
    target = ctx.target["call_id"]
    if (not _matches(latest, target_call_id=target, scene_version=ctx.scene_version)
            or type(latest.get("seq")) is not int or latest["seq"] <= ctx.target["settled_seq"]
            or not _id(latest.get("observation_id")) or not _id(latest.get("after_call"))
            or latest["after_call"] == target):
        return None
    data = latest["data"]
    if (not _matches(data, run_id=ctx.run_id, task_id=ctx.task_id, scene_version=ctx.scene_version,
                     observation_call_id=latest["after_call"], after_call_id=target, synthetic=False)
            or not _coral(data)):
        return None
    # The host counter and the reviewer's physical map version are separate
    # domains. Require the same map attribution before and after this call.
    before = next((o for o in reversed(ctx.observations)
                   if o["subject"] == "world" and o["seq"] < ctx.target["seq"]), None)
    version = ctx.target["scene_version"]
    if (not _matches(before, scene_version=version) or not _id(data.get("map_version"))
            or not _matches(before["data"], run_id=ctx.run_id, task_id=ctx.task_id, synthetic=False,
                            scene_version=version, map_version=data["map_version"])):
        return None
    for prior in ctx.observations:
        if prior is latest:
            continue
        older = prior["data"]
        if prior["subject"] == "world" and prior["seq"] >= before["seq"]:
            if (not _coral(older) or not same_camera_service(older, data)
                    or older["camera_session"] != data["camera_session"]
                    or older["source_id"] != data["source_id"] or older["frame_id"] >= data["frame_id"]
                    or older["device_timestamp_ms"] >= data["device_timestamp_ms"]):
                return None
        if (prior.get("observation_id") == latest["observation_id"]
                or any(older.get(k) == data[k] for k in ("image_sha256", "evidence_ref"))):
            return None
    return latest


def _linked_independent_review(ctx, obs, effect, raw):
    """Bind the trusted provider's review, including inconclusive reviews, to this call."""
    payload = effect.payload
    stamp = payload["shelf_window"]
    if (not _external(payload)
            or not _matches(payload, evidence_mode="independently_annotated_fixed_view",
                            post_execution_verified=True)
            or not isinstance(raw, bytes) or stamp["review_sha256"] != sha256(raw).hexdigest()
            or not any(r.id == payload["review_resource_id"] and r.media_type == "application/json"
                       and r.uri == "blob:" + stamp["review_sha256"] for r in effect.resource_refs)):
        return None
    review = strict_json(raw)
    scope, view, rows = review["scope"], review["view"], review["observations"]
    args, data = ctx.target["args"], obs["data"]
    # Only shared identities are supported. No inference between unrelated namespaces.
    ids = dict(execution_call_id=ctx.target["call_id"], item_id=args["bowl_id"], zone_id=args["rack_id"])
    if (not all(_external(r) and r.get("source_kind") != "executor"
                and r.get("independent_of_executor", True) is True for r in (review, scope, view, *rows))
            or not _matches(scope, session_id=ctx.run_id, task_id=ctx.task_id, **ids)
            or not _matches(payload, scene_version=scope["scene_version"], **ids)
            or not _matches(view, level=2, zone_id=ids["zone_id"], scene_version=scope["scene_version"])
            or not _id(scope["stop_record_id"]) or not _id(scope["end_record_id"])
            or not _id(scope["scene_version"]) or data.get("map_version") != scope["scene_version"]
            or view["camera_session"] != data["camera_session"] or len(rows) < 4):
        return None
    # The independent reviewer checks a grasp and >=3 terminal exposures.
    # TopAgent may cite just the current world observation, never superseded IDs.
    times = [r["exposure_ns"] for r in rows]
    digests = [r["detection"]["image_sha256"] for r in rows]
    if (not all(_external(r) and _external(r["detection"])
                and r["detection"]["profile_id"] != "synthetic" for r in rows)
            or any(type(t) is not int or t < 0 for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))
            or (stamp["first_ns"], stamp["last_ns"]) != (times[1], times[-1])
            or len(set(digests)) != len(rows) or digests[-1] != data["image_sha256"]):
        return None
    checks = review["checks"]
    keys = ("released", "stable", "in_goal_zone")
    if not _matches(payload, **{k: checks[k] for k in keys}):
        return None
    return review


def _independent_checks(ctx, obs, effect, raw):
    review = _linked_independent_review(ctx, obs, effect, raw)
    if review is None:
        return None
    checks = review["checks"]
    keys = ("released", "stable", "in_goal_zone")
    stamp = effect.payload["shelf_window"]
    if all(checks[k] is True for k in keys) and stamp.get("interrupted") is False:
        return "success"
    if any(checks[k] is False for k in keys):
        return "failure"
    return None


def shelf_verdict(ctx, *, receipt=None, effect=None, review_bytes=None):
    """Return the shelve_bowl branch of a verify_effect handler, with no I/O.

    Supply the original deliver() envelope and the *trusted* ShelfBowlEffect
    ToolResult plus its review_resource_id bytes from independent storage.
    Never source these from tool arguments, observation claims or action results.
    Missing or differently named cross-system identities stay unresolved.
    """
    def uncertain(reason):
        return dict(status="ok", conclusion="uncertain", evidence=[], reason=reason)

    try:
        if ctx.skill != "verify_effect" or not shelf_control_returned(ctx, receipt):
            return uncertain("matching_control_return_required")
        obs = _latest_frame(ctx)
        if obs is None:
            return uncertain("fresh_post_action_observation_required")
        if effect is None or review_bytes is None:
            return uncertain("independent_shelf_review_required")
        verdict = _independent_checks(ctx, obs, effect, review_bytes)
        if verdict:
            return dict(status="ok", conclusion=verdict, evidence=[obs["observation_id"]],
                        reason="independent_fixed_view_shelf_review")
        return uncertain("inconclusive_or_unlinked_shelf_review")
    except (ValueError, AttributeError, TypeError, KeyError, IndexError, OverflowError):
        return uncertain("invalid_shelf_evidence")
