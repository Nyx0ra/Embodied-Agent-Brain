"""Read-only checks for G1config's separate DexHand grasp and place entries."""

from hashlib import sha256

from core.structured_output import strict_json

from .action_evidence import _id
from .desk_placement import _number, _vector
from .dexhand_camera import CameraError, parse_dexhand_info
from .station_frame import normalize_initial_coral_frame
from .topagent_effect import _external
from .topagent_readonly import _check_capture_scope, _frame_objects
from .v6_log import _matches, _require, digest


_SCOPE = ("run_id", "task_id", "call_id", "scene_version", "observation_id")
_FRAME = ("observation_call_id", "evidence_ref", "image_sha256", "web_frame_id")
_PIXELS = ("action", "hand", "x", "y", "frame")
_METHODS = ("auto", "body", "rim", "side")
_RECEIPT_STATUSES = ("completed", "pending", "failed", "cancelled", "timeout", "unknown")
_CLOSED = dict(sent=False, execution_authorized=False, allows_motion=False,
               physical_result_verified=False)


def _arguments(request):
    keys = (*_PIXELS, "method") if request.get("action") == "grasp" else _PIXELS
    _require(set(request) == set((*_SCOPE, *keys)) and request.get("action") in ("grasp", "place")
             and request.get("hand") in ("left", "right")
             and all(type(request[k]) is int and 0 <= request[k] < limit
                     for k, limit in (("x", 640), ("y", 480)))
             and type(request["frame"]) is int and request["frame"] > 0
             and ("method" not in request or request["method"] in _METHODS), "invalid_parameters")
    return {k: request[k] for k in keys}


def _observation(scope, observation, capture, jpeg, now):
    scene = {k: scope[k] for k in ("run_id", "task_id", "scene_version")}
    _require(_matches(observation, subject="world", scene_version=scene["scene_version"],
                      observation_id=scope["observation_id"]), "foreign_observation")
    data = observation["data"]
    observation_call = observation["after_call"]
    after_action = observation["target_call_id"]
    _require(_id(observation_call) and (after_action is None or _id(after_action))
             and scope["call_id"] not in (observation_call, after_action)
             and _external(data) and _matches(data, **scene, source_kind="dexhand", synthetic=False,
                                             observation_call_id=observation_call, after_call_id=after_action)
             and isinstance(data.get("objects"), dict), "foreign_observation")
    frame = normalize_initial_coral_frame(jpeg, capture)
    _check_capture_scope(data, capture, frame)
    parse_dexhand_info(capture["dexhand"], now=now)
    return data, _frame_objects(data, data)


def _target(binding, scope, data, objects):
    _require(_matches(binding, status="ready", needs_followup=False, execution_authorized=False,
                      observation_id=scope["observation_id"], scene_version=scope["scene_version"],
                      evidence_ref=data["evidence_ref"], source_kind="dexhand",
                      source_id=data["source_id"]), "stable_target_required")
    oid = binding.get("selected_object_id")
    _require(_id(oid) and _matches(binding, candidate_ids=[oid]) and oid in objects,
             "stable_target_required")
    item = objects[oid]
    query = binding.get("query")
    _require(_matches(query, target_label=item["noun"]), "binding_target_mismatch")
    attributes = query.get("attributes", {})
    _require(isinstance(attributes, dict) and _matches(item, **attributes), "binding_target_mismatch")
    _require(item.get("visible", True) is True and item.get("occluded", False) is False
             and item.get("placement_status") != "conflict", "target_not_reviewable")
    return item


def _point(args, frame_scope, target, evidence):
    x, y = args["x"], args["y"]
    box = target.get("bbox_xyxy")
    _require(_vector(box, 4) and 0 <= box[0] < x < box[2] <= 640
             and 0 <= box[1] < y < box[3] <= 480, "point_outside_bound_region")
    proof = "point_on_object" if args["action"] == "grasp" else "clear_support"
    _require(_external(evidence) and evidence.get("source_kind") in ("visual_review", "rgbd")
             and _matches(evidence, **frame_scope, synthetic=False, image_size=[640, 480],
                          action=args["action"], object_id=target["id"], x=x, y=y, **{proof: True})
             and all(type(n) is int for n in evidence["image_size"])
             and _id(evidence.get("review_ref")), "same_frame_pixel_evidence_required")
    if args["action"] == "grasp":
        _require(not (target.get("inside") or target.get("held_by")), "target_not_available")


def _state(state, frame_scope, args, now):
    _require(_external(state) and _matches(state, **frame_scope, hand=args["hand"])
             and _id(state.get("state_ref")), "same_frame_host_state_required")
    sampled = state.get("observed_monotonic_s")
    _require(_number(sampled) and 0 <= sampled <= now and now - sampled <= .25, "host_state_not_current")
    _require(_matches(state, service_status="online"), "service_state_unconfirmed")
    _require(_matches(state, activity="idle", handoff="confirmed"), "activity_or_handoff_unconfirmed")
    if args["action"] == "grasp":
        _require(_matches(state, hand_state="empty"), "empty_hand_unconfirmed")
    else:
        _require(_matches(state, hand_state="holding") and _id(state.get("holding_ref")),
                 "held_object_unconfirmed")


def review_dexhand_pixel(request, *, observation, capture, jpeg, binding, pixel_evidence,
                         host_state, now):
    """Check a prospective action, using the current TopAgent world observation.

    Request fields are run/task/call/observation IDs, scene_version, action,
    hand, x, y, and the explicit service frame (X-Frame). Grasp also takes
    method. Supply the original capture metadata and JPEG, and the trusted
    same-observation result from TopAgent's binding query. For place, the
    binding selects the visible destination surface. The held object is a
    separate observation.

    Pixel and state evidence cite run_id, task_id, scene_version,
    observation_id, observation_call_id, evidence_ref, image_sha256, and
    web_frame_id. The pixel record includes source_kind (visual_review/rgbd),
    review_ref, synthetic=False, action, object_id, x, y, image_size=[640,480],
    and point_on_object=True (grasp) or clear_support=True (place). A box alone
    cannot establish that the object or clear support covers a pixel.

    State includes state_ref, observed_monotonic_s, service_status, activity,
    handoff, hand and hand_state. Place also requires an independent
    holding_ref. Listener data may establish service_status only. The supplied
    `now` and state sample use the producer workstation's monotonic clock.
    A saved clock value only checks the matching historical instant.
    """
    report = dict(_CLOSED, status="blocked", preview=None)
    if not isinstance(request, dict) or not all(_id(request.get(k)) for k in _SCOPE if k != "scene_version"):
        return dict(report, reason="invalid_call_scope")
    version = request.get("scene_version")
    if type(version) is not int or version < 0:
        return dict(report, reason="invalid_call_scope")
    scope = {k: request[k] for k in _SCOPE}
    report.update(scope)
    try:
        args = _arguments(request)
        data, objects = _observation(scope, observation, capture, jpeg, now)
        _require(args["frame"] == data["web_frame_id"], "web_frame_mismatch")
        target = _target(binding, scope, data, objects)
        link = {k: scope[k] for k in _SCOPE if k != "call_id"}
        link.update({k: data[k] for k in _FRAME})
        _point(args, link, target, pixel_evidence)
        _state(host_state, link, args, now)
    except CameraError as error:
        return dict(report, reason=error.code)
    except ValueError as error:
        return dict(report, reason=str(error))
    except (AttributeError, KeyError, TypeError, OverflowError):
        return dict(report, reason="invalid_evidence")
    report.update(status="preview", reason=None, preview=args, object_id=target["id"],
                  object_frame_id=data["frame_id"], **{k: data[k] for k in _FRAME},
                  coordinate_space="original_image_pixels", image_size=[640, 480],
                  pixel_source_kind=pixel_evidence["source_kind"], pixel_review_ref=pixel_evidence["review_ref"],
                  state_ref=host_state["state_ref"])
    if args["action"] == "place":
        report["holding_ref"] = host_state["holding_ref"]
    return report


def review_dexhand_receipt(preview, invocation, raw_reply):
    """Review retained G1config stdout using the caller's trusted invocation log.

    Give stdout as the original UTF-8 bytes or decoded text. The invocation
    log supplies the preview's run/task/call/observation IDs and scene_version,
    plus invocation_ref, source='g1config_agent', preview_sha256 (digest of the
    whole preview), reply_sha256 (digest of stdout), and the actual exit_code.
    G1config stdout has no host call number and does not echo the pixel or
    method. Preserve the original invocation and raw stdout outside this check.
    """
    report = dict(_CLOSED, status="blocked", reason="missing_original_reply", control_returned=None,
                  call_link_verified=False, native_completed=False, queued=None, retry_eligible=False)
    try:
        if type(raw_reply) is str:
            raw_reply = raw_reply.encode("utf-8")
        if type(raw_reply) is not bytes or not raw_reply:
            return report
        report["reply_sha256"] = sha256(raw_reply).hexdigest()
        raw = strict_json(raw_reply.decode("utf-8"))
        if not _external(raw) or raw.get("status") not in _RECEIPT_STATUSES:
            return dict(report, reason="invalid_original_reply")
        report.update(native_status=raw["status"],
                      reply_source=invocation.get("source") if isinstance(invocation, dict) else None)
        if not _matches(preview, status="preview", **_CLOSED):
            return dict(report, reason="matching_preview_required")
        scope = {k: preview[k] for k in _SCOPE}
        args = _arguments(dict(scope, **preview["preview"]))
        if (not _external(invocation)
                or not _matches(invocation, **scope, source="g1config_agent",
                                preview_sha256=digest(preview), reply_sha256=report["reply_sha256"])
                or not _id(invocation.get("invocation_ref"))):
            return dict(report, reason="unlinked_original_reply")
        report.update(scope, call_link_verified=True, invocation_ref=invocation["invocation_ref"])
        exit_code = invocation.get("exit_code")
        if (set(raw) == {"status", "queued", "reason"} and _id(raw["reason"])
                and _matches(raw, status="pending", queued=False)
                and type(exit_code) is int and exit_code == 2):
            return dict(report, status="pending", reason="bridge_start_not_queued", queued=False)
        common = dict(action=args["action"], hand=args["hand"], frame=args["frame"])
        if any(k in raw and not _matches(raw, **{k: value}) for k, value in common.items()):
            return dict(report, status="unknown", reason="native_return_parameters_mismatch")
        if (not _matches(raw, **common, status="completed", finished=True, verified=False,
                        completed_hands=[args["hand"]]) or "error" in raw or "queued" in raw
                or type(exit_code) is not int or exit_code != 0):
            return dict(report, status="unknown", reason="native_completion_unconfirmed")
        if args["action"] == "place" and any(type(raw.get(k)) is not bool for k in
                                             ("estimated_object", "estimated_depth")):
            return dict(report, status="unknown", reason="placement_geometry_unreported")
        report.update(status="needs_independent_effect", reason="physical_result_unverified",
                      native_completed=True)
        if args["action"] == "place":
            report.update(estimated_object=raw["estimated_object"], estimated_depth=raw["estimated_depth"])
        return report
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError, OverflowError):
        return dict(report, reason="invalid_receipt_evidence")
