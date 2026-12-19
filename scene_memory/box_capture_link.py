"""Read-only linkage of a pending box observation to a native camera receipt."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import math

from PIL import Image

from .action_evidence import _id
from .preplan_clarification import ObservationRequest
from .station_frame import coral_capture_problem
from .v6_log import digest


# Keys echoed by the public V5 CoralSite and UnitreeObserveSite clients.
_CAMERA_KEYS = ("session_id", "hypothesis_id", "anchor_id", "command_id", "request_id",
                "robot_id", "map_version", "viewpoint_id", "capture_request_id")
_CAMERA_REPLY_KEYS = {"coral", "call_id", "resource_id", "sha256", "freshness_evidence_level", "event"}
_PREPLAN_KEYS = ("task_id", "visit_id", "round", "region_id", "map_version",
                 "observation_id", "source_digest", "targets", "execution_authorized")
_V6_KEYS = ("kind", "task_id", "call_id", "subgoal_id", "scene_version", "after_call",
            "attempt", "fields", "target", "parameters", "execution_authorized")


def _pending_scope(pending):
    if isinstance(pending, ObservationRequest):
        pending = asdict(pending)
    if isinstance(pending, dict) and "targets" in pending:
        targets = pending["targets"]
        if (pending.get("execution_authorized") is not False
                or not all(_id(pending.get(k)) for k in _PREPLAN_KEYS
                           if k not in ("round", "targets", "execution_authorized"))
                or type(pending.get("round")) is not int or pending["round"] < 1
                or not isinstance(targets, (list, tuple)) or not targets
                or not all(isinstance(t, dict) and _id(t.get("object_id"))
                           and isinstance(t.get("fields"), (list, tuple)) and t["fields"]
                           and all(_id(f) for f in t["fields"]) for t in targets)
                or not any("has_items" in t["fields"] for t in targets)):
            raise ValueError("expected an active preplan box observation")
        return {k: pending[k] for k in _PREPLAN_KEYS}

    request = pending.get("request") if isinstance(pending, dict) else None
    if (not isinstance(request, dict) or pending.get("return_missing")
            or not _id(pending.get("run_id")) or request.get("execution_authorized") is not False
            or request.get("kind") not in ("observe", "verify_effect")
            or request.get("subgoal_id") not in ("box", "stage")
            or not all(_id(request.get(k)) for k in ("task_id", "call_id"))
            or type(request.get("scene_version")) is not int or request["scene_version"] < 0
            or "after_call" not in request
            or (request["after_call"] is not None and not _id(request["after_call"]))
            or not isinstance(request.get("fields"), list) or not request["fields"]
            or not all(_id(f) for f in request["fields"])):
        raise ValueError("expected an active 03/05 V6 observation")
    return dict(run_id=pending["run_id"],
                request={k: request[k] for k in _V6_KEYS if k in request},
                **{k: pending[k] for k in ("minimum_frame_seq", "attachments") if k in pending})


def bind_capture(pending, camera_request):
    """Record the owner-side association before a read from the existing client.

    Pass a PreplanSession observation request or the V6 observation callback
    packet. Supply the camera context as issued by the owner, with a distinct
    capture_request_id for each read. Camera anchor IDs stay in their namespace.
    """
    scope = _pending_scope(pending)
    if not isinstance(camera_request, dict) or not _id(camera_request.get("capture_request_id")):
        raise ValueError("missing camera capture request")
    if _CAMERA_REPLY_KEYS.intersection(camera_request):
        raise ValueError("expected the original camera request, received a camera reply")
    if camera_request.get("mode") == "single_image_probe":
        if set(camera_request) != {"mode", "robot_id", "capture_request_id"} or not _id(
                camera_request["robot_id"]):
            raise ValueError("invalid single-image probe request")
        camera = dict(camera_request)
    else:
        if (type(camera_request.get("anchor_id")) is not int
                or not all(_id(camera_request.get(k)) for k in _CAMERA_KEYS if k != "anchor_id")):
            raise ValueError("missing native camera context")
        camera = {k: camera_request[k] for k in _CAMERA_KEYS}
        if "targets" in scope and camera["map_version"] != scope["map_version"]:
            raise ValueError("preplan and camera map versions differ")
    return dict(pending=deepcopy(scope), camera_request=camera)


def _nonnegative(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _jpeg_size(jpeg):
    if not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        return None
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            image.load()
            return image.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def coral_frame_problem(receipt, checksum, size):
    """Compare native advancing-frame metadata with an independently decoded JPEG."""
    coral = receipt.get("coral")
    problem = coral_capture_problem(coral, checksum, size)
    if problem == "invalid_coral_metadata" or receipt.get("sha256") != checksum:
        return "invalid_coral_metadata"
    serial, session, frame = (coral[k] for k in ("serial", "session", "frame_id"))
    if receipt.get("resource_id") != f"coral:{serial}:{session}:{frame}":
        return "coral_resource_mismatch"
    return problem


def check_capture(pending, receipt, jpeg, *, dispatch=None, previous_receipts=()):
    """Review an original JPEG and receipt without opening any client connection.

    Supply previously accepted camera receipts when reviewing saved captures.
    Device sequence numbers are comparable only within one serial/session and
    do not implement the V6 host's minimum_frame_seq. A candidate links the
    read to an owner request and leaves exposure, stop, box identity and contents
    unresolved. It cannot be passed to either host as an observation reply.
    """
    scope = _pending_scope(pending)
    result = dict(pending=deepcopy(scope), box_contents="unknown", exposure_verified=False,
                  execution_authorized=False)

    def review(status, reason):
        return dict(result, status=status, reason=reason)

    size = _jpeg_size(jpeg)
    if not isinstance(receipt, dict) or size is None:
        return review("invalid_capture", "missing_or_invalid_jpeg_receipt")
    checksum = sha256(jpeg).hexdigest()
    if receipt.get("sha256") != checksum:
        return review("invalid_capture", "jpeg_digest_mismatch")
    for key in ("capture_request_id", "call_id", "resource_id", "freshness_evidence_level"):
        if _id(receipt.get(key)):
            result[key] = receipt[key]
    result["sha256"] = checksum

    if dispatch is None:
        return review("preview_only", "no_owner_dispatch")
    if not isinstance(dispatch, dict) or set(dispatch) != {"pending", "camera_request"}:
        return review("invalid_capture", "invalid_owner_dispatch")
    if digest(scope) != digest(dispatch["pending"]):
        return review("foreign_capture", "pending_request_changed")
    try:
        camera = bind_capture(scope, dispatch["camera_request"])["camera_request"]
    except ValueError:
        return review("invalid_capture", "invalid_owner_dispatch")
    if not _id(receipt.get("capture_request_id")):
        return review("preview_only", "receipt_has_no_capture_request")
    if camera.get("mode") == "single_image_probe":
        if (receipt["capture_request_id"] != camera["capture_request_id"]
                or ("robot_id" in receipt and receipt["robot_id"] != camera["robot_id"])):
            return review("foreign_capture", "camera_request_mismatch")
        return review("preview_only", "camera_preview")
    keys = _CAMERA_KEYS
    if any(type(receipt.get(k)) is not type(camera[k]) or receipt[k] != camera[k] for k in keys):
        return review("foreign_capture", "camera_request_mismatch")
    if receipt.get("preview_only") is True:
        return review("preview_only", "camera_preview")
    if not {"call_id", "resource_id"} <= result.keys():
        return review("invalid_capture", "missing_native_call_or_resource")

    level = result.get("freshness_evidence_level")
    if level == "coral_advancing_frame":
        problem = coral_frame_problem(receipt, checksum, size)
        if problem and problem != "coral_frame_not_advancing":
            return review("invalid_capture", problem)
        coral = receipt["coral"]
        serial, session, frame = (coral[k] for k in ("serial", "session", "frame_id"))
        result.update(camera_serial=serial, camera_session=session, device_frame_id=frame,
                      device_timestamp_ms=coral["device_timestamp_ms"])
        if problem:
            return review("stale_capture", problem)
    elif level not in ("host_order_and_dedup_only", "provider_post_settled_verified"):
        return review("preview_only", "unsupported_camera_receipt")

    for prior in previous_receipts:
        if any(receipt[k] == prior.get(k) for k in ("capture_request_id", "call_id", "resource_id")):
            return review("stale_capture", "reused_capture_reference")
        prior_coral = prior.get("coral")
        if (level == "coral_advancing_frame" and isinstance(prior_coral, dict)
                and (serial, session) == (prior_coral.get("serial"), prior_coral.get("session"))
                and ((type(prior_coral.get("frame_id")) is int and frame <= prior_coral["frame_id"])
                     or (_nonnegative(prior_coral.get("device_timestamp_ms"))
                         and coral["device_timestamp_ms"] <= prior_coral["device_timestamp_ms"]))):
            return review("stale_capture", "older_coral_frame_in_same_session")
    return review("same_call_candidate", "camera_receipt_matches_owner_dispatch")
