"""Offline intake of already returned G1 cam.read() packets, one stop at a time."""
from hashlib import sha256
from io import BytesIO
import json

from .station_frame import _named, _time, validate_rgb_image


def _scope_key(scope):
    return json.dumps(scope, allow_nan=False, sort_keys=True, ensure_ascii=False)


def _review(reason, **fields):
    return dict(status="candidate" if "capture" in fields else "uncertain", reason=reason,
                freshness_evidence_level="host_order_and_dedup_only",
                post_settled_verified=False, physical_stop_verified=False,
                allows_observation=False, allows_motion=False, **fields)


class EgoViewSampler:
    """Scope a sequence of saved RGB reads to one host-issued camera call.

    The host owns the stop evidence, camera subscription identity and monotonic
    read times. On reconnect invalidate this call and require a new stop
    context. G1 receipt seconds do not identify a subscription or exposure.
    """

    def __init__(self, scope, stop, *, call_id, source_ref):
        if (not isinstance(scope, dict) or not isinstance(stop, dict)
                or not all(map(_named, (scope.get("robot_id"), scope.get("camera_session"),
                                       scope.get("nav_request_id", scope.get("request_id")),
                                       stop.get("source_ref"), stop.get("stop_record_id"), source_ref, call_id)))
                or stop["source_ref"] == source_ref or stop.get("standstill") is not True
                or type(stop.get("received_ns")) is not int or stop["received_ns"] < 0
                or _scope_key(scope) != _scope_key(stop.get("scope"))
                or any(k in stop and _scope_key(stop[k]) != _scope_key(v) for k, v in scope.items())):
            raise ValueError("missing or mismatched host stop context")
        self._scope = _scope_key(scope)
        self._stop_id = stop["stop_record_id"]
        self._call_id, self._source_ref = call_id, source_ref
        self._stop_received_ns = self._last_request = stop["received_ns"]
        self._baseline = self._latest_s = None
        self._seen = set()
        self._done = False

    def invalidate(self):
        """Host hook for reconnect, restart or motion since this stop."""
        self._done = True

    def consume(self, frame, *, scope, stop_record_id, requested_ns):
        """Return at most one lossless PNG candidate. Never open a camera or poll."""
        import numpy as np
        from PIL import Image

        if self._done:
            return _review("call_closed")
        if _scope_key(scope) != self._scope or stop_record_id != self._stop_id:
            self.invalidate()
            return _review("foreign_stop_or_session")
        if type(requested_ns) is not int or requested_ns <= self._last_request:
            if type(requested_ns) is int and requested_ns < self._last_request:
                self.invalidate()
            return _review("read_not_after_stop_or_prior_read")
        self._last_request = requested_ns
        if frame is None:
            return _review("no_frame")
        if not isinstance(frame, dict):
            return _review("invalid_packet")
        session = scope["camera_session"]
        if any(key in frame and (not _named(frame[key]) or frame[key] != session)
               for key in ("session", "camera_session")):
            self.invalidate()
            return _review("foreign_stop_or_session")
        timestamps = frame.get("timestamps")
        received = timestamps.get("ego_view") if isinstance(timestamps, dict) else None
        if not _time(received):
            return _review("invalid_g1_receipt_time")
        # Preserve the high-water mark even on a repeated image. A subsequent
        # delayed packet cannot become eligible just because it beats baseline.
        if self._latest_s is not None and received < self._latest_s:
            self.invalidate()
            return _review("g1_receipt_regressed")
        advanced = received != self._latest_s
        if self._baseline is not None:
            self._latest_s = received
        images = frame.get("images")
        image = images.get("ego_view") if isinstance(images, dict) else None
        if type(image) is not np.ndarray or image.shape != (480, 640, 3) or image.dtype != np.uint8:
            return _review("invalid_ego_rgb")
        pixels = image.tobytes()
        digest = sha256(pixels).hexdigest()
        repeated = digest in self._seen
        self._seen.add(digest)
        if self._baseline is None:
            self._latest_s = received
            self._baseline = dict(g1_received_s=received, requested_ns=requested_ns, rgb_sha256=digest)
            return _review("baseline", baseline=self._baseline.copy())
        if not advanced:
            return _review("g1_receipt_not_advanced")
        if repeated:
            return _review("repeated_rgb")
        # The original wire JPEG is not returned by cam.read(). Preserve the
        # exact decoded RGB snapshot and label its derived archive separately.
        out = BytesIO()
        Image.frombytes("RGB", (640, 480), pixels).save(out, format="PNG")
        rgb = out.getvalue()
        width, height = validate_rgb_image(rgb, "image/png")
        capture = dict(scope=json.loads(self._scope), call_id=self._call_id, source_ref=self._source_ref,
                       stop_record_id=self._stop_id, stop_received_ns=self._stop_received_ns,
                       requested_ns=requested_ns, media_type="image/png",
                       width=width, height=height, image_sha256=sha256(rgb).hexdigest(),
                       ego_view=dict(camera_session=session, baseline=self._baseline, g1_received_s=received,
                                     rgb_sha256=digest, timestamp_semantics="g1_receipt_seconds"),
                       freshness_evidence_level="host_order_and_dedup_only",
                       provider_frame_proof=dict(stop_record_id=self._stop_id, post_settled_verified=False))
        self.invalidate()
        return _review("g1_receipt_advanced", capture=capture, rgb=rgb)
