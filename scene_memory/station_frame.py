"""Validate an existing CORAL color frame without requesting or moving hardware."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from math import isfinite


def validate_rgb_image(data: bytes, media_type: str) -> tuple[int, int]:
    """Decode one JPEG or PNG and require its content to match its declared type."""
    from PIL import Image

    if type(data) is not bytes or not data or media_type not in ("image/jpeg", "image/png"):
        raise ValueError("expected JPEG or PNG frame bytes")
    encoding = "JPEG" if media_type == "image/jpeg" else "PNG"
    # PIL's PNG verify() stops just before the final IEND checksum.
    trailer = b"\xff\xd9" if encoding == "JPEG" else b"\0\0\0\0IEND\xaeB\x60\x82"
    if not data.endswith(trailer):
        raise ValueError("incomplete camera frame or unexpected trailing data")
    try:
        # verify() checks PNG checksums but does not decode the pixels.
        with Image.open(BytesIO(data), formats=[encoding]) as image:
            if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ValueError("expected a single RGB image")
            image.verify()
        with Image.open(BytesIO(data), formats=[encoding]) as image:
            image.load()
            return image.size
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("invalid or mismatched camera frame") from error


def _named(value):
    return type(value) is str and bool(value.strip())


def _time(value):
    try:
        return type(value) in (float, int) and isfinite(value) and value >= 0
    except OverflowError:
        return False


def coral_capture_problem(meta, checksum, size):
    """Check the metadata returned by V5 capture_frame against the original JPEG."""
    if (not isinstance(meta, dict) or not all(_named(meta.get(k)) and meta[k] == meta[k].strip()
                                               for k in ("serial", "session"))
            or any(type(meta.get(k)) is not int or meta[k] < 0 for k in ("baseline_frame_id", "frame_id"))
            or not all(_time(meta.get(k)) for k in
                       ("device_timestamp_ms", "baseline_timestamp_ms", "producer_age_s"))
            or meta.get("image_size") != [640, 480] or size != (640, 480)
            or meta.get("sha256") != checksum):
        return "invalid_coral_metadata"
    if (meta["frame_id"] <= meta["baseline_frame_id"] or meta["producer_age_s"] > .25
            or meta["device_timestamp_ms"] <= meta["baseline_timestamp_ms"]):
        return "coral_frame_not_advancing"
    return None


def normalize_initial_coral_frame(rgb: bytes, meta: dict) -> dict:
    """Validate a single capture_frame return without inventing stop or camera call IDs."""
    size = validate_rgb_image(rgb, "image/jpeg")
    digest = sha256(rgb).hexdigest()
    problem = coral_capture_problem(meta, digest, size)
    if problem:
        raise ValueError(problem)
    if (any(meta.get(k) for k in ("synthetic", "simulated", "archived", "preview_only", "error"))
            or meta.get("source_kind") in ("synthetic", "simulated", "map", "manual_reference")):
        raise ValueError("not_an_initial_camera_frame")
    return dict(resource_id=f"coral:{meta['serial']}:{meta['session']}:{meta['frame_id']}",
                image_sha256=digest, session=meta["session"], frame_id=meta["frame_id"],
                device_timestamp_ms=meta["device_timestamp_ms"], exposure_verified=False,
                post_settled_verified=False)


def normalize_coral_frame(
    rgb: bytes,
    meta: dict,
    *,
    stop_record_id: str,
    expected_session: str,
    previous_frame_id: int | None = None,
    exposure: dict | None = None,
    max_age_s: float = 0.25,
) -> dict:
    """Return station payload fields for the JPEG and JSON of one get_frame_meta reply.

    The caller pins the active camera session and its last frame number, and stores
    the unchanged JPEG as the tool's sole image. The default age limit follows
    CORAL manual_console. Producer age concerns pipeline receipt only.

    Optional independent evidence must bind that image to the current stop.
    exposure_start_ms and settled_by_ms are respectively the lower and upper
    bounds *including timing uncertainty*, in one attested clock domain.
    The caller owns that source and its calibration. CORAL metadata alone
    contains no such bounds, even when the device timestamp increases.
    """
    if (not _named(stop_record_id) or not _named(expected_session)
            or type(meta) is not dict or meta.get("session") != expected_session):
        raise ValueError("missing stop or mismatched camera session")
    frame_id = meta.get("frame_id")
    if (type(frame_id) is not int or frame_id < 0
            or previous_frame_id is not None and (
                type(previous_frame_id) is not int or not 0 <= previous_frame_id < frame_id)):
        raise ValueError("invalid, repeated or regressed CORAL frame number")
    age = meta.get("producer_age_s")
    if (not _time(max_age_s) or max_age_s == 0 or not _time(age) or age > max_age_s
            or not _time(meta.get("device_timestamp_ms"))):
        raise ValueError("invalid CORAL timestamp or stale frame")
    width, height = validate_rgb_image(rgb, "image/jpeg")
    digest = sha256(rgb).hexdigest()
    proof = {"frame_seq": frame_id, "frame_seq_scope": expected_session,
             "stop_record_id": stop_record_id, "post_settled_verified": False}
    level = "host_order_and_dedup_only"
    if exposure is not None:
        if (type(exposure) is not dict or exposure.get("session") != expected_session
                or type(exposure.get("frame_id")) is not int or exposure["frame_id"] != frame_id
                or exposure.get("stop_record_id") != stop_record_id
                or exposure.get("image_sha256") != digest or not _named(exposure.get("source_ref"))):
            raise ValueError("exposure evidence does not identify the same frame and stop")
        clock = exposure.get("clock_id")
        start, settled = exposure.get("exposure_start_ms"), exposure.get("settled_by_ms")
        if (not _named(clock) or clock != exposure.get("stop_clock_id")
                or not _time(start) or not _time(settled) or start <= settled
                or exposure.get("buffer_refreshed") is not True):
            raise ValueError("exposure after settling not established on a common clock")
        proof.update(post_settled_verified=True, buffer_refreshed=True,
                     timestamp_source=clock, captured_at=start / 1000, timestamp_unit="s",
                     exposure_start_ms=start, settled_by_ms=settled, source_ref=exposure["source_ref"])
        level = "provider_post_settled_verified"
    # Only pass camera evidence to the planner. Do not merge arbitrary reply keys.
    source = {key: meta[key] for key in ("session", "frame_id", "device_timestamp_ms", "producer_age_s")}
    if _named(meta.get("timestamp_semantics")):
        source["timestamp_semantics"] = meta["timestamp_semantics"]
    return {"freshness_evidence_level": level, "provider_frame_proof": proof, "coral_meta": source,
            "image_sha256": digest, "width": width, "height": height}
