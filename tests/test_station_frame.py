"""Synthetic camera packets for the offline household station adapter."""

from hashlib import sha256
from io import BytesIO

from PIL import Image
import pytest

from scene_memory.station_frame import normalize_coral_frame, validate_rgb_image


def _image(encoding="JPEG", mode="RGB"):
    stream = BytesIO()
    Image.new(mode, (24, 16)).save(stream, format=encoding)
    return stream.getvalue()


RGB = _image()
META = {"session": "camera-A", "frame_id": 7, "producer_age_s": 0.25, "device_timestamp_ms": 9880.5,
        "timestamp_semantics": "host pipeline receipt; not hardware exposure synchronization"}
SCOPE = {"expected_session": "camera-A", "stop_record_id": "stop-1", "previous_frame_id": 6}
EXPOSURE = {"session": "camera-A", "frame_id": 7, "image_sha256": sha256(RGB).hexdigest(),
            "stop_record_id": "stop-1", "source_ref": "fixture/exposure-7",
            "clock_id": "fixture-clock", "stop_clock_id": "fixture-clock",
            "exposure_start_ms": 10501.5, "settled_by_ms": 10501.0, "buffer_refreshed": True}


@pytest.mark.parametrize("encoding", ["JPEG", "PNG"])
def test_only_single_decodable_rgb_matching_media_type(encoding):
    media_type = "image/" + encoding.lower()
    data = _image(encoding)
    assert validate_rgb_image(data, media_type) == (24, 16)
    for bad in (b"", b"not an image", data[:-1], b"bad" + data[-12:], _image(encoding, "L")):
        with pytest.raises(ValueError):
            validate_rgb_image(bad, media_type)
    with pytest.raises(ValueError):
        validate_rgb_image(data, "image/png" if encoding == "JPEG" else "image/jpeg")


def test_get_frame_meta_alone_never_proves_post_stop_exposure():
    meta = {**META, **EXPOSURE, "post_settled_verified": True}
    payload = normalize_coral_frame(RGB, meta, **SCOPE)
    assert payload["freshness_evidence_level"] == "host_order_and_dedup_only"
    assert payload["provider_frame_proof"] == {"frame_seq": 7, "frame_seq_scope": "camera-A",
                                               "stop_record_id": "stop-1", "post_settled_verified": False}
    assert payload["coral_meta"] == META
    assert payload["image_sha256"] == sha256(RGB).hexdigest()
    assert (payload["width"], payload["height"]) == (24, 16)


def test_frame_proof_uses_independent_exposure_clock_and_current_stop():
    payload = normalize_coral_frame(RGB, META, **SCOPE, exposure=EXPOSURE)
    assert payload["freshness_evidence_level"] == "provider_post_settled_verified"
    proof = payload["provider_frame_proof"]
    assert proof["buffer_refreshed"] is proof["post_settled_verified"] is True
    assert proof["timestamp_source"] == EXPOSURE["clock_id"]
    assert proof["captured_at"] == 10.5015 and proof["timestamp_unit"] == "s"
    assert proof["source_ref"] == EXPOSURE["source_ref"] and proof["stop_record_id"] == "stop-1"


@pytest.mark.parametrize("change", [
    {"frame_id": 6}, {"frame_id": 5}, {"frame_id": True}, {"frame_id": 7.0}, {"session": "camera-B"},
    {"device_timestamp_ms": float("nan")}, {"device_timestamp_ms": -1}, {"producer_age_s": False},
    {"producer_age_s": 0.2501}, {"producer_age_s": -1}, {"producer_age_s": float("inf")},
])
def test_rejects_stale_and_invalid_coral_meta(change):
    with pytest.raises(ValueError):
        normalize_coral_frame(RGB, {**META, **change}, **SCOPE, exposure=EXPOSURE)


@pytest.mark.parametrize("change", [
    {"previous_frame_id": -1}, {"previous_frame_id": False}, {"max_age_s": float("nan")},
    {"max_age_s": 0.20}, {"stop_record_id": " "}, {"expected_session": None},
])
def test_rejects_bad_scope_and_expired_frame(change):
    with pytest.raises(ValueError):
        normalize_coral_frame(RGB, META, **{**SCOPE, **change})


@pytest.mark.parametrize("change", [
    {"session": "camera-B"}, {"frame_id": 8}, {"frame_id": 7.0}, {"stop_record_id": "stop-2"},
    {"image_sha256": "0" * 64}, {"source_ref": ""}, {"stop_clock_id": "wall-clock"},
    {"exposure_start_ms": 10501.0}, {"exposure_start_ms": 10500.0}, {"settled_by_ms": True},
    {"buffer_refreshed": 1}, {"exposure_start_ms": float("inf")}, {"settled_by_ms": float("nan")},
])
def test_rejects_unrelated_or_inconclusive_exposure_proof(change):
    with pytest.raises(ValueError):
        normalize_coral_frame(RGB, META, **SCOPE, exposure={**EXPOSURE, **change})
