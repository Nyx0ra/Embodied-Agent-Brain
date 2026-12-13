"""Synthetic return values only. No camera client, device, or network."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scene_memory.ego_view import EgoViewSampler


SCOPE = dict(robot_id="g1", nav_request_id="n", camera_session="cam", host_epoch="h", hypothesis_id="v")
STOP = dict(scope=SCOPE, source_ref="stop-log", stop_record_id="s", received_ns=10, standstill=True)


def sampler(scope=SCOPE, stop=STOP):
    return EgoViewSampler(scope, stop, call_id="read", source_ref="camera-log")


def packet(t, value=0):
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[0, 0] = [value, 0, 200]
    return dict(images=dict(ego_view=rgb), timestamps=dict(ego_view=t))


def read(stream, frame, ns, scope=SCOPE, stop_id="s"):
    return stream.consume(frame, scope=scope, stop_record_id=stop_id, requested_ns=ns)


def test_only_first_distinct_later_g1_receipt_is_a_candidate():
    stream = sampler()
    frame = packet(15.02)
    baseline = read(stream, frame, 11)
    assert baseline["reason"] == "baseline" and "rgb" not in baseline
    baseline["baseline"]["g1_received_s"] = 999
    assert read(stream, packet(15.02, 1), 12)["reason"] == "g1_receipt_not_advanced"
    assert read(stream, frame, 13)["status"] == "uncertain"
    assert read(stream, packet(15.04), 14)["reason"] == "repeated_rgb"
    assert read(stream, packet(15.04, 2), 15)["reason"] == "g1_receipt_not_advanced"
    assert read(stream, packet(15.05, 1), 16)["reason"] == "repeated_rgb"
    # A client may reuse its array. The candidate must preserve the decoded pixels.
    frame["images"]["ego_view"][0, 0, 0] = 57
    frame["timestamps"]["ego_view"] = 15.06
    frame.update(post_settled_verified=True, exposure=dict(captured_at=99), allows_motion=True)
    outcome = read(stream, frame, 17)
    assert outcome["status"] == "candidate"
    assert not any(outcome[k] for k in ("allows_observation", "allows_motion", "physical_stop_verified",
                                       "post_settled_verified"))
    capture, png = outcome["capture"], outcome["rgb"]
    assert capture["scope"] == SCOPE and capture["stop_record_id"] == "s"
    assert capture["freshness_evidence_level"] == "host_order_and_dedup_only"
    assert capture["provider_frame_proof"]["post_settled_verified"] is False
    assert not {"exposure", "meta", "captured_at"} & capture.keys()
    assert capture["image_sha256"] == sha256(png).hexdigest() and capture["media_type"] == "image/png"
    assert capture["ego_view"]["baseline"]["g1_received_s"] == 15.02
    assert capture["ego_view"]["g1_received_s"] == 15.06
    frame["images"]["ego_view"].fill(0)
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "RGB" and image.size == (640, 480)
        assert image.getpixel((0, 0)) == (57, 0, 200)
        assert capture["ego_view"]["rgb_sha256"] == sha256(image.tobytes()).hexdigest()
    assert read(stream, packet(16, 4), 18)["reason"] == "call_closed"


@pytest.mark.parametrize("timestamp", [None, "3", True, -1., float("inf"), float("nan"), 10 ** 500])
def test_bad_receipt_time_cannot_establish_baseline_or_supply_image(timestamp):
    stream = sampler()
    assert read(stream, packet(timestamp), 11)["status"] == "uncertain"
    assert read(stream, packet(2), 12)["reason"] == "baseline"
    assert read(stream, packet(timestamp, 2), 13)["status"] == "uncertain"


@pytest.mark.parametrize("bad", [None, {}, b"", np.empty((480, 640)), np.empty((480, 640, 4), np.uint8),
                                 np.empty((640, 480, 3), np.uint8), np.empty((480, 640, 3), np.float32)])
def test_bad_packet_never_supplies_baseline_or_image(bad):
    stream = sampler()
    malformed = dict(images=dict(ego_view=bad), timestamps=dict(ego_view=9))
    for i, data in enumerate((None, {}, malformed), 11):
        assert read(stream, data, i)["status"] == "uncertain"
    assert read(stream, packet(1.), 14)["reason"] == "baseline"
    assert read(stream, malformed, 15)["reason"] == "invalid_ego_rgb"
    assert read(stream, packet(9., 2), 16)["status"] == "uncertain"
    assert read(stream, packet(10., 3), 17)["status"] == "candidate"


@pytest.mark.parametrize("change", [dict(standstill=1), dict(stop_record_id=" "), dict(received_ns=True),
                                    dict(received_ns=-1), dict(camera_session="other"),
                                    dict(scope=dict(SCOPE, nav_request_id="other")), dict(source_ref="camera-log")])
def test_require_same_visit_stop(change):
    with pytest.raises(ValueError):
        sampler(stop=dict(STOP, **change))


@pytest.mark.parametrize("event", ["scope", "stop", "epoch", "session", "host_time", "g1_time", "reconnect"])
def test_reset_or_session_change_permanently_retires_stop(event):
    scope = dict(SCOPE)
    stream = sampler(scope, dict(STOP, scope=scope))
    assert read(stream, packet(900), 10)["status"] == "uncertain"
    assert read(stream, packet(900), True)["status"] == "uncertain"
    assert read(stream, packet(900), 11)["reason"] == "baseline"
    assert read(stream, packet(901), 12)["reason"] == "repeated_rgb"
    if event == "scope":
        scope["camera_session"] = "reconnected"
    elif event == "epoch":
        scope["host_epoch"] = "new"
    elif event == "reconnect":
        stream.invalidate()
    frame = packet(900.5 if event == "g1_time" else 902, 1)
    if event == "session":
        frame["session"] = "other"
    result = read(stream, frame, 11 if event == "host_time" else 13, scope, "other" if event == "stop" else "s")
    assert result["status"] == "uncertain"
    assert read(stream, packet(903, 2), 14)["reason"] == "call_closed"


def test_real_table_search_entry_does_not_authorize_exposure_from_receipt(tmp_path):
    from test_table_search import setup_search, visit

    search, session = setup_search(tmp_path)
    batch = visit(search, session, seen=True)
    scope = batch["stop"]["scope"]
    stream = sampler(scope, batch["stop"])
    read(stream, packet(1.), 2, scope, "stop-1")
    candidate = read(stream, packet(2., 5), 3, scope, "stop-1")
    batch.update(capture=candidate["capture"], rgb=candidate["rgb"])
    report = search.record_visit(session, **batch)
    assert report["verdict"] == "uncertain" and report["reason_code"] == "camera"
    assert not report["checks"]["freshness_verified_post_settled"]
