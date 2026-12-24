"""Offline protocol fixtures. No service, device, or real socket is opened."""

from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from scene_memory import dexhand_camera as camera


def _image(mode, size, fmt):
    buf = BytesIO()
    Image.new(mode, size).save(buf, format=fmt)
    return buf.getvalue()


JPEG = _image("RGB", (640, 480), "JPEG")
DEPTH = _image("I;16", (640, 480), "PNG")


def _header(i=0):
    return {
        "online": True, "camera": "在线", "number": 80000 + i, "stamp": 30 + i * .03,
        "jpg": len(JPEG), "png": len(DEPTH),
        "meta": {
            "serial_number": "camera-7", "stream_epoch": "session-1",
            "width": 640, "height": 480, "aligned_to_color": True, "depth_units_m_per_count": .001,
            "host_received_utc": "2026-12-22T07:11:14.120000+00:00",
            "intrinsics": {"width": 640, "height": 480, "fx": 380.5, "fy": 380.6},
            "color": {"frame_number": 91 + i, "timestamp_ms": 3100 + i * 30, "clock_domain": "hw"},
            "depth": {"frame_number": 76 + i, "timestamp_ms": 3102 + i * 30, "clock_domain": "hw"},
        }
    }


def _wire(info, rgb=JPEG, depth=DEPTH):
    return json.dumps(info).encode() + b"\n" + rgb + depth


@pytest.fixture
def fake(monkeypatch):
    state = SimpleNamespace(clock=30.1, responses=[], requests=[], timeouts=[], delay=0.0)

    class Client:
        def __init__(self, family, kind):
            assert (family, kind) == (1, 2)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, value):
            state.timeouts.append(value)

        def connect(self, path):
            assert path == "/offline/.camera.sock"
            buf = state.responses.pop(0)
            if isinstance(buf, Exception):
                raise buf
            self.buffer = BytesIO(buf)

        def sendall(self, data):
            assert data == b"latest\n"
            state.requests.append(data)

        def recv(self, size):
            state.clock += state.delay
            return self.buffer.read(min(size, 307))

    def advance(dt):
        state.clock += dt

    monkeypatch.setattr(camera, "socket", SimpleNamespace(AF_UNIX=1, SOCK_STREAM=2, socket=Client, timeout=TimeoutError))
    monkeypatch.setattr(camera, "monotonic", lambda: state.clock)
    monkeypatch.setattr(camera, "sleep", advance)
    return state


def _capture(**kwargs):
    return camera.capture_dexhand_frame("/offline/.camera.sock", **kwargs)


def test_reuses_latest_and_preserves_device_and_web_identity(fake):
    first, last = _header(), _header(1)
    fake.responses = [_wire(first), _wire(first), _wire(last)]
    events = []
    meta, data = _capture(on_event=events.append)
    assert data == JPEG and meta["sha256"] == sha256(data).hexdigest()
    assert meta["dexhand"] == last and meta["baseline_dexhand"] == first
    assert (meta["serial"], meta["session"], meta["source_kind"]) == ("camera-7", "session-1", "dexhand")
    assert (meta["baseline_frame_id"], meta["frame_id"]) == (91, 92)
    assert (meta["baseline_web_frame_id"], meta["web_frame_id"]) == (80000, 80001)
    assert (meta["baseline_timestamp_ms"], meta["device_timestamp_ms"]) == (3100, 3130)
    assert 0 <= meta["producer_age_s"] <= .25 and meta["image_size"] == [640, 480]
    assert len(fake.requests) == 3
    assert [e["phase"] for e in events] == ["opening", "connected", "baseline", "waiting", "captured"]
    assert events[-1]["frame_id"] == 92
    assert "intrinsics" not in json.dumps(events, allow_nan=False)


def test_only_matching_final_depth_is_delivered(fake):
    out = BytesIO()
    Image.new("I;16", (640, 480), color=1080).save(out, format="PNG")
    newer = out.getvalue()
    last = dict(_header(1), png=len(newer))
    fake.responses = [_wire(_header()), _wire(last, depth=newer)]
    depths = []
    meta, _ = _capture(on_depth=depths.append)
    assert depths == [newer]
    assert meta["depth_sha256"] == sha256(newer).hexdigest()
    assert meta["dexhand"]["png"] == len(newer)


def test_offline_parser_accepts_original_monotonic_clock_without_wall_clock(fake):
    info = _header()
    del info["meta"]["intrinsics"], info["meta"]["host_received_utc"]
    fake.clock = 123456.0
    for age in (0, .25):
        fields = camera.parse_dexhand_info(info, now=info["stamp"] + age)
        assert fields["producer_age_s"] == age
        assert fields["frame_id"] == 91 and fields["web_frame_id"] == 80000


def test_replay_pair_distinguishes_a_cached_color_from_reused_depth():
    first, last = _header(), _header(1)
    assert not camera.dexhand_pair_advanced(first, _header())
    last["meta"]["depth"] = first["meta"]["depth"].copy()
    assert camera.dexhand_pair_advanced(first, last)


@pytest.mark.parametrize("info", [
    None, [], {}, {"online": False}, dict(_header(), online=1), dict(_header(), png=0),
    dict(_header(), jpg=False), dict(_header(), meta=[]), dict(_header(), meta=None),
    dict(_header(), meta={}), dict(_header(), stamp=float("nan")),
])
def test_offline_parser_rejects_malformed_input(info):
    with pytest.raises(camera.CameraError):
        camera.parse_dexhand_info(info, now=30.0)


@pytest.mark.parametrize("now", [True, -1, 29.999, 30.251, float("nan"), float("inf"), 10**500])
def test_receipt_clock_must_be_valid_and_recent(now):
    with pytest.raises(camera.CameraError):
        camera.parse_dexhand_info(_header(), now=now)


@pytest.mark.parametrize("path,value,code", [
    ("online", False, "offline"), ("stamp", 28, "stale_frame"), ("stamp", 90, "future_frame"),
    ("meta.serial_number", "other", "session_changed"), ("meta.stream_epoch", "restart", "session_changed"),
    ("meta.color.clock_domain", "another", "clock_mismatch"),
    ("meta.depth.clock_domain", "another", "clock_mismatch"),
    ("meta.intrinsics.width", 120, "invalid_metadata"), ("meta.intrinsics.fx", 0, "invalid_metadata"),
    ("meta.host_received_utc", "not a time", "invalid_metadata"),
    ("meta.color.frame_number", 88, "frame_regression"), ("number", 79999, "frame_regression"),
    ("meta.depth.frame_number", 75, "frame_regression"), ("meta.depth.timestamp_ms", 3101, "frame_regression"),
    ("meta.color.timestamp_ms", 3100, "frame_regression"),
    ("meta.aligned_to_color", False, "invalid_metadata"), ("meta.width", 320, "invalid_metadata"),
    ("meta.color.frame_number", True, "invalid_metadata"), ("meta.depth.timestamp_ms", 4000, "invalid_metadata"),
    ("meta.depth_units_m_per_count", 0, "invalid_metadata"), ("meta.stream_epoch", "", "invalid_metadata"),
    ("number", 0, "invalid_metadata"), ("stamp", float("inf"), "invalid_header"),
    ("meta.color.timestamp_ms", float("nan"), "invalid_header"), ("jpg", True, "invalid_header"),
    ("png", 50_000_000, "invalid_header"),
])
def test_bad_second_frame_is_never_promoted(fake, path, value, code):
    last = _header(1)
    node = last
    *parents, key = path.split(".")
    for part in parents:
        node = node[part]
    node[key] = value
    fake.responses = [_wire(_header()), _wire(last)]
    events, depths = [], []
    with pytest.raises(camera.CameraError) as error:
        _capture(on_event=events.append, on_depth=depths.append)
    assert error.value.code == code
    assert events[-1]["phase"] == "error" and events[-1]["code"] == code
    assert events[-1]["reason"] == str(error.value)
    assert len(fake.requests) == 2 and not depths


@pytest.mark.parametrize("raw,code", [
    (b"x" * 65537, "invalid_header"), (b"{junk}\n", "invalid_header"),
    (b'{"online":true,"online":false}\n', "invalid_header"),
    (b'{"online":false,"camera":"untrusted detail"}\n', "offline"),
    (_wire(_header())[:-1], "truncated_response"), (b"", "truncated_response"),
    (FileNotFoundError(), "socket_missing"), (ConnectionRefusedError(), "socket_refused"),
    (PermissionError(), "socket_permission"), (TimeoutError(), "socket_timeout"),
], ids=["long", "malformed", "duplicate_key", "offline", "eof", "empty", "missing", "refused", "permission", "timeout"])
def test_protocol_and_service_failures(fake, raw, code):
    fake.responses = [raw]
    with pytest.raises(camera.CameraError) as error:
        _capture()
    assert error.value.code == code and "untrusted detail" not in str(error.value)


@pytest.mark.parametrize("rgb,depth", [
    (JPEG[:-1], DEPTH), (JPEG, DEPTH[:-1]), (JPEG, _image("L", (640, 480), "PNG")),
    (_image("RGB", (320, 240), "JPEG"), DEPTH), (b"fake\xff\xd9", DEPTH),
], ids=["short_rgb", "short_depth", "eight_bit", "wrong_size", "invalid_jpeg"])
def test_broken_bytes_are_rejected_even_with_matching_declared_lengths(fake, rgb, depth):
    info = dict(_header(), jpg=len(rgb), png=len(depth))
    fake.responses = [_wire(info, rgb, depth)]
    with pytest.raises(camera.CameraError) as error:
        _capture()
    assert error.value.code == "invalid_image"


def test_overall_deadline_applies_to_every_fragment(fake):
    fake.delay = .006
    fake.responses = [_wire(_header())]
    with pytest.raises(camera.CameraError) as error:
        _capture(timeout=.02)
    assert error.value.code == "timeout"
    assert fake.timeouts[-1] < fake.timeouts[0] and fake.clock < 30.13


def test_repeated_frame_is_bounded(fake):
    fake.responses = [_wire(_header())] * 20
    with pytest.raises(camera.CameraError) as error:
        _capture(timeout=.12)
    assert error.value.code == "duplicate_timeout"
    assert 1 < len(fake.requests) < 20


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_timeout_must_be_positive_finite(fake, value):
    with pytest.raises(camera.CameraError) as error:
        _capture(timeout=value)
    assert error.value.code == "invalid_timeout" and not fake.requests
