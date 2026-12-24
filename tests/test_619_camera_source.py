"""Exercise the same FieldCamera used in the standalone 619 bundle, without hardware."""
import json
from types import SimpleNamespace

import pytest

from scene_memory.field_camera import FieldCamera
from scene_memory.dexhand_camera import CameraError
from scene_memory.station_frame import normalize_coral_frame
from test_dexhand_camera import DEPTH, JPEG, _header, _wire, fake


def _ctx(call="observe-1"):
    return SimpleNamespace(run_id="run", task_id="02", call_id=call, target=None)


def test_one_source_and_one_action_window(tmp_path, fake):
    camera = FieldCamera(tmp_path, "C", socket_path="/offline/.camera.sock")
    view = tmp_path / "view1"
    view.mkdir()
    fake.responses = [_wire(_header(i)) for i in range(4)]
    first, image = camera.capture(_ctx(), view=view)
    assert (view / first["depth_file"]).read_bytes() == DEPTH and image == JPEG
    with pytest.raises(ValueError):
        normalize_coral_frame(image, first, stop_record_id="s", expected_session=first["session"])
    with pytest.raises(ValueError):
        camera.capture(_ctx())
    other = _ctx("observe-2")
    other.run_id = "foreign"
    with pytest.raises(ValueError):
        camera.capture(other)
    request = dict(run_id="run", task_id="02", call_id="action-1", skill="move_slot",
                   device_frame=first["frame_id"], last_frame=first["web_frame_id"],
                   image_sha256=first["sha256"])
    for key, value in (("run_id", "foreign"), ("task_id", "05"), ("image_sha256", "a"*64),
                       ("last_frame", 92), ("device_frame", 80001), ("call_id", "observe-1")):
        with pytest.raises(ValueError):
            camera.before_handback(dict(request, **{key: value}))
    assert len(fake.requests) == 2
    later, _ = camera.before_handback(request)
    assert (tmp_path / later["depth_file"]).read_bytes() == DEPTH
    with pytest.raises(ValueError):
        camera.before_handback(request)
    with pytest.raises(ValueError):
        camera.capture(_ctx("observe-3"))
    assert len(fake.requests) == 4
    lines = (tmp_path / "camera_diagnostics.jsonl").read_bytes().splitlines()
    last = json.loads(lines[-1])
    assert last["after_call_id"] == request["call_id"]
    assert "observation_call_id" not in last


def test_no_legacy_fallback_or_reread_after_failure(tmp_path, fake):
    source = FieldCamera(tmp_path, "A", socket_path="/offline/.camera.sock")
    fake.responses = [FileNotFoundError()]
    with pytest.raises(CameraError) as failed:
        source.capture(_ctx())
    assert failed.value.code == "socket_missing"
    with pytest.raises(ValueError):
        source.capture(_ctx())
    assert not list(tmp_path.glob("*.png"))
    log = (tmp_path / "camera_diagnostics.jsonl").read_bytes().splitlines()
    assert json.loads(log[-1])["code"] == "socket_missing"


def test_reject_other_stream_between_reads(tmp_path, fake):
    source = FieldCamera(tmp_path, "B", socket_path="/offline/.camera.sock")
    frames = [_header(i) for i in range(4)]
    for header in frames[2:]:
        header["meta"]["stream_epoch"] = "restarted"
    fake.responses = list(map(_wire, frames))
    source.capture(_ctx())
    with pytest.raises(CameraError) as e:
        source.capture(_ctx("observe-2"))
    assert e.value.code == "session_changed"
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_camera_address_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("G1_CAMERA_SOCKET", "/offline/.camera.sock")
    monkeypatch.delenv("CORAL_ENDPOINT", raising=False)
    monkeypatch.setenv("V5_CORAL_ENDPOINT", "tcp://legacy:5558")
    assert FieldCamera(tmp_path, "B", source="coral").address == "tcp://legacy:5558"
    monkeypatch.setenv("CORAL_ENDPOINT", "tcp://example:5558")
    assert FieldCamera(tmp_path, "A").address == "/offline/.camera.sock"
    assert FieldCamera(tmp_path, "A", source="coral").address == "tcp://example:5558"
    for args in (dict(source="unknown"), dict(endpoint="tcp://example:5558"),
                 dict(socket_path="relative"), dict(source="coral", socket_path="/offline"),
                 dict(source="coral", endpoint="tcp://user:pass@example:5558")):
        with pytest.raises(ValueError):
            FieldCamera(tmp_path, "A", **args)
