"""Offline receipts for the shared camera reader and the V5 compatibility path."""

from datetime import datetime
from hashlib import sha256
import json

import pytest

from scene_memory.camera_diagnostics import CameraDiagnostics, safe_camera_error


def _records(recorder):
    return [json.loads(line) for line in recorder.path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("reason, code", [
    ("未收到相机回复，请确认 5558 服务和网络", "coral_no_reply"),
    ("相机没有新鲜帧", "coral_no_fresh_frame"),
    ("等待更新的相机帧超时", "coral_next_frame_timeout"),
    ("相机持续返回重复帧", "coral_duplicate_frame"),
])
def test_preserves_v5_timeout_detail_without_address_or_retry(tmp_path, reason, code):
    recorder = CameraDiagnostics(tmp_path, source="coral", task="A")
    error = TimeoutError(f"CORAL tcp://camera.invalid:5558 取图超时，{reason}")

    def timeout(*, on_event):
        assert [r["phase"] for r in _records(recorder)] == ["started"]
        raise error

    with pytest.raises(TimeoutError) as caught:
        recorder.capture(timeout, context={"run_id": "run-1", "task_id": "05",
                                          "observation_call_id": "task-1.c0001"})
    assert caught.value is error
    start, end = _records(recorder)
    assert start["attempt"] == end["attempt"] == 1
    assert end["phase"] == "failed" and end["error_type"] == "TimeoutError"
    assert (end["task"], end["source"], end["task_id"]) == ("A", "coral", "05")
    assert end["run_id"] == "run-1" and end["observation_call_id"] == "task-1.c0001"
    assert (end["reason"], end["code"]) == (reason, code)
    assert "camera.invalid" not in str(end)
    assert end["elapsed_ms"] >= start["elapsed_ms"] >= 0
    assert datetime.fromisoformat(end["utc"]).utcoffset().total_seconds() == 0


@pytest.mark.parametrize("error, code", [
    (TimeoutError("sensitive-data"), "capture_timeout"),
    (ValueError("CORAL 相机服务报错：sensitive-data"), "coral_server_error"),
    (ValueError("CORAL 连接失败 sensitive-data"), "coral_connection"),
    (ValueError("CORAL get_frame_meta 应返回四段数据"), "coral_protocol"),
    (RuntimeError("sensitive-data"), "capture_error"),
])
def test_arbitrary_error_text_not_recorded_or_inferred(error, code):
    result = safe_camera_error(error, source="coral")
    assert result["code"] == code and "sensitive-data" not in str(result)


def test_driver_progress_and_two_captures_are_correlated_and_bounded(tmp_path):
    recorder = CameraDiagnostics(tmp_path, source="dexhand", task="B")
    jpeg = b"opaque-test-data"
    meta = dict(serial="device123", session="stream-1", frame_id=23, baseline_frame_id=22,
                web_frame_id=57242, baseline_web_frame_id=57120, sha256=sha256(jpeg).hexdigest(),
                device_timestamp_ms=41.2, baseline_timestamp_ms=8, producer_age_s=0.05,
                dexhand={"key": "sensitive-data"}, payload=jpeg)

    def reader(*, on_event):
        on_event(dict(phase="opening", source="coral", task="C", token="sensitive-data"))
        on_event(dict(phase="baseline", web_frame_id=57120, frame_id=22, serial="device123",
                      producer_age_s=float("nan"), bytes=jpeg, response="sensitive-data"))
        on_event(dict(phase="waiting", producer_age_s=0.04, attempt=99, seq=105))
        on_event(dict(phase="captured", frame_id=0))
        return meta, jpeg

    for index in range(2):
        original, rgb = recorder.capture(reader, context={
            "observation_call_id": f"obs-{index}", "api_key": "sensitive-data",
            "after_call_id": "act.1" if index else None, "run_id": "sk-sensitive-data",
        })
        assert original is meta and rgb is jpeg
    rows = _records(recorder)
    assert [r["seq"] for r in rows] == list(range(1, 11))
    assert [r["attempt"] for r in rows] == [1] * 5 + [2] * 5
    assert [r["phase"] for r in rows] == ["started", "opening", "baseline", "waiting", "captured"] * 2
    assert all(r["source"] == "dexhand" and r["task"] == "B" for r in rows)
    assert rows[2]["frame_id"] == 22 and "producer_age_s" not in rows[2]
    assert rows[4]["observation_call_id"] == "obs-0" and "after_call_id" not in rows[4]
    assert rows[9]["after_call_id"] == "act.1"
    for key in set(meta) - {"dexhand", "payload"}:
        assert rows[9][key] == meta[key]
    assert "sensitive-data" not in str(rows) and "opaque-test-data" not in str(rows)


def test_dexhand_failure_retains_last_progress_and_safe_error_code(tmp_path):
    from scene_memory.dexhand_camera import CameraError

    recorder = CameraDiagnostics(tmp_path, source="dexhand", task="C")
    fault = CameraError("session_changed")
    fault.args = ("sensitive-data",)

    def reader(*, on_event):
        on_event({"phase": "baseline", "frame_id": 7, "session": "epoch-A"})
        on_event({"phase": "error", "reason": "sensitive-data", "frame_id": 1,
                  "session": "epoch-B", "producer_age_s": 0.08})
        raise fault

    with pytest.raises(CameraError) as caught:
        recorder.capture(reader)
    assert caught.value is fault
    _, baseline, end = _records(recorder)
    assert baseline["frame_id"] == 7 and baseline["session"] == "epoch-A"
    assert end["phase"] == "failed" and end["code"] == "session_changed"
    assert (end["session"], end["frame_id"], end["producer_age_s"]) == ("epoch-B", 1, 0.08)
    assert end["reason"] == str(CameraError("session_changed"))
    assert "sensitive-data" not in str(end)


def test_never_overwrites_a_previous_run_or_reads_when_log_cannot_open(tmp_path):
    log = tmp_path / "camera_diagnostics.jsonl"
    log.write_text("prior\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        CameraDiagnostics(tmp_path, source="coral", task="A").capture(
            lambda **_: pytest.fail("must not call the reader"))
    assert log.read_text(encoding="utf-8") == "prior\n"


@pytest.mark.parametrize("source, task", [("unknown", "C"), ("dexhand", "unknown")])
def test_requires_exact_origin_and_task(tmp_path, source, task):
    with pytest.raises(ValueError):
        CameraDiagnostics(tmp_path, source=source, task=task)
