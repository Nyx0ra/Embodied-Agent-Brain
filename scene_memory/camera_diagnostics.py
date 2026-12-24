"""Per-run camera receipts. Never open a camera, select a fallback or retry."""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path


# V5 prefixes these messages with an endpoint. Keep the diagnostic, never the URL.
_CORAL_TIMEOUTS = {
    "未收到相机回复，请确认 5558 服务和网络": "coral_no_reply",
    "相机没有新鲜帧": "coral_no_fresh_frame",
    "等待更新的相机帧超时": "coral_next_frame_timeout",
    "相机持续返回重复帧": "coral_duplicate_frame",
}
_CORAL_INVALID = {
    "CORAL get_frame_meta 应返回四段数据": "coral_protocol",
    "采图期间相机或会话发生变化，请重新单拍": "coral_session_changed",
    "CORAL 帧号回退，请检查相机服务": "coral_frame_regression",
    "相机设备时间戳没有递增": "coral_timestamp_regression",
    "CORAL 彩色图像尺寸与 640×480 配置不符": "coral_image_size",
    "CORAL 彩色帧不是完整的 JPEG": "coral_invalid_jpeg",
    "缺少 CORAL 相机会话或设备序列号": "coral_missing_identity",
}


def safe_camera_error(exc: BaseException, *, source: str) -> dict:
    """Expose only known driver diagnostics, even if the service echoes secrets."""
    result = dict(error_type=type(exc).__name__, code="capture_error", reason="未识别的相机读取错误")
    if source == "dexhand":
        from .dexhand_camera import CameraError

        if isinstance(exc, CameraError):
            # Rebuild from the closed code list. Never forward arbitrary exception text.
            known = CameraError(exc.code)
            return dict(result, code=known.code, reason=str(known))
    if isinstance(exc, TimeoutError):
        if source == "coral":
            reason = str(exc).rpartition("取图超时，")[2]
            if reason in _CORAL_TIMEOUTS:
                return dict(result, code=_CORAL_TIMEOUTS[reason], reason=reason)
        return dict(result, code="capture_timeout", reason="相机读取超时，具体原因未知")
    if source == "coral" and isinstance(exc, ValueError):
        reason = str(exc)
        if reason in _CORAL_INVALID:
            return dict(result, code=_CORAL_INVALID[reason], reason=reason)
        if reason.startswith("CORAL 相机服务报错："):
            return dict(result, code="coral_server_error", reason="CORAL 相机服务返回错误")
        if reason.startswith("CORAL 连接失败 "):
            return dict(result, code="coral_connection", reason="CORAL 连接失败")
    if isinstance(exc, (KeyboardInterrupt, InterruptedError)):
        return dict(result, code="interrupted", reason="相机读取被打断")
    return result


def _ids(data, names):
    result = {}
    for key in names:
        value = data.get(key)
        if (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value)
                and not value.lower().startswith(("sk-", "ghp_", "github_pat_", "bearer", "password"))):
            result[key] = value
    return result


def _frame_summary(meta):
    """Allowlist small scalar fields. Raw responses and RGB-D bytes belong elsewhere."""
    result = _ids(meta, ("serial", "session"))
    for key in ("frame_id", "baseline_frame_id", "web_frame_id", "baseline_web_frame_id",
                "producer_age_s", "device_timestamp_ms", "baseline_timestamp_ms"):
        n = meta.get(key)
        if (type(n) is int and n.bit_length() <= 64) or (type(n) is float and math.isfinite(n)):
            result[key] = n
    digest = meta.get("sha256")
    if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest):
        result["sha256"] = digest
    return result


class CameraDiagnostics:
    """Use one recorder for all serial reads in a new run directory."""

    def __init__(self, folder, *, source: str, task: str):
        if source not in ("coral", "dexhand") or task not in ("A", "B", "C"):
            raise ValueError("invalid camera source or field task")
        self.path = Path(folder) / "camera_diagnostics.jsonl"
        self.source = source
        self.task = task
        self.attempt = self.seq = 0

    def capture(self, reader, *, context=None):
        """Record one attempt, returning the original pair or propagating the failure."""
        ids = _ids(context or {}, ("run_id", "task_id", "observation_call_id", "after_call_id"))
        start = time.monotonic_ns()
        # Opening before the read avoids acquiring a frame when evidence cannot be saved.
        with self.path.open("x" if self.seq == 0 else "a", encoding="utf-8", newline="\n") as log:
            self.attempt += 1

            def emit(phase, **fields):
                self.seq += 1
                record = dict(seq=self.seq, attempt=self.attempt, phase=phase,
                              source=self.source, task=self.task, **ids, **fields,
                              utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                              elapsed_ms=(time.monotonic_ns() - start) // 1_000_000)
                log.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
                log.flush()

            failed_frame = {}

            def progress(data):
                # Final status comes from the actual return or exception, not a callback.
                phase = data.get("phase")
                if phase == "error":
                    failed_frame.update(_frame_summary(data))
                elif phase in ("opening", "connected", "baseline", "waiting", "received"):
                    emit(phase, **_frame_summary(data))

            emit("started")
            try:
                meta, jpeg = reader(on_event=progress)
                summary = _frame_summary(meta)
            except (Exception, KeyboardInterrupt) as exc:
                try:
                    emit("failed", **failed_frame, **safe_camera_error(exc, source=self.source))
                except OSError as log_error:
                    raise exc from log_error
                raise
            emit("captured", **summary)
            return meta, jpeg
