"""Read the 619 DexHand service's latest aligned pair. Never open a camera.

The service number is the web cache key (X-Frame). Device frame numbers,
timestamps and stream_epoch come from the board. The service stamp estimates
receipt time on the workstation monotonic clock, not exposure after a stop.
"""

from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
import os
import socket
from time import monotonic, sleep


_REASONS = {
    "invalid_timeout": "取图总时限必须是有限正数",
    "invalid_socket_path": "请指定工作站本地相机套接字路径",
    "unix_socket_unavailable": "当前平台不支持 Unix 域套接字",
    "socket_missing": "未找到相机套接字，请核对工作站路径及共享服务",
    "socket_refused": "相机套接字拒绝连接，请核对共享服务状态",
    "socket_permission": "当前用户无权连接相机套接字",
    "socket_error": "与共享相机服务通信失败",
    "socket_timeout": "共享相机服务连接或收发超时",
    "truncated_response": "相机服务提前断开，回包不完整",
    "invalid_header": "相机回包头格式或图像长度异常",
    "offline": "共享服务已响应，但相机离线或没有实时帧",
    "invalid_metadata": "相机身份、时间、尺寸或彩深对齐信息异常",
    "invalid_image": "彩色 JPEG 或深度 PNG 无法完整解码或与配置不符",
    "stale_frame": "相机帧距工作站估计接收时刻已超过 250 毫秒",
    "future_frame": "相机帧接收时刻晚于当前工作站时钟",
    "session_changed": "采图期间相机设备、会话或时间基准发生变化",
    "clock_mismatch": "彩色与深度时间戳不在同一时钟域，无法核对同步",
    "frame_regression": "服务帧号、设备帧号或时间戳回退或不同步",
    "duplicate_timeout": "相机持续返回同一帧，等待更新超时",
    "timeout": "在取图总时限内未完成基准帧和后续新帧核验",
}


class CameraError(ValueError):
    """Bounded, log-safe reason. Raw socket or service errors are not echoed."""

    def __init__(self, code, *, frame=None):
        self.code = code if code in _REASONS else "socket_error"
        self.frame = frame or {}
        super().__init__(_REASONS[self.code])


def _remaining(deadline, code="timeout"):
    left = deadline - monotonic()
    if left <= 0:
        raise CameraError(code)
    return left


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise CameraError("invalid_header")
    return obj


def _finite(token):
    number = float(token)
    if not isfinite(number):
        raise CameraError("invalid_header")
    return number


def _check_lengths(info):
    if not isinstance(info, dict) or type(info.get("online")) is not bool:
        raise CameraError("invalid_header")
    if info["online"] is False:
        raise CameraError("offline")
    for key in ("jpg", "png"):
        if type(info.get(key)) is not int or not 0 < info[key] <= 2_000_000:
            raise CameraError("invalid_header")


def _read(sock, deadline):
    # A buffered readline/read may reset the timeout for every partial recv.
    # Keep the header and the two binary parts on one absolute deadline.
    buf = bytearray()

    def receive(size):
        sock.settimeout(_remaining(deadline))
        block = sock.recv(min(65536, size))
        if not block:
            raise CameraError("truncated_response")
        buf.extend(block)

    while b"\n" not in buf:
        if len(buf) >= 65536:
            raise CameraError("invalid_header")
        receive(65536 - len(buf))
    line, _, buf = buf.partition(b"\n")
    try:
        info = json.loads(line.decode("utf-8"), object_pairs_hook=_object,
                          parse_float=_finite, parse_constant=_finite)
    except (ValueError, RecursionError) as error:
        raise CameraError("invalid_header") from error
    _check_lengths(info)
    total = info["jpg"] + info["png"]
    while len(buf) < total:
        receive(total - len(buf))
    if len(buf) != total:
        raise CameraError("invalid_header")
    return info, bytes(buf[:info["jpg"]]), bytes(buf[info["jpg"]:])


def _latest(path, deadline, emit):
    if not hasattr(socket, "AF_UNIX"):
        raise CameraError("unix_socket_unavailable")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(_remaining(deadline))
            sock.connect(path)
            if emit is not None:
                emit("connected")
            sock.settimeout(_remaining(deadline))
            sock.sendall(b"latest\n")
            return _read(sock, deadline)
    except FileNotFoundError as error:
        raise CameraError("socket_missing") from error
    except ConnectionRefusedError as error:
        raise CameraError("socket_refused") from error
    except PermissionError as error:
        raise CameraError("socket_permission") from error
    except (TimeoutError, socket.timeout) as error:
        raise CameraError("socket_timeout") from error
    except OSError as error:
        raise CameraError("socket_error") from error


def _images(jpeg, depth):
    from PIL import Image

    if (not jpeg.endswith(b"\xff\xd9") or depth[24:26] != b"\x10\x00"
            or not depth.endswith(b"\x00\x00\x00\x00IEND\xae\x42\x60\x82")):
        raise CameraError("invalid_image")
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as rgb:
            if rgb.size != (640, 480) or rgb.mode != "RGB":
                raise CameraError("invalid_image")
            rgb.load()
        with Image.open(BytesIO(depth), formats=["PNG"]) as png:
            if png.size != (640, 480) or png.n_frames != 1:
                raise CameraError("invalid_image")
            png.verify()
        with Image.open(BytesIO(depth), formats=["PNG"]) as png:
            png.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise CameraError("invalid_image") from error


def _number(value):
    return (type(value) is int and 0 <= value < 2**63
            or type(value) is float and isfinite(value) and value >= 0)


def _named(value):
    return type(value) is str and 0 < len(value) <= 128 and value.isprintable() and value == value.strip()


def _check_optional(meta):
    if "host_received_utc" in meta:
        try:
            received = datetime.fromisoformat(meta["host_received_utc"].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError) as error:
            raise CameraError("invalid_metadata") from error
        if received.tzinfo is None or received.utcoffset().total_seconds() != 0:
            raise CameraError("invalid_metadata")
    if "intrinsics" in meta:
        k = meta["intrinsics"]
        if (not isinstance(k, dict) or (k.get("width"), k.get("height")) != (640, 480)
                or any(key in k and (not _number(k[key]) or not k[key]) for key in ("fx", "fy"))):
            raise CameraError("invalid_metadata")


def parse_dexhand_info(info, *, now):
    """Validate one latest response header using workstation monotonic seconds.

    For recorded input supply the receipt instant on that same clock. This
    function does not compare against the machine replaying the recording.
    """
    _check_lengths(info)
    meta = info.get("meta")
    if (not isinstance(meta, dict) or not _named(meta.get("serial_number"))
            or not _named(meta.get("stream_epoch")) or not _number(info.get("stamp")) or not _number(now)
            or type(info.get("number")) is not int or not 0 < info["number"] < 2**63
            or type(meta.get("width")) is not int or type(meta.get("height")) is not int
            or (meta.get("width"), meta.get("height")) != (640, 480)
            or not _number(meta.get("depth_units_m_per_count")) or meta["depth_units_m_per_count"] == 0
            or meta.get("aligned_to_color") is not True
            or any(row.get(k) for row in (info, meta)
                   for k in ("error", "synthetic", "simulated", "archived", "preview_only"))):
        raise CameraError("invalid_metadata")
    _check_optional(meta)
    for channel in ("color", "depth"):
        data = meta.get(channel)
        if (not isinstance(data, dict) or not _named(data.get("clock_domain"))
                or type(data.get("frame_number")) is not int or not _number(data["frame_number"])
                or not _number(data.get("timestamp_ms"))):
            raise CameraError("invalid_metadata")
    color, depth = meta["color"], meta["depth"]
    if color["clock_domain"] != depth["clock_domain"]:
        raise CameraError("clock_mismatch")
    if abs(color["timestamp_ms"] - depth["timestamp_ms"]) > 45:
        raise CameraError("invalid_metadata")
    frame = dict(serial=meta["serial_number"], session=meta["stream_epoch"],
                 frame_id=color["frame_number"], device_timestamp_ms=color["timestamp_ms"],
                 web_frame_id=info["number"], producer_age_s=now - info["stamp"])
    if frame["producer_age_s"] < 0:
        raise CameraError("future_frame", frame=frame)
    if frame["producer_age_s"] > .25:
        raise CameraError("stale_frame", frame=frame)
    return frame


def dexhand_pair_advanced(first_info, latest_info):
    """Compare two validated headers. A cached reply is retryable.

    Depth may be reused by the RGB-D synchronizer. Only advancing color
    establishes a new observation. Neither channel proves exposure after stop.
    """
    first, last = first_info["meta"], latest_info["meta"]
    if (any(first[k] != last[k] for k in ("serial_number", "stream_epoch"))
            or any(first[ch]["clock_domain"] != last[ch]["clock_domain"] for ch in ("color", "depth"))):
        raise CameraError("session_changed")
    if first_info == latest_info:
        return False
    fields = ("frame_number", "timestamp_ms")
    if (any(latest_info[k] <= first_info[k] for k in ("number", "stamp"))
            or any(last["color"][k] <= first["color"][k] for k in fields)
            or any(last["depth"][k] < first["depth"][k] for k in fields)):
        raise CameraError("frame_regression")
    return True


def capture_dexhand_frame(socket_path, *, timeout=5, on_event=None, on_depth=None):
    """Return metadata and RGB bytes, optionally delivering the matching depth PNG once."""
    started = monotonic()
    attempt = 0

    def emit(phase, **fields):
        if on_event is not None:
            on_event(dict(phase=phase, attempt=attempt, elapsed_s=monotonic() - started, **fields))

    current = {}
    try:
        if not _number(timeout) or not 0 < timeout < 2**31:
            raise CameraError("invalid_timeout")
        path = os.fspath(socket_path) if isinstance(socket_path, (str, os.PathLike)) else ""
        if not isinstance(path, str) or not path or "\0" in path or "://" in path:
            raise CameraError("invalid_socket_path")
        deadline = started + timeout
        emit("opening")
        first = None
        while True:
            attempt += 1
            current = {}
            info, jpeg, depth = _latest(os.path.expanduser(path), deadline, emit if attempt == 1 else None)
            _images(jpeg, depth)
            current = parse_dexhand_info(info, now=monotonic())
            _remaining(deadline)
            if first is None:
                first, original = current, info
                emit("baseline", **first)
            elif not dexhand_pair_advanced(original, info):
                emit("waiting", **current)
            else:
                meta = dict(current, source_kind="dexhand", baseline_frame_id=first["frame_id"],
                            baseline_timestamp_ms=first["device_timestamp_ms"],
                            baseline_web_frame_id=first["web_frame_id"], image_size=[640, 480],
                            sha256=sha256(jpeg).hexdigest(), depth_sha256=sha256(depth).hexdigest(),
                            dexhand=info, baseline_dexhand=original)
                _remaining(deadline)
                if on_depth is not None:
                    on_depth(depth)
                emit("captured", **current)
                return meta, jpeg
            sleep(min(.035, _remaining(deadline)))
            _remaining(deadline, "duplicate_timeout" if attempt > 1 else "timeout")
    except CameraError as error:
        emit("error", code=error.code, reason=str(error), **(error.frame or current))
        raise
