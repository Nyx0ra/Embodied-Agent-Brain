"""Read-only field camera shared by the 619 observation and two step providers.

One source per run. Neither opening a controller nor starting the owner's camera
is part of this contract. The V5 transport remains an explicit legacy choice.
"""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from .camera_diagnostics import CameraDiagnostics
from .dexhand_camera import (CameraError, capture_dexhand_frame, dexhand_pair_advanced,
                             parse_dexhand_info)


DEXHAND_SOCKET = ""
CORAL_ENDPOINT = ""


def _identity(info):
    if not isinstance(info, dict):
        raise CameraError("invalid_metadata")
    # Replay is not a live freshness check. Never compare clocks across hosts.
    return parse_dexhand_info(info, now=info.get("stamp"))


def validate_dexhand_metadata(meta):
    """Bind the projection to both unmodified DexHand service headers."""
    if not isinstance(meta, dict) or meta.get("source_kind") != "dexhand":
        raise CameraError("invalid_metadata")
    raw, base = meta.get("dexhand"), meta.get("baseline_dexhand")
    end, start = _identity(raw), _identity(base)
    if not dexhand_pair_advanced(base, raw):
        raise CameraError("frame_regression")
    age = meta.get("producer_age_s")
    if (type(age) not in (float, int) or not 0 <= age <= .25
            or meta.get("image_size") != [640, 480]
            or any(not isinstance(meta.get(k), str) or not re.fullmatch("[a-f0-9]{64}", meta[k])
                   for k in ("sha256", "depth_sha256"))
            or any(meta.get(k) for k in ("archived", "simulated", "synthetic", "preview_only", "error"))):
        raise CameraError("invalid_metadata")
    end.pop("producer_age_s")
    end.update(baseline_frame_id=start["frame_id"], baseline_timestamp_ms=start["device_timestamp_ms"],
               baseline_web_frame_id=start["web_frame_id"])
    if any(type(meta.get(k)) is not type(v) or meta[k] != v for k, v in end.items()):
        raise CameraError("invalid_metadata")


def _coral(address, *, timeout, on_event):
    from embodied_pipeline.ui.coral_observe import capture_frame
    on_event(dict(phase="opening"))
    meta, jpg = capture_frame(address, timeout=timeout)
    if (meta.get("source_kind", "coral") != "coral"
            or any(k in meta for k in ("dexhand", "baseline_dexhand", "web_frame_id"))):
        raise ValueError("unexpected_coral_source")
    return meta, jpg


def _same_stream(previous, current):
    if "dexhand" in current:
        # A second read can start from the last cached response.
        dexhand_pair_advanced(previous["dexhand"], current["baseline_dexhand"])
        return
    if any(previous[k] != current[k] for k in ("serial", "session")):
        raise ValueError("采图期间相机或会话发生变化，请重新单拍")
    if (previous["frame_id"] > current["baseline_frame_id"]
            or previous["device_timestamp_ms"] > current["baseline_timestamp_ms"]):
        raise ValueError("CORAL 帧号回退，请检查相机服务")


def observation_context(ctx):
    return dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=ctx.target["call_id"] if ctx.target else None)


class FieldCamera:
    """Retain original paired depth separately from the JPEG consumed by TopAgent."""

    def __init__(self, folder, task, *, source="dexhand", socket_path=None, endpoint=None):
        self.folder = Path(folder)
        self.log = CameraDiagnostics(folder, task=task, source=source)
        self._previous = None
        self._scope = None
        self._calls = set()
        self._handback_started = False
        if source == "dexhand":
            path = socket_path if socket_path is not None else os.environ.get("G1_CAMERA_SOCKET", DEXHAND_SOCKET)
            if endpoint is not None or not os.path.isabs(path) or "\0" in str(path):
                raise ValueError("expected absolute DexHand socket path only")
            self.address = os.fspath(path)
        else:
            self.address = (endpoint if endpoint is not None else
                            os.environ.get("CORAL_ENDPOINT", os.environ.get("V5_CORAL_ENDPOINT", CORAL_ENDPOINT)))
            uri = urlsplit(self.address)
            if (socket_path is not None or uri.scheme != "tcp" or not uri.hostname or not uri.port
                    or uri.username is not None or uri.password is not None or uri.path or uri.query or uri.fragment):
                raise ValueError("expected explicit CORAL tcp://host:port only")

    @property
    def source(self):
        return self.log.source

    def _dexhand_pair(self, on_event):
        depth = []
        meta, jpeg = capture_dexhand_frame(self.address, timeout=5, on_event=on_event, on_depth=depth.append)
        return meta, jpeg, depth

    def _read(self, *, on_event, folder=None):
        depth = []
        if self.source == "dexhand":
            meta, jpeg, depth = self._dexhand_pair(on_event)
            validate_dexhand_metadata(meta)
            if (len(depth) != 1 or len(depth[0]) != meta["dexhand"]["png"]
                    or len(jpeg) != meta["dexhand"]["jpg"] or sha256(depth[0]).hexdigest() != meta["depth_sha256"]):
                raise CameraError("invalid_image")
        else:
            meta, jpeg = _coral(self.address, timeout=5, on_event=on_event)
        if (any(k in meta for k in ("run_id", "task_id", "observation_call_id", "after_call_id", "map_version"))
                or meta.get("sha256") != sha256(jpeg).hexdigest()):
            raise ValueError("foreign_camera_response")
        if self._previous is not None:
            _same_stream(self._previous, meta)
        if depth:
            depth_name = f"depth-{self.log.attempt:03d}.png"
            with ((folder or self.folder) / depth_name).open("xb") as stream:
                stream.write(depth[0])
            meta = dict(meta, depth_file=depth_name)
        self._previous = deepcopy(meta)
        return meta, jpeg

    def capture(self, ctx, *, view=None):
        context = observation_context(ctx)
        scope = (ctx.run_id, ctx.task_id)
        if (not all(isinstance(v, str) and v.strip() for v in (*scope, ctx.call_id))
                or self._scope not in (None, scope) or ctx.call_id in self._calls
                or self._handback_started):
            raise ValueError("unexpected_observation_call")
        if view is not None and (view.parent != self.folder or view.is_symlink()
                                 or not re.fullmatch(r"view[1-9][0-9]*", view.name) or not view.is_dir()):
            raise ValueError("unexpected_view_folder")
        self._scope = scope
        self._calls.add(ctx.call_id)
        return self.log.capture(lambda **kw: self._read(folder=view, **kw), context=context)

    def before_handback(self, request):
        # An operator-confirmed placement can be seen before control returns.
        # There is no subsequent host observation ID at this instant.
        prev = self._previous
        if (self.log.task != "C" or self.source != "dexhand" or not prev
                or self._handback_started or not isinstance(request, dict)
                or (request.get("run_id"), request.get("task_id")) != self._scope
                or not isinstance(request.get("call_id"), str) or not request["call_id"].strip()
                or request["call_id"] in self._calls or request.get("skill") != "move_slot"
                or request.get("image_sha256") != prev["sha256"]
                or request.get("last_frame") != prev["web_frame_id"]
                or request.get("device_frame") != prev["frame_id"]):
            raise ValueError("unexpected_before_handback")
        self._handback_started = True
        context = dict(run_id=request["run_id"], task_id=request["task_id"], after_call_id=request["call_id"])
        return self.log.capture(self._read, context=context)
