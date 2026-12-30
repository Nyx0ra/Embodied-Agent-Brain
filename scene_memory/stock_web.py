"""One fixed transfer using the original controls page's skill protocol.

The host supplies the exact RGB-D click and owns the lease, the independent
holding observation and the handback. No controller, addresses or credentials
are configured here. Only the in-memory test transport implements execution.
"""
import base64
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from html.parser import HTMLParser
import json
import re
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from core.structured_output import strict_json
from . import fixed_trial as fx
from .fixed_transfer import _deadline
from .v6_log import _require, digest


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.keys = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("name") == "g1-key":
            self.keys.append(fields.get("content"))


@dataclass(frozen=True)
class Preview:
    action: str
    call_id: str
    frame: int
    kind: str
    target_mm: tuple
    approval_ref: str
    jpeg: bytes = field(repr=False)


def _measured(info, action):
    if action == "place":
        _require(info.get("estimated_depth") is False and info.get("estimated_object") is False,
                 "stock_web_estimated_place")


def _preview_error(raw):
    """Keep useful upstream distinctions without echoing request data or credentials."""
    try:
        detail = strict_json(raw.decode())["detail"]
    except (ValueError, KeyError, TypeError):
        return "stock_web_preview_refused"
    if isinstance(detail, str):
        for prefix, code in (("画面已更新", "frame_evicted"), ("相机", "camera_unavailable"),
                             ("控制桥", "bridge_changed"), ("任务进行中", "busy"),
                             ("无效关节反馈", "invalid_feedback"), ("已取消", "cancelled"),
                             ("无可行", "no_path")):
            if detail.startswith(prefix):
                return "stock_web_" + code
    return "stock_web_preview_refused"


def _request(event):
    req = event["request"]
    action = req["action"]
    _require(action in ("grasp", "place") and req["hand"] == "right"
             and type(req["frame"]) is int and req["frame"] > 0
             and type(req["x"]) is int and 0 <= req["x"] < 640
             and type(req["y"]) is int and 0 <= req["y"] < 480, "stock_web_bad_selection")
    out = {k: req[k] for k in ("action", "hand", "frame", "x", "y")}
    if action == "grasp":
        _require(req["method"] == "auto", "stock_web_requires_auto")
        out["method"] = "auto"
    return out


class StockWeb:
    """One owner and two one-use tickets. Only stop may race an operator call.

    request(method, path, headers, body) returns (status, headers, bytes).
    A request must never redirect, retry, or block the concurrent heartbeat.
    """
    def __init__(self, host, transport):
        self.host = host
        self._transport = transport
        self._client = uuid4().hex
        self._approval = host.current_approval()
        _require(self._approval["hand"] == "right" and self._approval["noun"] == "bowl"
                 and self._approval["granted"] is True, "stock_web_scope")
        self._key = self._ticket = self._bridge = None
        self._last = 0
        self._lock = Lock()
        self._cancel = Event()
        self._stop = Event()
        self._step = "grasp"
        self.receipts = []

    def _active(self):
        _require(not self._cancel.is_set(), "stock_web_hold")

    def _check(self):
        self._active()
        _require(self.host.current_approval() == self._approval
                 and self.host.active_controllers() == [], "stock_web_owner_changed")

    def _open(self):
        if self._key is None:
            status, _, body = self._transport.request("GET", "/", {}, b"")
            _require(status == 200, "stock_web_page_failed")
            page = _Page()
            page.feed(body.decode())
            page.close()
            _require(len(page.keys) == 1 and re.fullmatch(r"[a-zA-Z0-9_-]{20,128}", page.keys[0] or ""),
                     "stock_web_page_key_missing")
            self._key = page.keys[0]

    def _post(self, path, data=None):
        _require(self._key is not None, "stock_web_no_session")
        headers = {"content-type": "application/json", "x-g1": self._key}
        body = b"" if data is None else json.dumps(data, allow_nan=False).encode()
        if path != "/stop":
            self._active()
        status, _, raw = self._transport.request("POST", path, headers, body)
        if path == "/skills/execute":
            # Raw execution receipts (including HTTP 200 failures) have no page or preview key.
            self.receipts.append((status, raw))
        if status == 409 and path == "/skills/preview":
            raise ValueError(_preview_error(raw))
        _require(status == 200, "stock_web_http_" + str(status))
        value = strict_json(raw.decode())
        _require(type(value) is dict, "stock_web_bad_response")
        return value

    def _status(self, idle):
        started = monotonic()
        state = self._post("/status", dict(client=self._client))
        _require(monotonic() - started < .85, "stock_web_status_timeout")
        _require(state.get("online") is True, "stock_web_camera_unavailable")
        _require(state.get("arm") is True, "stock_web_bridge_offline")
        _require(state.get("joints") is True and state.get("dfx") is True, "stock_web_invalid_feedback")
        _require(state.get("model") == "就绪", "stock_web_model_not_ready")
        _require(not state.get("resetting") and (not idle or state.get("busy") is False), "stock_web_busy")

    def prepare_preview(self):
        """Only after explicit Web authorization. Status reads the original devices."""
        try:
            self._check()
            self._open()
            self._status(True)
        except BaseException:
            self._cancel.set()
            raise

    def _heartbeat(self, finished):
        while not finished.wait(.12):
            try:
                self._status(False)
            except Exception:
                self._cancel.set()
                return

    def stop(self):
        """Independent of a blocked execute. An acknowledgement does not mean stopped."""
        self._cancel.set()
        with self._lock:
            if self._stop.is_set() or self._key is None:
                return False
            self._stop.set()
        return self._post("/stop").get("ok") is True

    def preview(self, selection_ref):
        """Use the host's actual clicked number, never a later /live.jpg number."""
        try:
            self._check()
            trial = self.host.trial
            with self._lock:
                _require(self._step in ("grasp", "place") and trial.stage == self._step + "-submit",
                         "stock_web_out_of_order")
                action, self._step = self._step, "planning"
            event = trial.pending[0]
            req = _request(event)
            bridge = fx.bridge_identity(event["window"])
            _require(action == req["action"] and req["frame"] > self._last
                     and self._bridge in (None, bridge) and event["live_click"]["web_frame_id"] == req["frame"]
                     and event["selection"]["review_ref"] == selection_ref
                     and event["request"]["call_id"] == trial.child(action)["call_id"],
                     "stock_web_changed_selection")
            self._last, self._bridge = req["frame"], bridge
            if self._key is None or self._transport.in_memory:
                self.prepare_preview()
            self._check()
            data = dict(client=self._client, request=req)
            info = self._post("/skills/preview", data)
            self._check()
            _require(info.get("real") is True and type(info.get("frame")) is int
                     and info["frame"] == req["frame"] and isinstance(info.get("token"), str)
                     and info["token"], "stock_web_unusable_ticket")
            if action == "grasp":
                _require(info.get("measured") is True and info.get("kind") in ("rim", "body", "side"),
                         "stock_web_not_measured")
            else:
                _require(info.get("kind") == "place", "stock_web_wrong_plan")
                _measured(info, action)
            prefix = "data:image/jpeg;base64,"
            _require(info["preview"].startswith(prefix) and len(info["target"]) == 3
                     and all(type(v) is int for v in info["target"]), "stock_web_bad_plan")
            jpeg = base64.b64decode(info["preview"][len(prefix):], validate=True)
            _require(jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"), "stock_web_bad_overlay")
            binding = dict(approval=self._approval, event_sha256=digest(event), selection_ref=selection_ref,
                           overlay_sha256=sha256(jpeg).hexdigest(), kind=info["kind"], target_mm=info["target"],
                           nonce=uuid4().hex)
            plan = Preview(action, event["request"]["call_id"], req["frame"], info["kind"],
                           tuple(info["target"]), digest(binding), jpeg)
            if self._transport.in_memory:
                self._ticket = (plan, binding, dict(**data, token=info["token"], confirmed=True))
                self._step = "review"
            else:
                # Never retain an executable selection on a field client.
                self._step = "preview_only"
            return plan
        except BaseException:
            self._cancel.set()
            raise

    def submit(self, approval_ref, *, operator):
        """Consume once. Only an in-memory receiver has a submission path.

        For an in-memory receiver, keep the exact returned bytes separate from
        any physical evidence. No implicit success, retries, or handback.
        """
        try:
            _require(self._transport.in_memory is True, "stock_web_memory_only")
            self._check()
            with self._lock:
                _require(self._step == "review" and self._ticket, "stock_web_no_ticket")
                plan, binding, body = self._ticket
                self._step, self._ticket = "submitting", None
            _require(approval_ref == plan.approval_ref and operator == self._approval["approved_by"],
                     "stock_web_approval_mismatch")
            trial = self.host.trial
            self._status(True)
            event = trial.pending[0]
            _require(digest(event) == binding["event_sha256"] and _request(event) == body["request"],
                     "stock_web_changed_event")
            packet = self.host.before_submit(selection_ref=binding["selection_ref"], no_send=True)
            _require(packet["sent"] is False and packet["request"] == event["request"]
                     and packet["parent"] == self._approval["parent"], "stock_web_foreign_packet")
            self._active()
            _require(not trial.require_wire and not getattr(trial, "managed", None),
                     "stock_web_memory_only")
            done = Event()
            thread = Thread(target=self._heartbeat, args=(done,), daemon=True)
            thread.start()
            try:
                _deadline(trial.views[-1], event, fx.monotonic(), fx.time_ns())
                reply = self._post("/skills/execute", body)
            finally:
                done.set()
                thread.join(1)
            self._check()
            _require(not thread.is_alive() and reply.get("status") == "completed"
                     and reply.get("finished") is True and reply.get("verified") is False
                     and reply.get("completed_hands") == ["right"] and reply.get("hand") == "right"
                     and reply.get("action") == plan.action and type(reply.get("frame")) is int
                     and reply["frame"] == plan.frame and reply.get("holding_arms") is (plan.action == "grasp")
                     and "error" not in reply, "stock_web_unconfirmed_result")
            _measured(reply, plan.action)
            self._step = "place" if plan.action == "grasp" else "handoff"
            return dict(packet, web_reply=deepcopy(reply), physical_result_verified=False)
        except BaseException:
            self._cancel.set()
            raise
