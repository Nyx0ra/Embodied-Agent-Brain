"""Receive-side adapters for the reviewed 619 Web and Unix skill handlers.

Apply both adapters at the existing service entry points under the service
owner's authorization. They do not govern separate controllers or other
listeners. Importing this module never starts a service or opens a socket.
"""
from contextlib import suppress
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
import socket
from struct import Struct
from subprocess import CalledProcessError, TimeoutExpired
import sys
from time import monotonic_ns, time_ns
from types import SimpleNamespace


_PROC = Path("/proc")
_UCRED = Struct("iII")
_STOP_PAGE_PATHS = frozenset({"/", "/classic", "/fixed-stop", "/web/controls.js", "/web/app.js",
                             "/web/style.css", "/web/controls.css"})
_ACTION = ContextVar("fixed_admitted_action", default=None)


def _fail_closed(guard, reason):
    # A bookkeeping error must neither hide an original error nor delay a stop response.
    with suppress(BaseException):
        guard.fail_closed(reason)


def fixed_web(app, guard):
    """Keep the emergency-stop pages and authenticated stop route at the app root."""
    async def restricted(scope, receive, send):
        kind = scope.get("type")
        if kind == "lifespan":
            await app(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if kind != "http":
            raise RuntimeError("fixed_web_scope_unsupported")
        method, path = scope.get("method"), scope.get("path")
        raw = scope.get("raw_path")
        stop = (method, path) == ("POST", "/stop")
        page = (method == "GET" and isinstance(path, str) and path in _STOP_PAGE_PATHS
                and scope.get("query_string", b"") == b"")
        if (not (stop or page) or scope.get("root_path", "") != "" or type(raw) is not bytes
                or raw != path.encode("ascii")):
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return

        async def stop_response(message):
            if message["type"] == "http.response.start" and 200 <= message["status"] < 300:
                # Do not give a rejected/unauthenticated request authority over the guard.
                _fail_closed(guard, "emergency_stop")
            await send(message)

        await app(scope, receive, stop_response if stop else send)

    return restricted


def guarded_session(session_cls, guard):
    """Latch at the original halt entry point, even without an HTTP response."""
    class GuardedSession(session_cls):
        def halt(self, *args, **kwargs):
            _fail_closed(guard, "emergency_stop")
            try:
                return super().halt(*args, **kwargs)
            finally:
                # Preserve the native immediate latch even if the disk is
                # unavailable. Do not acknowledge software stop before the
                # other process can observe the same one-way fence.
                if getattr(guard, "managed", None) is not None:
                    guard.managed.stop_driver()

    return GuardedSession


def guarded_actions(actions_cls, guard):
    """Extend the original synchronous skill path with carried-object checks."""
    class GuardedActions(actions_cls):
        _fixed_grasp = None

        def release_for_navigation(self, heartbeat):
            raise PermissionError("fixed_navigation_excluded")

        def run(self, req, heartbeat, *, web=None):
            frame = getattr(req, "frame", None)
            if (web is not None or req.action not in ("grasp", "place") or req.hand not in ("left", "right")
                    or type(frame) is not int or frame <= 0):
                raise PermissionError("fixed_action_route_rejected")
            if guard.accepted_request(req) is False:
                raise PermissionError("fixed_action_not_admitted")
            call = SimpleNamespace(owner=self, req=req, anchor=self._fixed_grasp,
                                   side_grip=req.action == "grasp" and getattr(req, "method", None) == "side",
                                   bridge=None, prior_carry=None, prepared=None, grasp=None)
            self._fixed_grasp = None  # An authorized new attempt consumes any previous anchor.
            context = _ACTION.set(call)
            try:
                result = super().run(req, heartbeat)
                if (req.action == "grasp" and call.grasp is not None and isinstance(result, dict)
                        and result.get("status") == "completed" and result.get("completed_hands") == [req.hand]
                        and self.session.identity == call.bridge and self.carries.get(req.hand) is call.grasp):
                    self._fixed_grasp = (req.hand, call.bridge, call.grasp, call.side_grip)
                return result
            finally:
                _ACTION.reset(context)

        def _fixed_call(self, req, arm):
            call = _ACTION.get()
            if call is None or call.owner is not self or call.req is not req or arm.side != req.hand:
                raise PermissionError("fixed_action_context_required")
            return call

        def _place_carry(self, call):
            hand = call.req.hand
            if call.anchor is None:
                raise ValueError("fixed_grasp_geometry_required")
            grasp_hand, bridge, geometry, side_grip = call.anchor
            if side_grip and getattr(geometry, "kind", None) != "side":
                raise ValueError("fixed_side_carry_required")
            if (hand != grasp_hand or self.session.identity != bridge or self.carries.get(hand) is not geometry
                    or (hand == "right" and self.session.history and self.session.carry is not geometry)):
                raise ValueError("fixed_grasp_geometry_changed")
            return geometry

        def prepare(self, req, arm, heartbeat, result, *, simulated=False):
            if simulated is not False:
                raise PermissionError("fixed_simulated_action_rejected")
            call = self._fixed_call(req, arm)
            if call.prepared is not None or self.session.identity is None:
                raise ValueError("fixed_action_prepare_unavailable")
            call.bridge = deepcopy(self.session.identity)
            if req.action == "place":
                carry = self._place_carry(call)
            else:
                call.prior_carry = self.carries.get(req.hand)
            prepared = super().prepare(req, arm, heartbeat, result, simulated=False)
            if self.session.identity != call.bridge:
                raise ValueError("fixed_action_bridge_changed")
            if req.action == "place" and (
                    self._place_carry(call) is not carry or prepared.carry is not carry
                    or result.get("estimated_depth") is not False or result.get("estimated_object") is not False):
                raise ValueError("fixed_place_requires_measured_geometry")
            call.prepared = prepared
            return prepared

        def perform(self, req, arm, heartbeat, prepared):
            call = self._fixed_call(req, arm)
            if call.prepared is None or prepared is not call.prepared or self.session.identity != call.bridge:
                raise ValueError("fixed_action_prepare_changed")
            if call.side_grip:
                grasp = getattr(getattr(prepared, "plan", None), "grasp", None)
                if getattr(grasp, "kind", None) != "side":
                    raise ValueError("fixed_side_plan_required")
            if req.action == "place" and self._place_carry(call) is not prepared.carry:
                raise ValueError("fixed_grasp_geometry_changed")
            if req.action == "place" and hasattr(guard, "record_place_plan"):
                guard.record_place_plan(req, prepared)

            def bridge_heartbeat():
                heartbeat()
                if self.session.identity != call.bridge:
                    raise ValueError("fixed_action_bridge_changed")

            result = super().perform(req, arm, bridge_heartbeat, prepared)
            if req.action == "grasp":
                carry = self.carries.get(req.hand)
                if call.side_grip and (carry is call.prior_carry or getattr(carry, "kind", None) != "side"):
                    raise ValueError("fixed_side_carry_required")
                if carry is not call.prior_carry and self.session.identity == call.bridge:
                    call.grasp = carry
            return result

    return GuardedActions


def peer_identity(connection):
    """Return (Linux PID, UID, process start ticks) for an already-accepted peer."""
    raw = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _UCRED.size)
    pid, uid, _ = _UCRED.unpack(raw)
    if pid <= 0:
        raise ValueError("invalid_fixed_peer_pid")
    process = _PROC / str(pid)
    row = (process / "stat").read_bytes()
    prefix, sep, state = row.rpartition(b") ")
    # The parenthesized comm can contain whitespace and parentheses. Start
    # ticks are field 22, index 19 after field 3 (the process state).
    fields = state.split()
    if (not sep or not prefix.startswith(f"{pid} (".encode()) or len(fields) < 20
            or fields[0] in (b"Z", b"X", b"x") or not fields[19].isdigit()
            or process.stat().st_uid != uid or int(fields[19]) <= 0):
        raise ValueError("unconfirmed_fixed_peer_process")
    return pid, uid, int(fields[19])


# Only exact, locally defined reasons may reach the operator terminal. Never
# render a request, a process identifier, a raw exception or an exception name.
_DENIAL_STAGE = {
    code: stage for stage, codes in {
        "peer": ("invalid_fixed_peer_pid", "unconfirmed_fixed_peer_process"),
        "request": ("unregistered_fixed_request", "fixed_first_write_not_started"),
        "connection": ("fixed_connection_unconfirmed", "fixed_connection_address_changed",
                       "fixed_connection_changed"),
        "receiver": ("station_receiver_not_ready", "fixed_receiver_not_installed",
                     "fixed_receiver_changed", "fixed_listener_replaced", "changed_fixed_receiver"),
        "reservation": ("fixed_guard_disconnected", "fixed_guard_approval_changed", "managed_window_changed",
                        "workstation_exclusion_required", "workstation_exclusion_changed",
                        "different_fixed_station_lease", "backup_lock_holder_changed", "no_current_keeper",
                        "keeper_not_current", "stale_keeper_observation", "station_process_changed"),
        "deadline": ("expired_frame_at_submission", "expired_state_at_submission"),
        "stop": ("fixed_guard_stopped", "fixed_window_interrupted", "bridge_exited_during_action"),
    }.items() for code in codes
}


def _denial(stage, error=None):
    with suppress(BaseException):
        wall, mono = time_ns(), monotonic_ns()
        if error is None:
            code = "no_ticket"
        elif (type(error) in (ValueError, PermissionError) and len(error.args) == 1
              and type(error.args[0]) is str and error.args[0] in _DENIAL_STAGE):
            code = error.args[0]
            stage = _DENIAL_STAGE[code]
        else:
            code = ("timeout" if isinstance(error, (TimeoutError, TimeoutExpired)) else
                    "process_error" if isinstance(error, CalledProcessError) else
                    "os_error" if isinstance(error, OSError) else "other")
        return f"fixed_admission_denied stage={stage} code={code} unix_ns={wall} monotonic_ns={mono}"


class _GuardedActions:
    denial = None

    def __init__(self, original, connection, guard):
        self.original, self.connection, self.guard = original, connection, guard

    def release_for_navigation(self, heartbeat):
        # The 28 Dec handler dispatches this before validating a normal skill.
        # It has no fixed child ticket, even when sent by the same Linux user.
        raise PermissionError("fixed_navigation_excluded")

    def run(self, req, original_heartbeat):
        try:
            peer = peer_identity(self.connection)
        except Exception as exc:
            self.denial = _denial("peer", exc)
            raise PermissionError("fixed_request_not_admitted") from None
        try:
            # A refused peer or request has no ticket. It cannot revoke another
            # connection's admission, even when begin() rejects by raising.
            ticket = self.guard.begin(peer, req, self.connection)
        except Exception as exc:
            self.denial = _denial("guard", exc)
            raise PermissionError("fixed_request_not_admitted") from None
        if ticket is None or ticket is False:
            self.denial = _denial("guard")
            raise PermissionError("fixed_request_not_admitted")

        pulse_failed = False

        def heartbeat():
            nonlocal pulse_failed
            try:
                original_heartbeat()
                if self.guard.pulse(ticket) is False:
                    raise PermissionError("fixed_request_heartbeat_rejected")
            except BaseException:
                pulse_failed = True
                _fail_closed(self.guard, "fixed_request_heartbeat_failed")
                raise

        try:
            result = self.original.run(req, heartbeat)
        except BaseException:
            if not pulse_failed:
                _fail_closed(self.guard, "fixed_request_run_failed")
            raise
        if not pulse_failed and (not isinstance(result, dict) or result.get("status") != "completed"):
            _fail_closed(self.guard, "fixed_request_incomplete")
        try:
            self.guard.finish(ticket, result)
        except BaseException:
            _fail_closed(self.guard, "fixed_request_finish_failed")
        return result


def guarded_handler(handler_cls, guard):
    """Keep the original Handler's parse, heartbeat reader, reply and cleanup."""
    class GuardedHandler(handler_cls):
        def handle(self):
            server = self.server
            # The reviewed Handle method only reads these two attributes. The
            # adapter is private per connection, even when requests overlap.
            actions = _GuardedActions(server.actions, self.connection, guard)
            self.server = SimpleNamespace(stopping=server.stopping, actions=actions)
            try:
                return super().handle()
            finally:
                self.server = server
                # The original handler has already written its unchanged reply
                # and joined its reader. A broken terminal cannot mask it.
                if actions.denial is not None:
                    with suppress(BaseException):
                        print(actions.denial, file=sys.stderr, flush=True)

    return GuardedHandler
