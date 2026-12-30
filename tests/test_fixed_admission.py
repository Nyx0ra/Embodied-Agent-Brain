"""Exercise the admission wrappers with in-memory ASGI and accepted-connection objects."""
import struct
from types import SimpleNamespace

import pytest

from scripts.field619 import fixed_admission


def immediately(coroutine):
    """In-memory ASGI calls may await only coroutines that never suspend."""
    try:
        try:
            coroutine.send(None)
        except StopIteration as done:
            return done.value
        pytest.fail("in-memory ASGI call unexpectedly suspended")
    finally:
        coroutine.close()


class Guard:
    def __init__(self):
        self.events = []
        self.ticket = object()

    def begin(self, peer, req, connection):
        self.events.append(("begin", peer, req, connection))
        if peer[0] == 19:
            raise PermissionError("competing process")
        return self.ticket

    def pulse(self, ticket):
        self.events.append(("pulse", ticket))

    def finish(self, ticket, result):
        self.events.append(("finish", ticket, result))

    def fail_closed(self, reason):
        self.events.append(("closed", reason))


@pytest.mark.parametrize("method,path,raw,query,passed", [
    ("GET", "/", b"/", b"", True),
    ("GET", "/fixed-stop", b"/fixed-stop", b"", True),
    ("POST", "/fixed-stop", b"/fixed-stop", b"", False),
    ("GET", "/fixed-stop", b"/fixed-stop", b"x=1", False),
    ("GET", "/classic", b"/classic", b"", True),
    ("GET", "/web/controls.js", b"/web/controls.js", b"", True),
    ("GET", "/web/app.js", b"/web/app.js", b"", True),
    ("GET", "/web/style.css", b"/web/style.css", b"", True),
    ("GET", "/web/controls.css", b"/web/controls.css", b"", True),
    ("GET", "/classic", b"/classic", b"foo=1", False),
    ("GET", "/classic", b"/%63lassic", b"", False),
    ("GET", "/web/app.js", b"/web/%61pp.js", b"", False),
    ("GET", "/web/app.js", b"/web/app.js", b"v=1", False),
    ("GET", "/web/other.js", b"/web/other.js", b"", False),
    ("POST", "/web/app.js", b"/web/app.js", b"", False),
    ("GET", "/live.jpg", b"/live.jpg", b"", False),
    ("GET", "/status", b"/status", b"", False),
    ("POST", "/status", b"/status", b"", False),
    ("POST", "/skills/preview", b"/skills/preview", b"", False),
    ("POST", "/skills/execute", b"/skills/execute", b"", False),
    ("POST", "/unknown", b"/unknown", b"", False),
    ("GET", "/stop", b"/stop", b"", False),
    ("POST", "/stop/", b"/stop/", b"", False),
    ("POST", "/stop", b"/st%6Fp", b"", False),
    ("POST", "/stop", None, b"", False),
    ("POST", "/stop", b"/stop", b"client=example", True),
])
def test_web_forwards_only_exact_routes(method, path, raw, query, passed):
    guard = Guard()
    scope = dict(type="http", method=method, path=path, raw_path=raw, query_string=query,
                 headers=[(b"x-test", b"upstream-auth")])
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"original"}

    async def app(current, request, respond):
        assert current is scope and request is receive
        await respond({"type": "http.response.start", "status": 200, "headers": []})
        await respond({"type": "http.response.body", "body": b"original"})

    async def send(message):
        if path == "/stop" and passed:
            assert guard.events == [("closed", "emergency_stop")]
        messages.append(message)

    immediately(fixed_admission.fixed_web(app, guard)(scope, receive, send))
    assert messages[0]["status"] == (200 if passed else 404)
    assert messages[1]["body"] == (b"original" if passed else b"")
    assert bool(guard.events) is (path == "/stop" and passed)


def test_web_keeps_auth_and_stop_even_if_latch_raises_or_response_disconnects():
    guard = Guard()
    events = guard.events

    def fail(reason):
        events.append(("closed", reason))
        raise RuntimeError("latch bookkeeping failed")

    guard.fail_closed = fail

    async def app(scope, receive, send):
        status = 200 if scope["headers"] == [(b"x-test", b"yes")] else 403 if scope["headers"] else 401
        if status == 200:
            events.append("upstream_stop")
        await send({"type": "http.response.start", "status": status, "headers": []})

    async def send(message):
        events.append(message["status"])
        if message["status"] == 200:
            raise OSError("HTTP client disconnected")

    view = fixed_admission.fixed_web(app, guard)
    scope = dict(type="http", method="POST", root_path="", path="/stop", raw_path=b"/stop", headers=[])
    immediately(view(scope, None, send))
    immediately(view(dict(scope, headers=[(b"x-test", b"invalid")]), None, send))
    assert events == [401, 403]
    with pytest.raises(OSError, match="disconnected"):
        immediately(view(dict(scope, headers=[(b"x-test", b"yes")]), None, send))
    assert events == [401, 403, "upstream_stop", ("closed", "emergency_stop"), 200]


def test_stop_page_is_scoped_and_never_polls_live_video_or_control_status():
    from scripts.field619.fixed_service import _stop_page
    paths = {}

    def get(path):
        return lambda f: paths.setdefault(path, f)

    server = SimpleNamespace(app=SimpleNamespace(get=get), HTMLResponse=str, key='test"<key>')
    _stop_page(server, SimpleNamespace(managed=SimpleNamespace(ref="window-123<test>")))
    assert list(paths) == ["/fixed-stop"]
    html = paths["/fixed-stop"]()
    assert "window-123&lt;test&gt;" in html and "test&quot;&lt;key&gt;" in html
    assert html.count("fetch(") == 1 and 'fetch("/stop"' in html and '"X-G1"' in html
    assert all(s not in html for s in ("/status", "/live.jpg", "/execute", "http://", "https://"))


@pytest.mark.parametrize("path,raw", [("/stop", b"/stop"), ("/prefix/stop", b"/prefix/stop"),
                                     ("/stop", b"/prefix/stop"), ("/prefix/stop", b"/stop")])
def test_web_blocks_non_root_http_scopes(path, raw):
    guard = Guard()
    scope = dict(type="http", method="POST", path=path, raw_path=raw, root_path="/prefix")
    messages = []

    async def app(*_):
        pytest.fail("non-root request reached the upstream")

    async def send(message):
        messages.append(message)

    immediately(fixed_admission.fixed_web(app, guard)(scope, None, send))
    assert messages[0]["status"] == 404
    assert guard.events == []


def test_web_passes_asgi_lifespan_unmodified():
    guard = Guard()
    scope = dict(type="lifespan", state={})
    messages = []

    async def receive():
        return {"type": "lifespan.startup"}

    async def send(message):
        messages.append(message)

    async def app(current, inbox, outbox):
        assert current is scope and inbox is receive and outbox is send
        assert await inbox() == {"type": "lifespan.startup"}
        await outbox({"type": "lifespan.startup.complete"})

    immediately(fixed_admission.fixed_web(app, guard)(scope, receive, send))
    assert messages == [{"type": "lifespan.startup.complete"}]
    assert guard.events == []


class FakeHandler:
    """Only the shape the checked upstream Handler uses internally."""
    def __init__(self, server, connection, req, heartbeat):
        self.server, self.connection = server, connection
        self.req, self.heartbeat = req, heartbeat

    def handle(self):
        try:
            return self.server.actions.run(self.req, self.heartbeat)
        except Exception as error:
            return {"status": "failed", "error": str(error)}


@pytest.fixture
def accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(fixed_admission, "_PROC", tmp_path)
    monkeypatch.setattr(fixed_admission.socket, "SO_PEERCRED", 17, raising=False)

    def make(pid, ticks):
        process = tmp_path / str(pid)
        process.mkdir()
        (process / "stat").write_bytes(f"{pid} (space and ) in name) S".encode() + b" 0" * 18
                                       + f" {ticks} 0\n".encode())
        uid = process.stat().st_uid

        def getsockopt(level, option, size):
            assert (level, option, size) == (fixed_admission.socket.SOL_SOCKET, 17, struct.calcsize("iII"))
            return struct.pack("iII", pid, uid, 0)

        return SimpleNamespace(getsockopt=getsockopt), (pid, uid, ticks)

    return make


def test_handler_keeps_original_request_and_heartbeat_and_isolates_a_competitor(accepted):
    guard = Guard()
    owner, peer = accepted(18, 456)
    other, second_peer = accepted(19, 789)
    result = {"status": "completed", "original": True}
    req, competing = object(), object()
    cls = fixed_admission.guarded_handler(FakeHandler, guard)

    def original(request, heartbeat):
        assert request is req
        assert server.actions is actions and server.stopping is stopping
        assert second.handle() == {"status": "failed", "error": "fixed_request_not_admitted"}
        heartbeat()
        return result

    actions = SimpleNamespace(run=original)
    stopping = object()
    server = SimpleNamespace(actions=actions, stopping=stopping)
    first = cls(server, owner, req, lambda: guard.events.append("original_beat"))
    second = cls(server, other, competing, lambda: None)
    assert fixed_admission.peer_identity(owner) == peer
    assert first.handle() is result
    assert first.server is second.server is server
    assert guard.events == [("begin", peer, req, owner), ("begin", second_peer, competing, other), "original_beat",
                            ("pulse", guard.ticket), ("finish", guard.ticket, result)]
    assert guard.events[-1][-1] is result


def test_unknown_peer_or_failed_begin_cannot_fail_closed(accepted, capsys):
    guard = Guard()
    connection, _ = accepted(21, 534)
    (fixed_admission._PROC / "21" / "stat").write_bytes(b"21 (truncated) S 0")
    handler = fixed_admission.guarded_handler(FakeHandler, guard)
    server = SimpleNamespace(actions=SimpleNamespace(run=lambda *_: pytest.fail("not admitted")), stopping=object())
    assert handler(server, connection, object(), lambda: None).handle()["status"] == "failed"
    assert guard.events == []
    assert capsys.readouterr().err.startswith(
        "fixed_admission_denied stage=peer code=unconfirmed_fixed_peer_process unix_ns=")


@pytest.mark.parametrize("failure,stage,code", [
    (ValueError("unregistered_fixed_request"), "request", "unregistered_fixed_request"),
    (ValueError("fixed_connection_unconfirmed"), "connection", "fixed_connection_unconfirmed"),
    (ValueError("stale_keeper_observation"), "reservation", "stale_keeper_observation"),
    (ValueError("expired_frame_at_submission"), "deadline", "expired_frame_at_submission"),
    (ValueError("expired_state_at_submission"), "deadline", "expired_state_at_submission"),
    (ValueError("fixed_guard_stopped"), "stop", "fixed_guard_stopped"),
    (fixed_admission.TimeoutExpired(["private argument"], 1), "guard", "timeout"),
    (OSError("private path"), "guard", "os_error"),
    (ValueError("private_identifier"), "guard", "other"),
    (ValueError("fixed_connection_changed\nprivate token"), "guard", "other"),
    (None, "guard", "no_ticket"),
    (False, "guard", "no_ticket"),
])
def test_local_diagnostic_never_changes_denial_or_discloses_request(
        accepted, monkeypatch, capsys, failure, stage, code):
    guard = Guard()
    connection, _ = accepted(22, 511)

    def reject(*args):
        if isinstance(failure, Exception):
            raise failure
        return failure

    guard.begin = reject
    monkeypatch.setattr(fixed_admission, "time_ns", lambda: 101)
    monkeypatch.setattr(fixed_admission, "monotonic_ns", lambda: 77)
    server = SimpleNamespace(actions=None, stopping=object())
    handler = fixed_admission.guarded_handler(FakeHandler, guard)
    result = handler(server, connection, "private request", None).handle()
    assert result == {"status": "failed", "error": "fixed_request_not_admitted"}
    assert not guard.events
    assert capsys.readouterr() == (
        "", f"fixed_admission_denied stage={stage} code={code} unix_ns=101 monotonic_ns=77\n")


def test_diagnostic_waits_for_upstream_reply_and_ignores_terminal_failure(accepted, monkeypatch):
    events = []
    guard = Guard()
    connection, _ = accepted(19, 541)

    class Original(FakeHandler):
        def handle(self):
            result = super().handle()
            events.append("reply")
            return result

    def broken_terminal(*args, **kwargs):
        events.append("terminal")
        raise BrokenPipeError()

    monkeypatch.setattr(fixed_admission, "print", broken_terminal, raising=False)
    handler = fixed_admission.guarded_handler(Original, guard)
    server = SimpleNamespace(actions=None, stopping=object())
    assert handler(server, connection, object(), None).handle()["error"] == "fixed_request_not_admitted"
    assert events == ["reply", "terminal"]


def test_admitted_handler_does_not_time_or_print_diagnostics(accepted, monkeypatch, capsys):
    calls = []
    for name in ("time_ns", "monotonic_ns"):
        monkeypatch.setattr(fixed_admission, name, lambda: calls.append("clock"))
    connection, _ = accepted(22, 621)
    handler = fixed_admission.guarded_handler(FakeHandler, Guard())
    server = SimpleNamespace(actions=SimpleNamespace(run=lambda *_: {"status": "completed"}), stopping=object())
    assert handler(server, connection, object(), None).handle() == {"status": "completed"}
    assert calls == [] and capsys.readouterr() == ("", "")


@pytest.mark.parametrize("failure,reason,normal_return", [
    ("disconnect", "fixed_request_heartbeat_failed", True),
    ("revoked", "fixed_request_heartbeat_failed", True),
    ("run", "fixed_request_run_failed", False),
    ("rejected", "fixed_request_incomplete", True),
    ("finish", "fixed_request_finish_failed", True),
])
def test_after_admission_failures_latch_without_replacing_a_returned_result(accepted, failure, reason, normal_return):
    guard = Guard()
    owner, _ = accepted(18, 456)
    reply = {"status": "failed" if failure != "finish" else "completed", "original": True}

    def original_beat():
        if failure == "disconnect":
            raise OSError("original client disconnected")

    def pulse(ticket):
        if failure == "revoked":
            return False

    original_finish = guard.finish

    def finish(ticket, result):
        original_finish(ticket, result)
        if failure == "finish":
            raise OSError("bookkeeping failed")

    def original(request, heartbeat):
        if failure == "run":
            raise OSError("hardware call outcome unknown")
        try:
            heartbeat()
        except (OSError, PermissionError):
            # Upstream Actions.run converts a heartbeat exception to its own failure response.
            return reply
        return reply

    guard.pulse, guard.finish = pulse, finish
    cls = fixed_admission.guarded_handler(FakeHandler, guard)
    server = SimpleNamespace(actions=SimpleNamespace(run=original), stopping=object())
    actual = cls(server, owner, object(), original_beat).handle()
    assert ("closed", reason) in guard.events
    assert (("finish", guard.ticket, reply) in guard.events) is normal_return
    if failure != "run":
        assert actual is reply


def test_session_latches_before_original_halt_with_or_without_http_response():
    guard = Guard()
    original = object()

    def broken_latch(reason):
        guard.events.append(("closed", reason))
        raise RuntimeError("guard bookkeeping failed")

    guard.fail_closed = broken_latch

    class Session:
        def halt(self, *, fail=False):
            guard.events.append("original_halt")
            if fail:
                raise OSError("original halt failed before response")
            return original

    session = fixed_admission.guarded_session(Session, guard)()
    assert session.halt() is original
    with pytest.raises(OSError, match="before response"):
        session.halt(fail=True)
    assert guard.events == [("closed", "emergency_stop"), "original_halt"] * 2


class NativeActions:
    """Relevant sequencing of the pinned Actions without its real dependencies."""
    def __init__(self, session):
        self.session, self.carries = session, session.skill_carries
        self.prepared_count, self.performed_count = 0, 0
        self.change_prepare = lambda _result, _prepared: None
        self.change_perform = lambda: None

    def run(self, req, heartbeat):
        result = {"status": "failed", "completed_hands": [], "original": True}
        self.last_reply = result
        try:
            arm = SimpleNamespace(side=req.hand)
            prepared = self.prepare(req, arm, heartbeat, result)
            self.perform(req, arm, heartbeat, prepared)
            result.update(status="completed", completed_hands=[req.hand])
        except (ValueError, PermissionError) as error:
            result["error"] = str(error)
        return result

    def prepare(self, req, arm, heartbeat, result, *, simulated=False):
        assert simulated is False
        self.prepared_count += 1
        heartbeat()
        carry = self.carries.get(arm.side)
        if arm.side == "right" and self.session.history:
            carry = self.session.carry
        if req.action == "place":
            result.update(estimated_depth=False, estimated_object=carry is None)
        prepared = SimpleNamespace(carry=carry)
        self.change_prepare(result, prepared)
        return prepared

    def perform(self, req, arm, heartbeat, prepared):
        self.change_perform()
        heartbeat()
        self.performed_count += 1
        self.carries.pop(arm.side, None)
        if req.action == "grasp":
            self.carries[arm.side] = SimpleNamespace(geometry="measured")


@pytest.fixture
def protected_actions():
    grip = SimpleNamespace(action="grasp", hand="right", frame=1)
    put = SimpleNamespace(action="place", hand="right", frame=2)
    session = SimpleNamespace(identity=[10, 20], skill_carries={}, history=None, carry=None)
    guard = SimpleNamespace(accepted_request=lambda req: req is grip or req is put)
    cls = fixed_admission.guarded_actions(NativeActions, guard)
    return cls(session), grip, put


def test_side_never_executes_an_overhead_plan(protected_actions):
    actions, grip, put = protected_actions
    grip.method = "side"
    actions.change_prepare = lambda _, p: setattr(p, "plan", SimpleNamespace(grasp=SimpleNamespace(kind="rim")))
    result = actions.run(grip, lambda: None)
    assert result["status"] == "failed" and result["error"] == "fixed_side_plan_required"
    assert actions.performed_count == 0
    assert actions.run(put, lambda: None)["status"] == "failed"


def test_side_cannot_continue_with_unconfirmed_geometry(protected_actions):
    actions, grip, put = protected_actions
    grip.method = "side"
    actions.change_prepare = lambda _, p: setattr(p, "plan", SimpleNamespace(grasp=SimpleNamespace(kind="side")))
    result = actions.run(grip, lambda: None)
    assert result["status"] == "failed" and result["error"] == "fixed_side_carry_required"
    assert actions.run(put, lambda: None)["status"] == "failed"
    assert actions.performed_count == 1


def test_native_grasp_carry_is_passed_to_same_hand_place_without_rewriting_result(protected_actions):
    actions, grip, put = protected_actions
    beats = []
    grip_reply = actions.run(grip, lambda: beats.append("grasp"))
    assert grip_reply is actions.last_reply and grip_reply["status"] == "completed"
    original = actions.carries["right"]
    # Native right-hand history is compatible only when it refers to the same object.
    actions.session.history, actions.session.carry = ["valid"], original

    def observe(result, prepared):
        assert result["estimated_depth"] is result["estimated_object"] is False
        assert prepared.carry is original

    actions.change_prepare = observe
    put_reply = actions.run(put, lambda: beats.append("place"))
    assert put_reply is actions.last_reply and put_reply["status"] == "completed"
    assert beats == ["grasp", "grasp", "place", "place"]
    assert not actions.carries  # Native perform owns release and cleanup.


@pytest.mark.parametrize("kind", ["web", "simulation", "unadmitted", "direct_simulated_prepare"])
def test_actions_rejects_routes_that_did_not_enter_as_the_original_request(protected_actions, kind):
    actions, grip, _ = protected_actions
    with pytest.raises(PermissionError):
        if kind == "web":
            actions.run(grip, lambda: None, web={})
        elif kind == "simulation":
            grip.frame = 0
            actions.run(grip, lambda: None)
        elif kind == "unadmitted":
            actions.run(SimpleNamespace(**vars(grip)), lambda: None)
        else:
            actions.prepare(grip, SimpleNamespace(side="right"), lambda: None, {}, simulated=True)
    assert actions.prepared_count == actions.performed_count == 0


@pytest.mark.parametrize("change", ["missing_grasp", "wrong_hand", "replaced", "history", "new_bridge",
                                    "changed_inside_prepare", "history_inside_prepare", "bridge_inside_prepare",
                                    "depth", "missing_depth", "nonbool_object", "reconstructed",
                                    "bridge_during_perform"])
def test_place_stops_before_native_motion_on_missing_or_changed_geometry(protected_actions, change):
    actions, grip, put = protected_actions
    if change != "missing_grasp":
        assert actions.run(grip, lambda: None)["status"] == "completed"
    if change == "wrong_hand":
        put.hand = "left"
        actions.carries["left"] = actions.carries["right"]
    elif change == "replaced":
        actions.carries["right"] = SimpleNamespace(geometry="measured")
    elif change == "history":
        actions.session.history, actions.session.carry = ["other"], SimpleNamespace(geometry="measured")
    elif change == "new_bridge":
        actions.session.identity[1] = 21

    def change_prepare(result, prepared):
        if change == "changed_inside_prepare":
            actions.carries["right"] = SimpleNamespace(geometry="measured")
        elif change == "history_inside_prepare":
            actions.session.history, actions.session.carry = ["other"], SimpleNamespace(geometry="measured")
        elif change == "bridge_inside_prepare":
            actions.session.identity[1] = 21
        elif change == "depth":
            result["estimated_depth"] = True
        elif change == "missing_depth":
            del result["estimated_depth"]
        elif change == "nonbool_object":
            result["estimated_object"] = 0
        elif change == "reconstructed":
            prepared.carry = SimpleNamespace(geometry="measured")

    actions.change_prepare = change_prepare
    if change == "bridge_during_perform":
        actions.change_perform = lambda: actions.session.identity.__setitem__(1, 21)
    prepared_before, performed_before = actions.prepared_count, actions.performed_count
    denied = actions.run(put, lambda: None)
    assert denied is actions.last_reply and denied["status"] == "failed" and denied["error"].startswith("fixed_")
    assert actions.performed_count == performed_before
    if change in ("missing_grasp", "wrong_hand", "replaced", "history", "new_bridge"):
        assert actions.prepared_count == prepared_before
