"""Use the exact checked Handler and client without any kernel connection or hardware."""
import ast
from io import BytesIO
import json
from pathlib import Path
import socket
import socketserver
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.fixed_guard import FixedGuard
from scripts.field619 import fixed_admission, fixed_client, fixed_run
from test_fixed_admission import immediately
from test_fixed_client import _station_port, _inert_peer, client
from test_fixed_run import (_operator, _select, _window, installed, transfer_case, recorder, snapshot, fake)


SENDER = LISTENER = (22, 1000, 912)
OTHER = (18, 1000, 705)


@pytest.fixture
def guarded(installed):
    root, ports, sensor = installed
    journal = root / "dedicated-window"
    journal.mkdir()
    owner = SimpleNamespace(active=True, ref="controlled-outer-window", key=None)

    def reservation():
        # An independent holder is a test input, not evidence of one at 619.
        if not owner.active:
            return None
        if owner.key is None:
            owner.key = list(ports["lease"].owner)
        row = dict(lease_owner=owner.key, clock_id=run.adapter.trial.meta["clock_id"],
                   bridge_ref=fx.bridge_identity(_window("grasp")), observed_monotonic_s=sensor.clock,
                   exclusion_ref=owner.ref, exclusive_until_handback=True)
        return row

    def pair(sent, received):
        if sent is not received.source:
            raise ValueError("fixed_connection_unconfirmed")
        return 7001, 7002

    options = dict(reservation=reservation, sender=SENDER, listener=LISTENER, journal=journal, stream_pair=pair)
    guard = FixedGuard(**options)
    run = fixed_run.open_fixed_run(root, enabled=True, station_exclusion=guard, **ports)
    pending = run.request_approval()
    run.approve(pending["approval_id"], True, operator="operator-a")
    return SimpleNamespace(run=run, sensor=sensor, authority=owner, guard=guard, options=options,
                           calls=[], rejections=[], traces=[], admitted=[])


def _receiver(case, client, port):
    # Extract only the pinned Handler and Actions.run. Do not import a
    # service, construct a native session, plan motion or open any socket.
    key = "grasp/skills/service.py"
    source = fixed_client._read(Path(client.path).parent.parent, key, fixed_client.SOURCES[key])
    handler, = [v for v in ast.parse(source).body if isinstance(v, ast.ClassDef) and v.name == "Handler"]
    ns = dict(json=json, socketserver=socketserver, socket=socket, monotonic=monotonic,
              threading=SimpleNamespace(Event=Event, Thread=Thread), OPERATOR_TIMEOUT=1,
              Cancelled=RuntimeError, REQUEST=client.protocol.REQUEST)
    exec(compile(ast.Module([handler], []), key, "exec"), ns)
    key = "grasp/skills/actions.py"
    source = fixed_client._read(Path(client.path).parent.parent, key, fixed_client.SOURCES[key])
    actions, = [v for v in ast.parse(source).body if isinstance(v, ast.ClassDef) and v.name == "Actions"]
    run, = [v for v in actions.body if isinstance(v, ast.FunctionDef) and v.name == "run"]
    exec(compile(ast.Module([run], []), key, "exec"), ns)

    class Session:
        def __init__(self):
            self.identity = (41, 51)
            self.stop, self.lock, self.history = Event(), Lock(), None

        def acquire(self, **kw):
            assert self.lock.acquire(False)

        def report(self, *_):
            pass

        def halt(self):
            self.stop.set()

    class MemoryActions:
        run = ns["run"]

        def __init__(self, session):
            self.session, self.carries = session, {}
            self.arms = {"right": SimpleNamespace(side="right")}

        def prepare(self, req, arm, heartbeat, result, **kwargs):
            result["frame"] = req.frame
            if req.action == "place":
                result.update(estimated_depth=case.fault == "interpolated", estimated_object=False)
            kind = "side" if getattr(req, "method", None) == "side" else "body"
            return SimpleNamespace(carry=self.carries.get(req.hand), target=[.4, .1, 0.],
                                   plan=SimpleNamespace(grasp=SimpleNamespace(kind=kind)),
                                   steps=[("放置下降", [0.]*7, [.5]*6), ("放置松手", [0.]*7, [0.]*6),
                                          ("放置退手", [.1]*7, [0.]*6)])

        def perform(self, req, arm, heartbeat, prepared):
            case.calls.append(req.action)
            _contend(case)
            case.guard.bridge_request(LISTENER)
            with pytest.raises(ValueError, match="unregistered_fixed_request"):
                case.guard.begin(SENDER, req, None)
            heartbeat()
            if case.fault == "in_action":
                case.authority.active = False
                heartbeat()
            if req.action == "grasp":
                self.carries[req.hand] = SimpleNamespace(kind=prepared.plan.grasp.kind, bottom=[0., 0., -.06],
                    size=[.08, .08, .10], rotation=[[1,0,0],[0,1,0],[0,0,1]])
            else:
                self.carries.pop(req.hand)

    bindings = fixed_client.ReceiverBindings(case.guard, session_cls=Session, actions_cls=MemoryActions,
                                            handler_cls=ns["Handler"])
    session = bindings.Session()

    async def upstream(scope, receive, send):
        assert scope["path"] == "/stop"
        session.halt()
        raise ConnectionError("disconnected before response headers")

    web = SimpleNamespace(config=SimpleNamespace(app=bindings.web(upstream, session)))
    skills = SimpleNamespace(actions=bindings.Actions(session), stopping=Event(), server_address=client.path,
                             RequestHandlerClass=bindings.Handler)
    port._bindings, port._servers = bindings, (web, skills)
    bindings.check(case.guard, web, skills)
    return skills


def _handle(server, peer, data, source):
    cls = server.RequestHandlerClass
    handler = cls.__new__(cls)
    eof = Event()
    reads = [data, b".\n"]

    def read(n):
        if reads:
            return reads.pop(0)
        eof.wait(timeout=2)
        return b""

    handler.server = server
    handler.connection = SimpleNamespace(peer=peer, source=source, shutdown=lambda _: eof.set())
    handler.rfile, handler.wfile = SimpleNamespace(readline=read), BytesIO()
    handler.handle()
    return handler.wfile.getvalue()


def _contend(case):
    if hasattr(case, "server"):
        with pytest.raises(PermissionError, match="fixed_navigation_excluded"):
            case.server.actions.release_for_navigation(lambda: pytest.fail("unexpected heartbeat"))
    with pytest.raises(ValueError, match="ordinary_controller_excluded"):
        case.guard.ordinary_request()
    with pytest.raises(ValueError, match="unregistered_arm_client"):
        case.guard.bridge_request(OTHER)
    case.rejections.append(case.guard.phase)


def _send(case, client, monkeypatch, port, action, fault=None, *, selected=None, deliver=None):
    run, sensor, guard = case.run, case.sensor, case.guard
    inv = selected if selected is not None else _select(run, action)
    peer = _inert_peer(port, sensor, inv, client, fault)
    case.fault = fault
    if action == "grasp":
        case.server = _receiver(case, client, port)
    original = case.server
    monkeypatch.setattr(fixed_admission, "peer_identity", lambda con: con.peer)
    case.traces.append(peer.trace)
    memory_write = peer.sendall

    def intercepted(data):
        memory_write(data)
        if data == b".\n":
            return
        _contend(case)
        navigation = b'{"action":"release_for_navigation"}\n'
        assert json.loads(_handle(original, SENDER, navigation, peer))["status"] == "failed"
        assert guard.phase == "armed"
        # Wrong PID (same uid), reused PID, another pixel, home and duplicate.
        foreign = json.dumps(dict(json.loads(data), x=9)).encode() + b"\n"
        for identity, packet in ((OTHER, data), ((22, 1000, 913), data), (SENDER, foreign),
                                 (SENDER, b'{"action":"home","hand":"both"}\n')):
            assert json.loads(_handle(original, identity, packet, peer))["status"] == "failed"
            assert guard.phase == "armed"
        # Even a second connection from the *same process*, with the exact
        # expected data and generation, cannot consume the first connection.
        assert json.loads(_handle(original, SENDER, data, object()))["status"] == "failed"
        assert guard.phase == "armed"
        if fault == "late_receiver":
            sensor.clock += .25
        peer.line = _handle(original, SENDER, data, peer)
        if guard.phase == "hold":
            # A ready error line is readable without another heartbeat.
            port.select = lambda readers, *_: (readers, [], [])
        if fault == "wrong_reply":
            peer.line = json.dumps(dict(json.loads(peer.line), unexpected="changed")).encode() + b"\n"
        if guard.phase == "receipt":
            case.admitted.append(inv.call["invocation_ref"])
            assert json.loads(_handle(original, SENDER, data, peer))["status"] == "failed"

    def response(mode):
        sensor.clock = 31.19 if action == "grasp" else 32.19
        return BytesIO(peer.line)

    if fault != "no_receiver":
        peer.sendall, peer.makefile = intercepted, response
    return (deliver or run.deliver)(inv, client=client, owner=port)


def _handback(case):
    case.sensor.clock = 33.19
    trial = case.run.adapter.trial
    return case.run.handback(dict(_operator("place", True), **trial.child("place"),
                                  activity="idle", observed_monotonic_s=33.16))


def test_receiving_handler_consumes_two_exact_packets_and_keeps_the_gap_closed(
        guarded, client, monkeypatch, record_property):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    for action in ("grasp", "place"):
        assert case.guard.phase == action
        _contend(case)
        _send(case, client, monkeypatch, port, action)
        assert case.run.adapter.lease.owner and case.guard.phase == (
            "place" if action == "grasp" else "handback")
        _contend(case)
    assert case.calls == ["grasp", "place"]
    from scene_memory.v6_log import digest
    folder = case.run.adapter.trial.folder
    plan = json.loads((folder / "place-plan.json").read_bytes())
    returned = json.loads((folder / "place-receiver-return.json").read_bytes())
    assert plan["invocation_ref"] == case.admitted[1]
    assert plan["place_plan_sha256"] == digest(plan["plan"]) == returned["place_plan_sha256"]
    original = case.run._record

    def during_checkpoint(name):
        _contend(case)
        assert case.guard.phase == "handback" and case.run.adapter.lease.owner
        original(name)

    monkeypatch.setattr(case.run, "_record", during_checkpoint)
    _handback(case)
    assert case.guard.phase == "returned" and case.run.stage == "returned"
    case.guard.ordinary_request()
    report = case.run.inspect()
    assert case.admitted == [c["invocation_ref"] for c in report["children"]]
    assert report["handback_exclusion_ref"] == case.authority.ref
    assert report["control_returned"] and not report["physical_result_verified"]
    assert report["receiver_guard"] == "handback_recorded" and not report["station_exclusion_verified"]
    record_property("controlled_guard_cycle", json.dumps(dict(
        status=case.guard.phase, source="memory_only", children=report["children"], views=report["observations"],
        traces=case.traces, denied_during=case.rejections, admitted=case.admitted,
        external_sends=0, device_reads=0, real_connections=0, real_service_receipts=0,
        handler_sha256=fixed_client.SOURCES["grasp/skills/service.py"],
        actions_sha256=fixed_client.SOURCES["grasp/skills/actions.py"], physical_result_verified=False)))


@pytest.mark.parametrize("fault", ["in_action", "partial", "timeout", "late_receiver", "wrong_reply",
                                   "no_receiver", "credential_lost", "stopped", "changed", "pre_release"])
def test_held_after_uncertain_exit_interruption_or_credential_loss(guarded, client, monkeypatch, fault):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    if fault in ("credential_lost", "stopped", "changed", "pre_release"):
        _send(case, client, monkeypatch, port, "grasp")
        if fault == "credential_lost":
            case.authority.active = False
        elif fault == "stopped":
            app = port._servers[0].config.app
            with pytest.raises(ConnectionError):
                immediately(app(dict(type="http", method="POST", path="/stop", raw_path=b"/stop"), None, None))
            assert case.server.actions.session.stop.is_set() and case.guard.reason == "emergency_stop"
        elif fault == "changed":
            case.authority.ref = "replacement-window"
        else:
            _send(case, client, monkeypatch, port, "place")
            old = case.run.adapter.trial.observe

            def revoke_after_view(*args, **kwargs):
                value = old(*args, **kwargs)
                case.authority.active = False
                return value
            monkeypatch.setattr(case.run.adapter.trial, "observe", revoke_after_view)
        with pytest.raises(ValueError):
            if fault == "pre_release":
                _handback(case)
            else:
                _select(case.run, "place")
        assert case.calls == (["grasp", "place"] if fault == "pre_release" else ["grasp"])
    else:
        with pytest.raises(ValueError):
            _send(case, client, monkeypatch, port, "grasp", fault)
        if fault in ("partial", "late_receiver", "no_receiver"):
            assert not case.calls
        if fault in ("partial", "timeout", "late_receiver", "no_receiver", "wrong_reply"):
            assert case.run.inspect()["query"]["invocation_ref"] == case.run.adapter.trial.child("grasp")["invocation_ref"]
    assert case.guard.phase == "hold" and case.run.stage == "stopped"
    assert case.run.adapter.lease.owner and not case.run.inspect()["resume_allowed"]
    assert not (case.run.adapter.trial.folder / "guard-returned.json").exists()
    case.authority.active = True
    _contend(case)


def test_no_fresh_window_after_writer_disappears(guarded, client, monkeypatch):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    _send(case, client, monkeypatch, port, "grasp")
    # Simulate losing all in-memory gate state. The second guard has the same
    # outer proof and host approval but cannot re-open the supervisor's window.
    replacement = FixedGuard(**case.options)
    case.run.adapter.station_exclusion = replacement
    with pytest.raises(FileExistsError):
        replacement.bind(case.run.adapter)
    with pytest.raises(ValueError, match="ordinary_controller_excluded"):
        replacement.ordinary_request()
    with pytest.raises(ValueError):
        _select(case.run, "place")
    assert case.guard.phase == replacement.phase == "hold"
    assert case.calls == ["grasp"] and case.run.adapter.lease.owner


def test_stock_server_does_not_gain_a_live_port_from_local_gate(guarded, monkeypatch):
    monkeypatch.setattr(fixed_client, "listener_identity", lambda: {})
    for source in (guarded.guard, guarded.options["reservation"], lambda: guarded.guard()):
        guarded.run.adapter.station_exclusion = source
        with pytest.raises(ValueError, match="stock_listener_has_no_fixed_guard"):
            fixed_client.ExistingSkillOwner(guarded.run)


def test_kernel_connection_requires_reciprocal_endpoint_identities():
    path = "/checked/.skills.sock"
    pair = f"u_str ESTAB 0 0 * 31 {path} 48\nu_str ESTAB 0 0 {path} 48 * 31\n"
    assert fixed_client._stream_pair(pair, path, 31, 48) == (31, 48)
    for invalid in (pair*2, pair.splitlines()[0], pair.replace("* 31", "* 33", 1),
                    pair.replace("ESTAB", "LISTEN"), pair.replace(path, "/other")):
        with pytest.raises(ValueError, match="fixed_connection_unconfirmed"):
            fixed_client._stream_pair(invalid, path, 31, 48)


def test_skill_connection_with_hidden_peer_checks_both_descriptors(monkeypatch):
    import stat
    from scripts.field619 import fixed_arm_stream

    root = Path("/checked")
    path = str(root / "grasp/.skills.sock")
    rows = f"u_str ESTAB 0 0 * 31 * 48\nu_str ESTAB 0 0 {path} 48 * 31\n"
    client = SimpleNamespace(fileno=lambda: 31, getpeername=lambda: path)
    accepted = SimpleNamespace(fileno=lambda: 48, getsockname=lambda: path)
    fake_os = SimpleNamespace(fstat=lambda fd: SimpleNamespace(st_mode=stat.S_IFSOCK, st_ino=fd))
    for module in (fixed_client, fixed_arm_stream):
        monkeypatch.setattr(module, "os", fake_os)
    monkeypatch.setattr(fixed_client, "_station_root", lambda: root)
    monkeypatch.setattr(fixed_client, "subprocess", SimpleNamespace(check_output=lambda *a, **k: rows))
    assert fixed_client.connected_stream(client, accepted) == (31, 48)
    with pytest.raises(ValueError, match="fixed_connection_unconfirmed"):
        fixed_client._stream_pair(rows, path, 31, 48)
    with pytest.raises(ValueError, match="fixed_connection_unconfirmed"):
        fixed_client._stream_pair(rows, path, 30, 48, accepted=accepted)
    for endpoint, attr in [(client, "getpeername"), (accepted, "getsockname")]:
        with monkeypatch.context() as change:
            change.setattr(endpoint, attr, lambda: "/other")
            with pytest.raises(ValueError, match="fixed_connection_address_changed"):
                fixed_client.connected_stream(client, accepted)


@pytest.mark.parametrize("fault", ["interpolated", "replaced_service", "checkpoint", "final_journal"])
def test_place_and_return_remain_closed_when_original_evidence_breaks(guarded, client, monkeypatch, fault):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    _send(case, client, monkeypatch, port, "grasp")
    trial = case.run.adapter.trial
    if fault in ("interpolated", "replaced_service"):
        if fault == "replaced_service":
            case.server.actions = port._bindings.Actions(case.server.actions.session)
        with pytest.raises(ValueError):
            _send(case, client, monkeypatch, port, "place", fault)
        assert case.calls == ["grasp"]
        if fault == "replaced_service":
            assert case.traces[-1] == []
        else:
            assert b"fixed_place_requires_measured_geometry" in (trial.folder / "place.line").read_bytes()
            assert json.loads((trial.folder / "place-receiver-return.json").read_bytes())["result"] == (
                json.loads((trial.folder / "place.line").read_bytes()))
    else:
        _send(case, client, monkeypatch, port, "place")
        if fault == "checkpoint":
            monkeypatch.setattr(fixed_run, "_mark", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        else:
            (case.options["journal"] / "guard-checked.json").write_bytes(b"incomplete")
        with pytest.raises(OSError):
            _handback(case)
        report = case.run.inspect()
        assert report["arm_handoff_observed"] and report["control_returned"] is None
        assert report["receiver_guard"] == "hold" and report["status"] == "paused"
    assert case.guard.phase == "hold" and case.run.adapter.lease.owner
    _contend(case)


def test_bound_guard_can_stop_before_opening_a_connection_without_creating_a_query(guarded, client):
    invocation = _select(guarded.run, "grasp")
    client.stop_before_write(invocation)
    guarded.run.pause("stopped_before_first_write")
    report = guarded.run.inspect()
    assert report["query"] is None and report["children"][0]["stopped_before_first_write"]
    assert report["receiver_guard"] == "hold" and guarded.run.adapter.lease.owner
