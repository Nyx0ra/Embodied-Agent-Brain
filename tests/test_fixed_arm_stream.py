"""Exercise bridge ownership and freshness entirely with fake sockets and markers."""
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import pytest

from scripts.field619 import fixed_arm_stream as stream
from scripts.field619.fixed_admission import _ACTION


PEER = (312, 1000, 39123)
ARM = "/home/operator/grasp/.arm.sock"


class MemoryWindow:
    def __init__(self, peer, address):
        self.peer, self.address, self.identity = peer, address, [9, 19]
        self.rows = {}
        self.openings = {}

    def write(self, row, *, first=False):
        inode = row["client_inode"]
        if first:
            assert inode not in self.openings and inode not in self.rows
            self.openings[inode] = deepcopy(row)
        else:
            assert inode in self.openings
            self.rows[inode] = deepcopy(row)

    def read(self, inode, *, opening=False):
        rows = self.openings if opening else self.rows
        if inode not in rows:
            raise FileNotFoundError(inode)
        return deepcopy(rows[inode])

    def drop(self, row):
        self.rows.pop(row["client_inode"], None)
        self.openings.pop(row["client_inode"], None)


def _rows(client, server):
    return (f"u_str ESTAB 0 0 * {client} {ARM} {server}\n"
            f"u_str ESTAB 0 0 {ARM} {server} * {client}\n")


class InMemorySocket:
    def __init__(self, owner, inode):
        self.owner, self.inode = owner, inode

    def connect(self, address):
        self.owner.on_connect(self, address)

    def sendall(self, data):
        self.owner.on_send(data)

    def settimeout(self, seconds):
        assert seconds == .5

    @contextmanager
    def makefile(self, mode):
        assert mode == "rb"
        frame = dict(side=self.owner.guard._accepted.hand, q=[0.0] * 14, hand=[0.0] * 6)
        if hasattr(self.owner, "answer"):
            yield SimpleNamespace(readline=self.owner.answer)
            return
        phases = ["active", "engaging", "active", "active", "active", "releasing", "idle"]
        yield BytesIO("".join(json.dumps(dict(frame, phase=p)) + "\n" for p in phases).encode())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def original_generator(real, side):
    assert real is True
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(ADDR)

        def call(op="state"):
            request = {"op": f"{op}_{side}"}
            connection.sendall((json.dumps(request) + "\n").encode())
            return request

        yield call


@pytest.fixture
def system(monkeypatch):
    window = MemoryWindow(PEER, ARM)
    runtime = SimpleNamespace(window=window, now=2_000_000_000, next_inode=600, ss_count=0, connection=None,
                              accepted=None, proof=None, sent=[], closed=False)
    monkeypatch.setattr(stream, "_Window", lambda *args: window)
    monkeypatch.setattr(stream, "_inode", lambda socket: socket.inode)
    monkeypatch.setattr(stream, "monotonic_ns", lambda: runtime.now)

    def ss():
        runtime.ss_count += 1
        return _rows(runtime.connection.inode, runtime.accepted.inode)

    def bridge_request(peer):
        if peer != PEER or runtime.closed:
            raise PermissionError("invalid scope")

    def sockets(family):
        assert family == 1
        runtime.next_inode += 2
        return InMemorySocket(runtime, runtime.next_inode)

    def on_connect(client, address):
        assert address == ARM and window.read(client.inode, opening=True)["sequence"] == 0
        runtime.connection = client
        runtime.accepted = SimpleNamespace(inode=client.inode + 1, getsockname=lambda: address)
        runtime.admission = runtime.proof.admit(runtime.accepted)

    def on_send(data):
        req = json.loads(data)
        runtime.proof.check(runtime.accepted, runtime.admission, req)
        runtime.sent.append(req)

    monkeypatch.setattr(stream, "_ss", ss)
    runtime.proof = stream.arm_proof(folder="memory", peer=PEER, address=ARM)
    runtime.on_connect, runtime.on_send = on_connect, on_send
    runtime.sockets = sockets
    raw = FunctionType(original_generator.__code__, dict(socket=SimpleNamespace(socket=sockets, AF_UNIX=1),
                                                         ADDR=ARM, json=json))
    req = SimpleNamespace(action="grasp", hand="right")
    runtime.guard = SimpleNamespace(binding="a" * 64, _inv=SimpleNamespace(call={"invocation_ref": "call-grasp"}),
                                    _accepted=req, bridge_request=bridge_request)
    runtime.bridge = stream.service_bridge(contextmanager(raw), guard=runtime.guard, folder="memory", peer=PEER)
    token = _ACTION.set(SimpleNamespace(req=req))
    try:
        yield runtime
    finally:
        _ACTION.reset(token)


def test_ss_requires_exactly_reciprocal_established_endpoints_with_expected_socket_address():
    rows = _rows(31, 46)
    assert stream._paired_client(rows, ARM, 46) == 31
    for bad in (rows.splitlines()[0], rows + rows, rows.replace("ESTAB", "LISTEN"),
                rows.replace(ARM, "/tmp/other.sock"), rows.replace("* 31\n", "* 30\n")):
        with pytest.raises(PermissionError):
            stream._paired_client(bad, ARM, 46)


def test_hidden_peer_path_still_requires_the_accepted_arm_socket_and_both_inodes(system, monkeypatch):
    rows = _rows(31, 46).replace(ARM, "*", 1)
    with pytest.raises(PermissionError):
        stream._paired_client(rows, ARM, 46)
    for inode, name in [(45, ARM), (46, "/wrong")]:
        accepted = SimpleNamespace(inode=inode, getsockname=lambda: name)
        with pytest.raises(PermissionError):
            stream._paired_client(rows, ARM, 46, accepted=accepted)
    accepted = SimpleNamespace(inode=46, getsockname=lambda: ARM)
    for bad in (rows.replace(ARM, "*"), rows.replace("* 46", "/other 46", 1),
                rows.replace("* 31", "* 32", 1), rows + "u_str ESTAB 0 0 * 31 * 50\n"):
        with pytest.raises(PermissionError):
            stream._paired_client(bad, ARM, 46, accepted=accepted)
    monkeypatch.setattr(stream, "_ss", lambda: _rows(system.connection.inode, system.accepted.inode)
                        .replace(ARM, "*", 1))
    with system.bridge(True, "right") as arm:
        arm("state")
    assert system.sent == [{"op": "state_right"}]


def test_repeated_connections_share_only_current_child_and_poll_ss_once_each(system):
    for index in range(3):
        with system.bridge(True, "right") as call:
            original_marker = system.window.read(system.connection.inode, opening=True)
            assert original_marker["invocation_ref"] == "call-grasp"
            ops = ["state", "move", "move", "hold", "state"]
            if not index:
                ops.insert(1, "engage")
            for op in ops:
                system.now += 20_000_000
                assert call(op) == {"op": f"{op}_right"}
            assert system.window.read(system.connection.inode)["sequence"] == len(ops) - 1
        assert system.window.rows == system.window.openings == {}
    assert system.ss_count == 3
    system.guard._accepted.action = "place"
    system.guard._inv.call["invocation_ref"] = "call-place"
    with system.bridge(True, "right") as call:
        call("state")
        call("engage")
        call("move")
    assert system.ss_count == 4


def test_first_state_can_be_published_before_driver_accepts_same_connection(system):
    accept, send = system.on_connect, system.on_send
    waiting = []
    system.on_connect = lambda client, address: waiting.append((client, address))

    def accept_after_state(data):
        client, address = waiting.pop()
        assert system.window.read(client.inode)["sequence"] == 1
        assert system.window.read(client.inode, opening=True)["sequence"] == 0
        accept(client, address)
        send(data)

    system.on_send = accept_after_state
    with system.bridge(True, "right") as call:
        call()
    assert system.sent == [dict(op="state_right")] and system.ss_count == 1
    assert not system.window.rows and not system.window.openings


@pytest.mark.skipif(sys.platform != "linux", reason="private Linux descriptors require O_NOFOLLOW")
def test_real_temporary_open_record_is_stable_while_first_step_is_written(tmp_path):
    folder = tmp_path / "stream"
    folder.mkdir(mode=0o700)
    window = stream._Window(folder, (os.getpid(), os.geteuid(), 1), ARM)
    opening = dict(client_inode=22, stream="first", sequence=0)
    window.write(opening, first=True)
    with window.path(22, opening=True).open("rb") as existing:
        step = dict(opening, sequence=1)
        window.write(step)
        assert os.fstat(existing.fileno()).st_nlink == 1
        assert window.read(22, opening=True) == json.load(existing) == opening
        assert window.read(22) == step
        with pytest.raises(PermissionError, match="stale_step"):
            window.write(opening, first=True)
    window.drop(step)
    assert not list(folder.iterdir())


def test_exact_action_context_and_hand_required_before_socket_creation(system):
    for real, hand in ((False, "right"), (True, "left"), (True, None)):
        with pytest.raises(PermissionError), system.bridge(real, hand):
            pytest.fail("unexpected authorization")
    system.guard._accepted = SimpleNamespace(action="grasp", hand="right")
    with pytest.raises(PermissionError), system.bridge(True, "right"):
        pytest.fail("a different request instance cannot enter")
    assert system.connection is None and system.ss_count == 0


def test_no_ordinary_after_expiry_or_revocation_and_native_hold_remains(system):
    with system.bridge(True, "right") as call:
        call("state")
        system.now += stream._TTL_NS + 1
        with pytest.raises(PermissionError, match="stream_expired"):
            call("move")
        assert not system.window.rows
        system.closed = True
        call("hold")
        with pytest.raises(PermissionError):
            call("state")
    assert system.sent == [{"op": "state_right"}, {"op": "hold_right"}]


@pytest.mark.parametrize("change", ["replay", "wrong_side", "lease_changed", "step_changed", "endpoint_changed"])
def test_bridge_rejects_replay_or_changed_stream_and_scope(system, change):
    with system.bridge(True, "right") as call:
        call("state")
        if change == "lease_changed":
            system.window.rows[system.connection.inode]["binding"] = "b" * 64
        elif change == "step_changed":
            system.window.rows[system.connection.inode]["invocation_ref"] = "foreign"
        elif change == "endpoint_changed":
            system.accepted.inode += 1
        command = "hold_left" if change == "wrong_side" else "state_right"
        with pytest.raises(PermissionError):
            system.proof.check(system.accepted, system.admission, {"op": command})
    assert system.ss_count == 1


def test_unregistered_inode_and_changed_child_are_closed_at_accept(system):
    with pytest.raises(FileNotFoundError):
        system.on_connect(SimpleNamespace(inode=630), ARM)
    with system.bridge(True, "right") as call:
        call()
    system.guard._inv.call["invocation_ref"] = "another-grasp"
    with pytest.raises(PermissionError, match="scope_changed"), system.bridge(True, "right"):
        pytest.fail("a different child cannot reuse the window")
    assert not system.window.rows


def test_same_move_with_changed_arguments_is_not_the_registered_step(system):
    def alter(data):
        packet = dict(json.loads(data), q=[0.0] * 7, hand=[0.0] * 6)
        system.proof.check(system.accepted, system.admission, packet)
    system.on_send = alter
    with system.bridge(True, "right") as call, pytest.raises(PermissionError, match="step_unconfirmed"):
        call("move")
    assert not system.sent and not system.window.rows


def test_reviewed_original_control_client_crosses_both_stream_gates_in_memory(system, record_property):
    from scripts.field619.fixed_service import private_module
    import numpy as np

    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source or not (Path(source) / "grasp/control/client.py").is_file():
        pytest.skip("requires the reviewed DexHand control client")
    module = private_module(Path(source).resolve(), "control.client", {
        ("socket", 0): SimpleNamespace(socket=system.sockets, AF_UNIX=1),
        ("settings", 0): SimpleNamespace(ARM_SOCKET=ARM, FEEDBACK_TIMEOUT=.5, ROBOT_PYTHON=None)})
    guarded = stream.service_bridge(module.bridge, guard=system.guard, folder="memory", peer=PEER)
    for action in ("grasp", "place"):
        system.guard._accepted.action = action
        system.guard._inv.call["invocation_ref"] = "call-" + action
        with guarded(True, "right") as call:
            assert tuple(v.shape for v in call()) == ((14,), (6,))
            module.engage(call, lambda: None, lambda _: None)
            call("move", np.zeros(7), np.zeros(6))
            call("hold")
            if action == "place":
                module.release(call, lambda _: None)
    assert [m["op"] for m in system.sent] == [
        "state_right", "engage_right", "state_right", "move_right", "hold_right"
    ] * 2 + ["release_right", "state_right"]
    assert system.sent[3]["q"] == [0.] * 7 and system.sent[3]["hand"] == [0.] * 6
    assert not system.window.rows
    record_property("control_client_memory_only", "two_original_streams_no_socket_or_driver")


@pytest.mark.parametrize("invalid", ["move", "release", "engage"])
def test_wrong_phase_does_not_reach_original_driver(system, invalid):
    with system.bridge(True, "right") as call:
        call("state")
        if invalid == "engage":
            call("engage")
        previous = list(system.sent)
        with pytest.raises(PermissionError):
            call(invalid)
        assert system.sent == previous


@pytest.mark.parametrize("fault", [None, "lost_hold", "lift_lag"])
def test_reviewed_actions_session_client_and_drive_without_hardware(system, fault):
    """Run the reviewed actions and lift check with inert planning and memory-only feedback."""
    from contextlib import nullcontext
    import numpy as np
    from scene_memory.field_cup_return import capture_place_plan
    from scripts.field619.fixed_admission import guarded_actions
    from scripts.field619.fixed_arm_gate import _ArmGate
    from scripts.field619.fixed_assembly import _dependencies
    from scripts.field619.fixed_service import _private_actions, private_module

    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source or not (Path(source) / "grasp/skills/actions.py").is_file():
        pytest.skip("requires reviewed station sources")
    base, ns = Path(source).resolve(), SimpleNamespace
    _, deps = _dependencies(base)
    deps["socket", 0] = ns(socket=system.sockets, AF_UNIX=1)
    deps["settings", 0].ARM_SOCKET = ARM
    client = private_module(base, "control.client", deps)
    deps["control", 0].client = client
    drive = private_module(base, "control.drive", deps)
    noop = lambda *a, **kw: None
    hw = ns(phase="idle", goal=np.zeros(26), arm_state=lambda: np.zeros(14),
            hand_commands=lambda: np.zeros(12), apply_arms=noop, hold=noop)
    hw.engage = lambda: setattr(hw, "phase", "active")
    hw.disengage = lambda: setattr(hw, "phase", "idle")
    gate = _ArmGate(drive.dispatch, PEER, lambda: True, system.proof)
    gate._same_peer = lambda conn: conn is system.accepted

    def send(data):
        gate.connection, gate.admission = system.accepted, system.admission
        packet = json.loads(data)
        system.reply = gate.dispatch(hw, packet)
        system.sent.append(packet)

    system.on_send = send
    system.answer = lambda: (json.dumps(system.reply) + "\n").encode()
    scene = ns(mask=None, for_arm=lambda _: None)
    steps = [(s, np.zeros(7), np.zeros(6)) for s in ("start", "approach", "end")]
    geometry = ns(kind="body", rotation=np.eye(3), bottom=np.zeros(3), size=[.08, .08, .1])
    plans = []
    deps["camera", 0].stream = ns(ensure_online=noop, frame=lambda n: (n,), decode=lambda _: (None, None))
    deps["control.return_path", 0].bridge_id = lambda: "fixed"
    deps["control.return_path", 0].save_path = noop
    deps["control.executor", 0].follow = lambda segment, cb, *a, **kw: cb("move", *segment[-1][1:])
    deps["control.servo", 0].locked_grasp = lambda *a: [(steps[1], steps[2], .32)]
    deps["perception.tracking", 0].Tracker = lambda *a: nullcontext(ns(locked=True, read=noop))
    deps["planning.place", 0].Carry = type("Carry", (), {"from_plan": staticmethod(lambda *a: geometry)})
    deps["planning.surface", 0].support = lambda *a: (np.array([.4, .1, 0.]), False)
    deps["planning.trajectory", 0].plan_path = lambda *a: ns(approach=steps, grasp=ns(point=np.zeros(3)))
    outward = deps["planning.withdraw", 0].OUTWARD
    lift = np.zeros(7)
    # Within the joint settling tolerance, but not necessarily clear of the rim.
    if fault == "lift_lag":
        lift[0] = .04
    placement = [steps[0], ("lift", lift, np.zeros(6)), (outward, np.zeros(7), np.zeros(6))]
    deps["routes", 1].Routes = lambda *a: ns(check=noop, place=lambda *a: placement)
    # These globals belong to our private copy, never the installed module.
    lift_globals = deps["control.place", 0].confirm_lift.__globals__
    lift_globals["OPEN"] = np.zeros(6)
    if fault == "lift_lag":
        lift_globals["monotonic"] = iter([0., 2.]).__next__
    session = private_module(base, "session", deps).Session()
    assert not session.stop.is_set()
    session.arm = ns(side="right", sign=np.ones(7), mirror=np.eye(3))
    session.arm.tips = lambda _: np.zeros((5, 3))
    session.arm.fk = lambda q: (np.array([0., 0., q[0]]), np.eye(3), None)
    session.perception = ns(measure=lambda *a: (scene, 1.), detector=ns(grasps=lambda *a: []))
    guard = system.guard
    guard.accepted_request = lambda req: req is guard._accepted
    guard.record_place_plan = lambda req, prepared: plans.append(capture_place_plan(req, prepared))
    endpoint = stream.service_bridge(client.bridge, guard=guard, folder="memory", peer=PEER)
    original = private_module(base, "skills.actions", deps).Actions
    actions = guarded_actions(_private_actions(original, client, endpoint), guard)(session)
    for action in ("grasp", "place"):
        if action == "place" and fault == "lost_hold":
            hw.phase = "idle"
        fields = dict(action=action, hand="right", x=200, y=195, frame=12 if action == "grasp" else 24)
        if action == "grasp":
            fields["method"] = "auto"
        guard._accepted = deps["protocol", 1].REQUEST.validate_python(fields)
        guard._inv.call["invocation_ref"] = "call-" + action
        result = actions.run(guard._accepted, noop)
        if action == "place" and fault == "lift_lag":
            assert result["status"] == "timeout" and "退手高度" in result["error"]
            assert hw.phase == "active" and not any(x["op"].startswith("release") for x in system.sent)
            return
        if action == "place" and fault == "lost_hold":
            assert result["status"] == "failed" and result["error"] == "unexpected_fixed_arm_phase"
            assert gate.revoked and sum(x["op"] == "engage_right" for x in system.sent) == 1
            return
        assert result["status"] == "completed", result
        assert result["holding_arms"] is (action == "grasp")
        assert hw.phase == ("active" if action == "grasp" else "idle")
        with pytest.raises(PermissionError, match="navigation_excluded"):
            actions.release_for_navigation(noop)
    assert len(plans) == 1 and plans[0]["frame"] == 24 and plans[0]["carry"]["kind"] == "body"
    assert [row["op"] for row in system.sent if row["op"].startswith(("engage", "release"))] == [
        "engage_right", "engage_right", "release_right"]
    assert system.ss_count == 5 and not system.window.rows
