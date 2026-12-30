"""No real sockets, driver import, or invocation of main."""
from collections import deque
from types import FunctionType, SimpleNamespace

import pytest

from scripts.field619 import fixed_arm_gate


ARM = "/home/operator/robot/grasp/.arm.sock"
PEER = (141, 1000, 9752)


class FakeSocket:
    def __init__(self, identity=None):
        self.identity = identity
        self.closed = False
        self.bound = None
        self.peers = deque()

    def bind(self, address):
        self.bound = address

    def accept(self):
        return self.peers.popleft(), "original address"

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def bridge(monkeypatch):
    tcp, unix = FakeSocket(), FakeSocket()
    calls = []
    proof = SimpleNamespace(value=True, failing=False)

    def socket_factory(*args):
        calls.append(args)
        return unix if args else tcp

    def dispatch(hw, req):
        calls.append((hw, req))
        return req

    def live():
        if proof.failing:
            raise RuntimeError("proof source vanished")
        return proof.value

    def identify(sock):
        if sock.identity is None:
            raise OSError("process disappeared")
        return sock.identity

    def unstarted():
        pytest.fail("do not run bridge main during verification")

    api = SimpleNamespace(socket=socket_factory, AF_UNIX=1, timeout=TimeoutError)
    system = SimpleNamespace(path=["original"], stdin=object())
    main = FunctionType(unstarted.__code__, dict(socket=api, sys=system, dispatch=dispatch,
                                                ARM_SOCKET=ARM, ADDR=ARM))
    drive = SimpleNamespace(main=main)
    monkeypatch.setattr(fixed_arm_gate, "peer_identity", identify)
    monkeypatch.setattr(fixed_arm_gate, "_ArmPath", lambda _: SimpleNamespace(
        exists=lambda _: False, bound=lambda: None))
    scope = SimpleNamespace(admit=lambda sock: sock, check=lambda *args: None,
                            hold=lambda _, req: req.get("op") in ("hold", "hold_left", "hold_right"),
                            peer=PEER, address=ARM)
    guarded = fixed_arm_gate.build_guarded_drive(drive, allowed_peer=PEER, live=live, proof=scope, port=tcp)
    return SimpleNamespace(drive=drive, guarded=guarded, unix=unix, tcp=tcp, calls=calls, proof=proof)


def _listener(bridge):
    private = bridge.guarded.__globals__
    listener = private["socket"].socket(private["socket"].AF_UNIX)
    listener.bind(ARM)
    return listener


def test_unrelated_arm_path_never_deleted_and_cleanup_does_not_skip_original_release(tmp_path):
    path = tmp_path / "arm.sock"
    endpoint = fixed_arm_gate._ArmPath(path)
    assert not endpoint.exists(str(path))
    path.touch()
    with pytest.raises(PermissionError, match="old_arm_endpoint"):
        endpoint.exists(str(path))
    endpoint.unlink(missing_ok=True)
    assert path.exists()
    endpoint.created = path.lstat()
    path.rename(tmp_path / "original")
    path.touch()
    endpoint.unlink(missing_ok=True)
    assert path.exists()


def test_assembly_copies_main_globals_and_preserves_the_two_distinct_socket_paths(bridge):
    original = bridge.drive.main.__globals__
    private = bridge.guarded.__globals__
    assert bridge.guarded.__code__ is bridge.drive.main.__code__ and private is not original
    assert not bridge.calls  # Composition did not instantiate either socket.
    assert private["socket"] is not original["socket"] and private["dispatch"] is not original["dispatch"]
    private["sys"].path.insert(0, "private driver path")
    assert original["sys"].path == ["original"]
    tcp = private["socket"].socket()
    assert tcp is bridge.tcp
    tcp.bind(("127.0.0.1", 5556))
    assert tcp.bound == ("127.0.0.1", 5556)
    listener = _listener(bridge)
    assert bridge.unix.bound == ARM and bridge.calls == [(1,)]
    with pytest.raises(ValueError, match="socket_address_changed"):
        listener.bind("/tmp/alternative.sock")
    with pytest.raises(ValueError, match="socket_factory"):
        private["socket"].socket(2)


def test_driver_uses_only_inherited_bind_guard_and_never_binds_or_listens(monkeypatch):
    from scripts.field619 import fixed_launch as launch
    socket = launch.socket
    import stat

    options = {}
    handle = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 5556),
                             getsockopt=lambda _, opt: options.get(opt, 0),
                             fileno=lambda: 14, family=socket.AF_INET, type=socket.SOCK_STREAM,
                             close=lambda: options.update(closed=True))
    monkeypatch.setattr(launch, "socket", SimpleNamespace(socket=lambda *, fileno: handle,
        AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM, SOL_SOCKET=socket.SOL_SOCKET,
        SO_ACCEPTCONN=socket.SO_ACCEPTCONN, SO_REUSEADDR=socket.SO_REUSEADDR, SO_REUSEPORT=15))
    monkeypatch.setattr(launch, "os", SimpleNamespace(set_inheritable=lambda *args: None,
        fstat=lambda fd: SimpleNamespace(st_mode=stat.S_IFSOCK, st_dev=1, st_ino=99)))
    row = dict(port_id=[1, 99], port_fd=14)
    port = launch.InheritedBridgePort(row)
    with pytest.raises(ValueError, match="direct_launch"):
        port.bind(("127.0.0.1", 5555))
    port.bind(("127.0.0.1", 5556))
    with pytest.raises(ValueError, match="direct_launch"):
        port.bind(("127.0.0.1", 5556))
    port.close()
    assert options["closed"]
    options[socket.SO_ACCEPTCONN] = 1
    with pytest.raises(ValueError, match="direct_launch"):
        launch.InheritedBridgePort(row)
    options.clear()
    with pytest.raises(ValueError, match="direct_launch"):
        launch.InheritedBridgePort(dict(row, port_id=[1, 100]))


@pytest.mark.parametrize("peer", [(142, 1000, 9752), (141, 1001, 9752), (141, 1000, 9753), None])
def test_wrong_or_unprovable_connections_close_without_exiting_the_listener(bridge, peer):
    listener = _listener(bridge)
    wrong, good = FakeSocket(peer), FakeSocket(PEER)
    bridge.unix.peers.extend([wrong, good])
    with pytest.raises(TimeoutError, match="not_admitted"):
        listener.accept()
    assert wrong.closed and not bridge.unix.closed and not good.closed
    accepted, address = listener.accept()
    assert address == "original address"
    with accepted:
        req = {"op": "state_right"}
        assert bridge.guarded.__globals__["dispatch"]("hardware placeholder", req) is req
    assert good.closed and bridge.calls[-1] == ("hardware placeholder", req)


def test_no_request_dispatched_without_an_active_admitted_connection(bridge):
    listener = _listener(bridge)
    bridge.unix.peers.append(FakeSocket(PEER))
    conn, _ = listener.accept()
    dispatch = bridge.guarded.__globals__["dispatch"]
    with pytest.raises(PermissionError, match="peer_changed"):
        dispatch(None, {"op": "state"})
    with conn:
        assert dispatch(None, {"op": "state"}) == {"op": "state"}
    with pytest.raises(PermissionError, match="peer_changed"):
        dispatch(None, {"op": "hold"})


@pytest.mark.parametrize("bad_live", [False, None, 1, "error"])
def test_only_literal_live_true_admits_and_a_rejected_first_attempt_can_poll_again(bridge, bad_live):
    listener = _listener(bridge)
    bad, good = FakeSocket(PEER), FakeSocket(PEER)
    bridge.unix.peers.extend([bad, good])
    bridge.proof.value = bad_live
    bridge.proof.failing = bad_live == "error"
    with pytest.raises(TimeoutError):
        listener.accept()
    assert bad.closed and not bridge.unix.closed
    bridge.proof.value, bridge.proof.failing = True, False
    with listener.accept()[0]:
        assert not good.closed
    assert good.closed


def test_revocation_cannot_be_cleared_by_a_repeated_request_but_same_peer_holds_remain(bridge):
    listener = _listener(bridge)
    first, retry = FakeSocket(PEER), FakeSocket(PEER)
    bridge.unix.peers.extend([first, retry])
    dispatch = bridge.guarded.__globals__["dispatch"]
    conn, _ = listener.accept()
    with conn:
        original = {"op": "move_left", "opaque": object()}
        assert dispatch(None, original) is original
        bridge.proof.value = False
        for op in ("hold", "hold_right", "hold_left", "hold_right"):
            request = {"op": op}
            assert dispatch(None, request) is request
        bridge.proof.value = True
        for denied in (original, {"op": "state"}, {"op": "hold_left_suffix"}):
            with pytest.raises(PermissionError, match="admission_revoked"):
                dispatch(None, denied)
    with pytest.raises(TimeoutError, match="not_admitted"):
        listener.accept()
    assert retry.closed and bridge.calls == [(1,), (None, original), (None, {"op": "hold"}),
        (None, {"op": "hold_right"}), (None, {"op": "hold_left"}), (None, {"op": "hold_right"})]


@pytest.mark.parametrize("change", [None, (141, 1000, 9753), (141, 1001, 9752)])
def test_loss_of_original_peer_blocks_every_wire_request_including_hold(bridge, change):
    listener = _listener(bridge)
    original = FakeSocket(PEER)
    bridge.unix.peers.append(original)
    dispatch = bridge.guarded.__globals__["dispatch"]
    with listener.accept()[0]:
        original.identity = change
        for op in ("move", "hold", "state"):
            with pytest.raises(PermissionError, match="peer_changed"):
                dispatch(None, {"op": op})
    # Only the Unix listener was opened. No forged request can replace the
    # original driver's own disconnect/finally hold.
    assert bridge.calls == [(1,)] and original.closed


def test_proof_error_during_active_stream_rejects_motion_and_preserves_hold(bridge):
    listener = _listener(bridge)
    bridge.unix.peers.append(FakeSocket(PEER))
    dispatch = bridge.guarded.__globals__["dispatch"]
    with listener.accept()[0]:
        bridge.proof.failing = True
        with pytest.raises(PermissionError, match="admission_revoked"):
            dispatch(None, {"op": "move_right"})
        assert dispatch(None, {"op": "hold_right"}) == {"op": "hold_right"}


def test_stop_during_packet_check_precedes_original_dispatch(bridge):
    listener = _listener(bridge)
    bridge.unix.peers.append(FakeSocket(PEER))
    dispatch = bridge.guarded.__globals__["dispatch"]
    gate = dispatch.__self__
    gate.proof.check = lambda *_: setattr(bridge.proof, "value", False)
    with listener.accept()[0]:
        with pytest.raises(PermissionError, match="admission_revoked"):
            dispatch(None, {"op": "move_right"})
        assert bridge.calls == [(1,)]
        assert dispatch(None, {"op": "hold_right"}) == {"op": "hold_right"}
