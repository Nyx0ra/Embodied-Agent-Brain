"""Compose the reviewed control.drive with an admission gate, without starting it."""
from contextlib import suppress
import os
from posixpath import isabs
import stat
from types import FunctionType, SimpleNamespace

from .fixed_admission import peer_identity


class _ArmPath:
    """Never take an old path or unlink a replacement during driver cleanup."""
    def __init__(self, path):
        self.path, self.created = path, None

    def exists(self, address):
        if address != str(self.path) or os.path.lexists(self.path):
            raise PermissionError("old_arm_endpoint_present")
        return False

    def bound(self):
        info = self.path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise PermissionError("invalid_arm_endpoint")
        self.created = info

    def unlink(self, *, missing_ok):
        # The next statement in the original finally is release(hw). A
        # missing/changed path must not skip that safety operation. A leftover
        # will independently block both the handback and a subsequent start.
        if missing_ok is True and self.created is not None:
            with suppress(OSError):
                if os.path.samestat(self.created, self.path.lstat()):
                    self.path.unlink()


class _ArmGate:
    def __init__(self, dispatch, allowed_peer, live, proof):
        self.original_dispatch = dispatch
        self.allowed_peer, self.live, self.proof = allowed_peer, live, proof
        self.connection = None
        self.admission = None
        self.admitted = False
        self.revoked = False

    def _same_peer(self, connection):
        try:
            return peer_identity(connection) == self.allowed_peer
        except Exception:
            return False

    def _live(self):
        if self.revoked:
            return False
        try:
            valid = self.live() is True
        except Exception:
            valid = False
        if not valid and self.admitted:
            self.revoked = True
        return valid

    def admit(self, connection):
        if self.connection is not None or not self._same_peer(connection) or not self._live():
            return None
        try:
            admission = self.proof.admit(connection)
        except Exception:
            return None
        if admission is None or admission is False:
            return None
        self.admitted = True
        return admission

    def dispatch(self, hw, request):
        if self.connection is None or not self._same_peer(self.connection):
            if self.connection is not None:
                self.revoked = True
            raise PermissionError("fixed_arm_peer_changed")
        if not self._live() and not self.proof.hold(self.admission, request):
            # Original drive catches this inside its connection loop, holds,
            # closes the peer and leaves the bridge under the original operator.
            raise PermissionError("fixed_arm_admission_revoked")
        self.proof.check(self.connection, self.admission, request)
        if request.get("op", "").startswith("engage_"):
            # The stock engage() is idempotent while active, but would also
            # silently reacquire after a lost hold. Never allow that on place.
            expected = "idle" if self.admission.scope["action"] == "grasp" else "active"
            if hw.phase != expected:
                self.revoked = True
                raise PermissionError("unexpected_fixed_arm_phase")
        if not self.proof.hold(self.admission, request) and not self._live():
            raise PermissionError("fixed_arm_admission_revoked")
        return self.original_dispatch(hw, request)


class _Connection:
    def __init__(self, connection, gate, admission):
        self._socket, self._gate, self._admission = connection, gate, admission

    def __enter__(self):
        self._socket.__enter__()
        self._gate.connection, self._gate.admission = self._socket, self._admission
        return self

    def __exit__(self, *exc):
        try:
            return self._socket.__exit__(*exc)
        finally:
            self._gate.connection = self._gate.admission = None

    def __getattr__(self, name):
        return getattr(self._socket, name)


class _ArmListener:
    def __init__(self, listener, gate, address, timeout_error, endpoint):
        self._socket, self._gate = listener, gate
        self._endpoint = endpoint
        self._address, self._timeout_error = address, timeout_error

    def __enter__(self):
        self._socket.__enter__()
        return self

    def __exit__(self, *exc):
        return self._socket.__exit__(*exc)

    def bind(self, address):
        if address != self._address:
            raise ValueError("fixed_arm_socket_address_changed")
        self._endpoint.exists(address)
        result = self._socket.bind(address)
        self._endpoint.bound()
        return result

    def accept(self):
        connection, address = self._socket.accept()
        admission = self._gate.admit(connection)
        if admission is not None:
            return _Connection(connection, self._gate, admission), address
        with suppress(OSError):
            connection.close()
        # The original main handles a listener timeout by continuing its poll.
        raise self._timeout_error("fixed_arm_peer_not_admitted")

    def __getattr__(self, name):
        return getattr(self._socket, name)


def build_guarded_drive(drive, *, allowed_peer, live, proof, port):
    """Return an unstarted copy of main with private admission globals.

    The caller supplies an already verified original module, exact Linux peer
    identity, a local bounded liveness callback and the per-stream proof. The original hardware package and
    SDK must be importable in the caller's reviewed environment. The original
    main's path insertion runs on a private list and cannot configure imports.
    """
    if (type(allowed_peer) is not tuple or len(allowed_peer) != 3
            or any(type(n) is not int for n in allowed_peer)
            or allowed_peer[0] <= 0 or allowed_peer[1] < 0 or allowed_peer[2] <= 0 or not callable(live)):
        raise ValueError("invalid_fixed_arm_peer_or_proof")
    main = drive.main
    original = main.__globals__
    api, original_sys = original["socket"], original["sys"]
    address = original["ADDR"]
    if type(address) is not str or not isabs(address) or address != str(original["ARM_SOCKET"]):
        raise ValueError("unconfirmed_fixed_arm_socket_address")
    if (getattr(proof, "peer", None) != allowed_peer or getattr(proof, "address", None) != address
            or not all(callable(getattr(proof, name, None)) for name in ("admit", "check", "hold"))):
        raise ValueError("fixed_arm_stream_proof_required")
    if not callable(getattr(port, "bind", None)) or not callable(getattr(port, "close", None)):
        raise ValueError("fixed_arm_port_reservation_required")
    gate = _ArmGate(original["dispatch"], allowed_peer, live, proof)
    endpoint = _ArmPath(original["ARM_SOCKET"])

    def sockets(*args, **kwargs):
        if not args and not kwargs:
            # A reference to the parent's bind-only guard. Never rebind.
            return port
        if args != (api.AF_UNIX,) or kwargs:
            raise ValueError("unreviewed_fixed_arm_socket_factory_call")
        return _ArmListener(api.socket(api.AF_UNIX), gate, address, api.timeout, endpoint)

    private = dict(original, dispatch=gate.dispatch, ARM_SOCKET=endpoint,
                   os=SimpleNamespace(path=endpoint, umask=os.umask, getpgrp=getattr(os, "getpgrp", None),
                                      tcgetpgrp=getattr(os, "tcgetpgrp", None)),
                   socket=SimpleNamespace(socket=sockets, AF_UNIX=api.AF_UNIX, timeout=api.timeout),
                   sys=SimpleNamespace(stdin=original_sys.stdin, path=list(original_sys.path)))
    if "takeover" in original:
        def takeover(hw, stopping):
            # Keep every original stop condition. During commissioning also
            # recheck the independent reservation before engagement.
            return original["takeover"](hw, lambda: stopping() or not gate._live())
        private["takeover"] = takeover
    return FunctionType(main.__code__, private, main.__name__, main.__defaults__, main.__closure__)
