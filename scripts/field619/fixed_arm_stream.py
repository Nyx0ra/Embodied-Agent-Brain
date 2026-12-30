"""Per-connection proof for the original 619 arm-client and driver streams."""
from contextlib import contextmanager, suppress
from hashlib import sha256
import json
import os
from pathlib import Path
from posixpath import isabs
import re
import stat
import subprocess
from time import monotonic_ns
from types import FunctionType, SimpleNamespace
from uuid import uuid4

from .fixed_admission import _ACTION


_TTL_NS = 500_000_000
_SCHEMA = "619.arm_stream.v1"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,192}")
_SCOPE = ("schema", "binding", "invocation_ref", "action", "hand", "peer", "window", "address",
          "stream", "client_inode", "opened_ns")


def _directory(path, uid):
    info = path.lstat()
    if not (path.is_absolute() and path.resolve() == path and stat.S_ISDIR(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == uid == os.geteuid()):
        raise PermissionError("fixed_arm_window_not_private")
    return [info.st_dev, info.st_ino]


def _inode(sock):
    info = os.fstat(sock.fileno())
    if not stat.S_ISSOCK(info.st_mode) or info.st_ino <= 0:
        raise PermissionError("fixed_arm_stream_inode_unconfirmed")
    return info.st_ino


def _ss():
    return subprocess.check_output(["/usr/bin/ss", "-Hxn"], timeout=.2, text=True)


def _paired_client(rows, address, server_inode, *, accepted=None):
    """Match both inodes. Some ss versions print '*' for the client's peer path."""
    target = str(server_inode)
    sockets = [row for line in rows.splitlines() if len(row := line.split()) >= 6]
    servers = [row for row in sockets if row[5] == target]
    if len(servers) != 1 or len(servers[0]) != 8 or servers[0][4:7] != [address, target, "*"]:
        raise PermissionError("fixed_arm_stream_pair_unconfirmed")
    source = servers[0][7]
    if not source.isascii() or not source.isdigit() or int(source) <= 0 or int(source) == server_inode:
        raise PermissionError("fixed_arm_stream_pair_unconfirmed")
    endpoints = {source, target}
    related = [row for row in sockets if row[5] in endpoints or row[-1] in endpoints]
    if len(related) == 2 and all(len(row) == 8 and row[:2] == ["u_str", "ESTAB"] for row in related):
        client = next(row for row in related if row is not servers[0])
        if client[4:] == ["*", source, address, target]:
            return int(source)
        # A hidden peer name needs separate evidence from the very same
        # accepted socket. A conflicting path or missing reverse row never qualifies.
        if (client[4:] == ["*", source, "*", target] and accepted is not None
                and accepted.getsockname() == address and _inode(accepted) == server_inode):
            return int(source)
    raise PermissionError("fixed_arm_stream_pair_unconfirmed")


def _fresh(now, stamp):
    return type(stamp) is int and 0 <= now - stamp <= _TTL_NS


def _op(request, hand, action):
    op = request.get("op") if isinstance(request, dict) else None
    if op in (f"engage_{hand}", f"release_{hand}"):
        if set(request) != {"op"} or (op.startswith("release_") and action != "place"):
            return None
        return op
    return op if op in (f"state_{hand}", f"move_{hand}", f"hold_{hand}") else None


def _packet(request):
    return sha256(json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class _Window:
    def __init__(self, folder, peer, address):
        if (type(peer) is not tuple or len(peer) != 3 or any(type(n) is not int for n in peer)
                or peer[0] <= 0 or peer[1] < 0 or peer[2] <= 0
                or type(address) is not str or not isabs(address)):
            raise ValueError("invalid_fixed_arm_stream_scope")
        self.folder, self.peer, self.address = Path(folder), peer, address
        self.identity = _directory(self.folder, peer[1])

    def path(self, inode, *, opening=False):
        if _directory(self.folder, self.peer[1]) != self.identity:
            raise PermissionError("fixed_arm_window_changed")
        suffix = "-open" if opening else ""
        return self.folder / f"arm-stream-{inode}{suffix}.json"

    def read(self, inode, *, opening=False):
        path = self.path(inode, opening=opening)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_uid != self.peer[1] or info.st_nlink != 1 or not 0 < info.st_size < 4096):
                raise PermissionError("invalid_fixed_arm_stream_record")
            row = json.loads(file.read(4096))
        if self.path(inode, opening=opening) != path or not isinstance(row, dict):
            raise PermissionError("invalid_fixed_arm_stream_record")
        return row

    def write(self, row, *, first=False):
        # The original client need not wait for accept before its first state
        # request. Never replace the inode that the accept side is validating.
        path = self.path(row["client_inode"], opening=first)
        if first and os.path.lexists(self.path(row["client_inode"])):
            raise PermissionError("fixed_arm_stale_step")
        target = path if first else path.with_suffix(".tmp")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as file:
            json.dump(row, file, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        if not first:
            os.replace(target, path)

    def drop(self, row):
        inode = row["client_inode"]
        for opening in (False, True):
            with suppress(OSError, ValueError):
                if self.read(inode, opening=opening).get("stream") == row["stream"]:
                    self.path(inode, opening=opening).unlink()


class _ServiceStream:
    def __init__(self, original, window, guard, call, ref, binding):
        self.socket, self.window, self.guard, self.call = original, window, guard, call
        self.ref, self.binding = ref, binding
        self.row = None
        self.revoked = False

    def check(self):
        if (_ACTION.get() is not self.call or self.guard._accepted is not self.call.req
                or self.guard._inv.call["invocation_ref"] != self.ref or self.guard.binding != self.binding
                or self.guard.bridge_request(self.window.peer) is False):
            raise PermissionError("fixed_arm_action_not_current")

    def connect(self, address):
        if address != self.window.address or self.row is not None:
            raise PermissionError("fixed_arm_stream_address_changed")
        self.check()
        inode = _inode(self.socket)
        now = monotonic_ns()
        row = dict(schema=_SCHEMA, binding=self.binding, invocation_ref=self.ref, action=self.call.req.action,
                   hand=self.call.req.hand, peer=list(self.window.peer), window=self.window.identity,
                   address=address, stream=uuid4().hex, client_inode=inode, opened_ns=now,
                   sequence=0, stamp_ns=now, op=None)
        self.window.write(row, first=True)
        self.row = row
        return self.socket.connect(address)

    def sendall(self, data):
        if (self.row is None or _ACTION.get() is not self.call or type(data) is not bytes
                or not data.endswith(b"\n") or data.count(b"\n") != 1):
            raise PermissionError("fixed_arm_stream_context_required")
        request = json.loads(data)
        op = _op(request, self.call.req.hand, self.call.req.action)
        if op is None:
            raise PermissionError("fixed_arm_stream_op_rejected")
        if op != f"hold_{self.call.req.hand}":
            try:
                self.check()
                now = monotonic_ns()
                if (self.revoked or not _fresh(now, self.row["stamp_ns"])
                        or _inode(self.socket) != self.row["client_inode"]):
                    raise PermissionError("fixed_arm_stream_expired")
                self.row = dict(self.row, sequence=self.row["sequence"] + 1, stamp_ns=now, op=op,
                                packet_sha256=_packet(request))
                self.window.write(self.row)
            except BaseException:
                self.revoked = True
                self.window.drop(self.row)
                raise
        try:
            return self.socket.sendall(data)
        except BaseException:
            self.revoked = True
            self.window.drop(self.row)
            raise

    def __enter__(self):
        self.socket.__enter__()
        return self

    def __exit__(self, *exc):
        if self.row is not None:
            self.window.drop(self.row)
        return self.socket.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self.socket, name)


def service_bridge(original_bridge, *, guard, folder, peer):
    """Compose the original @contextmanager client for a current Actions context."""
    bridge = original_bridge.__wrapped__
    original = bridge.__globals__
    api, address = original["socket"], original["ADDR"]
    window = _Window(folder, peer, address)

    @contextmanager
    def protected(real, side=None):
        call = _ACTION.get()
        if (real is not True or call is None or side not in ("left", "right") or side != call.req.hand
                or call.req.action not in ("grasp", "place") or guard._accepted is not call.req):
            raise PermissionError("fixed_arm_action_context_required")
        ref, binding = guard._inv.call["invocation_ref"], guard.binding
        if not (isinstance(ref, str) and _ID.fullmatch(ref) and isinstance(binding, str) and _HEX64.fullmatch(binding)):
            raise PermissionError("fixed_arm_invocation_unbound")

        def sockets(family):
            if family != api.AF_UNIX:
                raise PermissionError("fixed_arm_stream_factory_rejected")
            return _ServiceStream(api.socket(family), window, guard, call, ref, binding)

        private = dict(original, socket=SimpleNamespace(socket=sockets, AF_UNIX=api.AF_UNIX))
        clone = FunctionType(bridge.__code__, private, bridge.__name__, bridge.__defaults__, bridge.__closure__)
        with contextmanager(clone)(real, side) as call_arm:
            yield call_arm

    return protected


class _ArmProof:
    def __init__(self, window):
        self.window = window
        self.peer, self.address = window.peer, window.address
        self._binding = self._hand = None
        self._children = {}
        self._seen = set()
        self._engaged = set()
        self._moved = set()
        self._released = False

    def admit(self, connection):
        server = _inode(connection)
        client = _paired_client(_ss(), self.address, server, accepted=connection)
        if _inode(connection) != server:
            raise PermissionError("fixed_arm_stream_changed")
        row = self.window.read(client, opening=True)
        now = monotonic_ns()
        if (row.get("schema") != _SCHEMA or row.get("peer") != list(self.peer)
                or row.get("window") != self.window.identity or row.get("address") != self.address
                or row.get("client_inode") != client or not _fresh(now, row.get("opened_ns"))
                or not _fresh(now, row.get("stamp_ns")) or row["stamp_ns"] < row["opened_ns"]
                or row.get("hand") not in ("left", "right") or row.get("action") not in ("grasp", "place")
                or not isinstance(row.get("binding"), str) or not _HEX64.fullmatch(row["binding"])
                or not isinstance(row.get("invocation_ref"), str) or not _ID.fullmatch(row["invocation_ref"])
                or not isinstance(row.get("stream"), str) or not re.fullmatch(r"[0-9a-f]{32}", row["stream"])
                or type(row.get("sequence")) is not int or row["sequence"] != 0
                or row.get("op") is not None or row["stamp_ns"] != row["opened_ns"]):
            raise PermissionError("fixed_arm_stream_unconfirmed")
        action, ref = row["action"], row["invocation_ref"]
        if (row["stream"] in self._seen or self._binding not in (None, row["binding"])
                or self._hand not in (None, row["hand"]) or self._children.get(action, ref) != ref
                or (action == "place" and ("grasp" not in self._children or self._children["grasp"] == ref))
                or (action == "grasp" and "place" in self._children)):
            raise PermissionError("fixed_arm_stream_scope_changed")
        self._seen.add(row["stream"])
        self._binding, self._hand = row["binding"], row["hand"]
        self._children[action] = ref
        return SimpleNamespace(server=server, scope={k: row[k] for k in _SCOPE},
                               sequence=0, stamp_ns=row["opened_ns"])

    @staticmethod
    def hold(admission, request):
        return _op(request, admission.scope["hand"], admission.scope["action"]) == f"hold_{admission.scope['hand']}"

    def check(self, connection, admission, request):
        if _inode(connection) != admission.server:
            raise PermissionError("fixed_arm_stream_changed")
        action = admission.scope["action"]
        op = _op(request, admission.scope["hand"], action)
        if op is None:
            raise PermissionError("fixed_arm_stream_op_rejected")
        if self.hold(admission, request):
            return
        row = self.window.read(admission.scope["client_inode"])
        now = monotonic_ns()
        if (any(row.get(k) != v for k, v in admission.scope.items()) or row.get("op") != op
                or row.get("packet_sha256") != _packet(request)
                or type(row.get("sequence")) is not int or row["sequence"] != admission.sequence + 1
                or not _fresh(now, row.get("stamp_ns")) or not _fresh(now, admission.stamp_ns)
                or row["stamp_ns"] < admission.stamp_ns):
            raise PermissionError("fixed_arm_stream_step_unconfirmed")
        # Engage is once per child, not once per stream. Grasp uses two
        # streams for approach and the tracked final reach. Only the place
        # child can return control, after its own motion on this connection.
        verb = op.split("_", 1)[0]
        if self._released and verb != "state":
            raise PermissionError("fixed_arm_already_released")
        if verb == "engage":
            if (not admission.sequence or action in self._engaged
                    or (action == "place" and "grasp" not in self._moved)):
                raise PermissionError("unexpected_fixed_engagement")
            self._engaged.add(action)
        elif verb == "move":
            if action not in self._engaged:
                raise PermissionError("fixed_engagement_required")
            admission.moved = True
            self._moved.add(action)
        elif verb == "release":
            if not getattr(admission, "moved", False):
                raise PermissionError("premature_fixed_release")
            self._released = True
        admission.sequence, admission.stamp_ns = row["sequence"], row["stamp_ns"]


def arm_proof(*, folder, peer, address):
    """Construct the driver-side proof for this unique, private window directory."""
    return _ArmProof(_Window(folder, peer, address))
