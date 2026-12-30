"""Run the pinned DexHand CLI in the fixed host, with one private first-write guard.

Never execute commands.py (its offline-arm branch can start a controller).
The CLI's own parser, request type, connect, heartbeat, reply and exit status
are retained. No process-wide import, socket, print or path changes. The
workstation command has only the terminal, disconnected inspection path.
"""
import builtins
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import stat
import struct
import subprocess
from types import SimpleNamespace

from scene_memory import fixed_trial as fx
from scene_memory.field_cup_return import _identity, _owner
from scene_memory.fixed_guard import FixedGuard
from scene_memory.fixed_sender import FixedInvocation, check_service_reply
from scene_memory.fixed_transfer import check_reservation
from scene_memory.v6_log import _require
from .check_fixed import SOURCES, source_check
from .fixed_admission import fixed_web, guarded_actions, guarded_handler, guarded_session
from .read_status import workstation_clock_id


# These files determine the Python/ROOT, role locks and socket used by the
# reviewed caller. Read bytes only. Never source a shell profile or local.env.
CALLER = {
    "grasp/run.sh": "0e9414cbfe373d70e1b28dc40be1641c933dfd583edd2436e609cbebae67456b",
    "grasp/skills/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "grasp/settings.py": "3ab30b49b55e79e29e604d5ef01e8c2f72db4cccf950418172fab8ddfa09fdd4",
    "grasp/session.py": "f80f83aa5f448fd50db6c2ce66383936a5273d07853c12f487a53d36ae970b18",
    "grasp/server.py": "47f22a2b009978d6da073fcd10dae3644360aeeec059e7ed2f9529a6d6a447e3",
    "grasp/planning/surface.py": "7b4af7944ba2465ad4b7cb9c52b896cfc4fa5152d68df41252762e763aee86c9",
    "grasp/camera/stream.py": "5d8d3098ce98fa20f4bd43b5764d0b147d9d117a2eaa36ac03dbc1e580fe8e0b",
    "grasp/camera/rgbd.py": "e4347b4daa72b28f28116e1f6ffc1c9ca25ed5ea8aaa5551214484f5b4ab93ab",
    "g1config/resources.sh": "f77defcf3e2eff50ee5d1a302f0612942dd27ed4c21cbd6095edf6ef5be39be0",
    "g1config/G1Skills/configs/env.sh": "c4a65a04b7ebab648414a1209b1234c4696145ac211d696ed291ab76a8b546f4",
}


def _station_root():
    return Path.home() / "robot"


def _listener(path, pid):
    info = path.lstat()
    proc = Path("/proc") / str(pid)
    ticks = (proc / "stat").read_bytes().rsplit(b") ", 1)[-1].split()[19]
    args = (proc / "cmdline").read_bytes().split(b"\0")
    dedicated = args[1:] == [b"-s", b"-B", b"-u", b"-m", b"scripts.field619.fixed_station", b"--receiver", b""]
    stock = any(args[i:i+2] == [b"-m", b"server"] for i in range(len(args))) and b"--skills" in args
    _require(path.resolve() == path and stat.S_ISSOCK(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
             and proc.stat().st_uid == info.st_uid == os.geteuid() and ticks.isdigit()
             and (proc / "cwd").resolve() == path.parent
             and (proc / "exe").resolve() == (path.parent / "env/runtime/bin/python").resolve()
             and (stock or dedicated),
             "unconfirmed_skill_listener")
    return dict(pid=pid, uid=info.st_uid, process_ticks=int(ticks),
                socket_id=[info.st_dev, info.st_ino, info.st_ctime_ns])


def listener_identity():
    """Only inspect the listener already reported by the kernel. No probing."""
    path = _station_root() / "grasp/.skills.sock"
    _require(path.is_socket() and not path.is_symlink(), "skill_listener_absent")
    pid = _owner(path)
    row = _listener(path, pid)
    _require(_owner(path) == pid and _listener(path, pid) == row, "skill_listener_changed")
    return row


def _stream_pair(rows, path, source, target, *, accepted=None):
    """ss -Hxn provides both endpoint inode numbers, unlike SO_PEERCRED."""
    from .fixed_arm_stream import _paired_client

    _require(all(type(n) is int and n > 0 for n in (source, target)) and source != target,
             "fixed_connection_unconfirmed")
    try:
        actual = _paired_client(rows, str(path), target, accepted=accepted)
    except PermissionError as exc:
        raise ValueError("fixed_connection_unconfirmed") from exc
    _require(actual == source, "fixed_connection_unconfirmed")
    return source, target


def connected_stream(client, accepted):
    """For a co-resident receiver only. Never connect, bind or write a probe."""
    def inode(sock):
        info = os.fstat(sock.fileno())
        _require(stat.S_ISSOCK(info.st_mode), "fixed_connection_unconfirmed")
        return info.st_ino

    path = _station_root() / "grasp/.skills.sock"
    first = inode(client), inode(accepted)
    rows = subprocess.check_output(["/usr/bin/ss", "-Hxn"], timeout=.2, text=True)
    _require(client.getpeername() == accepted.getsockname() == str(path),
             "fixed_connection_address_changed")
    pair = _stream_pair(rows, path, *first, accepted=accepted)
    _require(first == (inode(client), inode(accepted)), "fixed_connection_changed")
    return pair


class ReceiverBindings:
    """Composition points for an approved service owner. No instance startup.

    The original serve() hardcodes Handler and yields no server object. Its
    standalone process cannot satisfy this contract or share the host guard.
    """
    def __init__(self, guard, *, session_cls, actions_cls, handler_cls):
        self.guard = guard
        self.Session = guarded_session(session_cls, guard)
        self.Actions = guarded_actions(actions_cls, guard)
        self.Handler = guarded_handler(handler_cls, guard)
        self._web = self._session = None
        self._installed = None

    def web(self, app, session):
        _require(self._web is None and type(session) is self.Session, "fixed_session_required")
        self._web, self._session = fixed_web(app, self.guard), session
        return self._web

    def check(self, guard, web_server, skills_server):
        _require(self.guard is guard and self._web is not None and web_server.config.app is self._web
                 and skills_server.RequestHandlerClass is self.Handler
                 and type(skills_server.actions) is self.Actions and skills_server.actions.session is self._session
                 and not skills_server.stopping.is_set()
                 and skills_server.server_address == str(_station_root() / "grasp/.skills.sock"),
                 "fixed_receiver_not_installed")
        current = (web_server, skills_server, skills_server.actions)
        if self._installed is None:
            self._installed = current
        _require(all(a is b for a, b in zip(current, self._installed)), "fixed_receiver_changed")


class ExistingSkillOwner:
    """Pin the original CLI to the exact installed receiver and keeper."""
    def _interfaces(self):
        _require(type(self._exclusion) is FixedGuard and self._exclusion is self.adapter._guard
                 and self._exclusion.stream_pair is connected_stream and self.listener.get("pid") == os.getpid()
                 and self._exclusion.same_process(self.listener) and type(self._bindings) is ReceiverBindings,
                 "stock_listener_has_no_fixed_guard")
        from .fixed_window import StationWindow
        window = self._exclusion.managed
        _require(type(window) is StationWindow and window.request["purpose"] == "transfer"
                 and self.adapter.trial.managed is window
                 and window.receiver.bindings is self._bindings and window.receiver.skills is self._servers[1]
                 and window.receiver.web is self._servers[0], "independent_window_required")
        window.check_receiver()
        self._bindings.check(self._exclusion, *self._servers)
        import socket
        import select
        return socket, select.select

    def __init__(self, run, *, bindings=None, web_server=None, skills_server=None):
        self.adapter = run.adapter
        self._bindings, self._servers = bindings, (web_server, skills_server)
        _require(run.stage == "external" and callable(self.adapter.station_exclusion),
                 "workstation_exclusion_required")
        self.approval = self.adapter.current_approval()
        self._exclusion = self.adapter.station_exclusion
        self.listener = listener_identity()
        self._api, self.select = self._interfaces()
        self.AF_UNIX, self.socket = self._api.AF_UNIX, self._api.socket

    def check_before_connect(self, inv, client):
        trial = inv.trial
        path = _station_root() / "grasp"
        _require(self.adapter is inv.adapter and self.approval == self.adapter.current_approval()
                 and self.adapter.active_controllers() == [] and client.clock is workstation_clock_id
                 and client.clock() == trial.meta["clock_id"] and trial.root == path
                 and client.path == str(path / ".skills.sock") and callable(self.adapter.station_exclusion),
                 "different_fixed_sender_call")
        _require(self._exclusion is self.adapter.station_exclusion, "workstation_exclusion_changed")
        if self._bindings is not None:
            _require(inv._guard is self._exclusion, "fixed_guard_disconnected")
            self._bindings.check(self._exclusion, *self._servers)
        window = trial.pending[0]["window"]
        _require(_identity(path / ".arm.sock") == window["bridge_id"]
                 and _listener(Path(client.path), self.listener["pid"]) == self.listener, "skill_listener_changed")
        start = fx.monotonic()
        token = self.adapter.station_exclusion()
        check_reservation(trial.meta, token, fx.bridge_identity(window), start=start, end=fx.monotonic(),
                          previous=trial._exclusion_ref)
        return token["exclusion_ref"]

    def connected_peer(self, peer, path):
        if self._bindings is not None:
            self._bindings.check(self._exclusion, *self._servers)
        raw = peer.getsockopt(self._api.SOL_SOCKET, self._api.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, _ = struct.unpack("3i", raw)
        _require((pid, uid) == (self.listener["pid"], self.listener["uid"])
                 and _listener(Path(path), pid) == self.listener, "skill_peer_changed")
        return dict(self.listener)


def _read(root, name, expected):
    path = root / name
    _require(path.is_file() and path.resolve() == path and "artifacts" not in path.parts,
             "unexpected_client_path")
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == expected, "unreviewed_sources " + name)
    return raw


def _load(code, imports, **values):
    # The two exact modules have only one relative import and one settings
    # dependency. Resolve both privately without importing neighboring files.
    def private_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (name, level) in imports:
            return imports[name, level]
        _require(level == 0 and name in ("json", "typing", "pydantic", "time", "sys"),
                 "unexpected_client_import")
        return builtins.__import__(name, globals, locals, fromlist, level)

    space = dict(values, __name__="fixed_owner." + Path(code.co_filename).stem,
                 __file__=code.co_filename, __builtins__=dict(vars(builtins), __import__=private_import))
    exec(code, space)
    return SimpleNamespace(**space)


class _Connection:
    """One CLI instance, one child, one first write. No underlying socket in inspection."""
    AF_UNIX = "original_unix_client"

    def __init__(self, inv, call, path, owner, clock):
        self.inv, self.call, self.path = inv, call, path
        self.owner, self.clock = owner, clock
        self.peer = None
        self.listener = None
        self.reply = None
        self.refusal = None
        self.phase = "new"
        self.trace = []

    def socket(self, family):
        _require(self.phase == "new" and family == self.AF_UNIX, "unique_client_connection_required")
        self.phase = "opened"
        if self.owner is not None:
            self.peer = self.owner.socket(self.owner.AF_UNIX)
            _require(self.peer is not None, "missing_original_connection")
        return self

    def __enter__(self):
        if self.peer is not None:
            self.peer.__enter__()
        return self

    def __exit__(self, *args):
        if self.inv._guard is not None and (args[0] is not None or self.reply is None):
            self.inv._guard.fail_closed("fixed_connection_interrupted")
        if self.peer is not None:
            self.peer.__exit__(*args)

    def settimeout(self, seconds):
        _require(self.phase == "opened" and seconds == 3, "unexpected_client_timeout")
        self.phase = "configured"
        if self.peer is not None:
            self.peer.settimeout(seconds)

    def connect(self, path):
        _require(self.phase == "configured" and path == self.path, "unexpected_client_destination")
        self.phase = "connecting"
        self.trace.append("connect" if self.peer is not None else "connect_intercepted")
        if self.peer is not None:
            self.peer.connect(path)
            if isinstance(self.owner, ExistingSkillOwner):
                self.listener = self.owner.connected_peer(self.peer, path)
        self.phase = "connected"

    def sendall(self, data):
        if self.phase == "written":
            _require(data == b".\n", "unexpected_client_second_packet")
            if self.inv._guard is not None:
                self.inv._guard()
            return self.peer.sendall(data)
        _require(self.phase == "connected", "unexpected_client_write")
        self.phase = "checking"
        self.trace.append("first_write_hook")
        actual = dict(self.call, clock_id=self.clock())
        if self.peer is None:
            self.inv.stop_before_write(data, **actual)
            self.phase = "closed"
            raise PermissionError("stopped_before_first_write")
        write = self.peer.sendall
        if self.listener is not None:
            self.inv.bind_connected_peer(self.listener, stream=self.peer)
        try:
            self.inv.before_first_write(data, **actual)
        except ValueError as exc:
            # Only this branch has positive knowledge that the connected
            # client's first write was never called. Keep write() OUTSIDE it.
            if self.listener is not None and type(exc) is ValueError:
                self.phase = "refused"
                self.refusal = dict(reason=str(exc), refused_s=fx.monotonic(), refused_ns=fx.time_ns(),
                                    trace=list(self.trace), wire_sha256=sha256(data).hexdigest(), **actual)
            raise
        write(data)
        self.inv.written()
        self.phase = "written"

    def select(self, readers, writes, errors, delay):
        _require(self.phase == "written" and readers == [self] and not writes and not errors
                 and delay == .15, "unexpected_client_poll")
        return self.owner.select([self.peer], [], [], delay)

    @contextmanager
    def makefile(self, mode):
        _require(self.phase == "written" and mode == "rb", "unexpected_client_read")
        with self.peer.makefile(mode) as stream:
            def read(limit):
                _require(self.reply is None and limit == 65536, "unexpected_client_read")
                line = stream.readline(limit)
                self.reply = (line, fx.time_ns())
                return line
            yield SimpleNamespace(readline=read)


class OriginalClient:
    """Prepare before approval, outside both time-critical selections."""
    @classmethod
    def workstation(cls):
        root = _station_root()
        source_check(root)
        for key, expected in CALLER.items():
            _read(root, key, expected)
        client = cls(root, clock=workstation_clock_id)
        client._site = True
        return client

    def __init__(self, root, *, clock):
        self._site = False
        self.clock = clock
        self.path = str(root / "grasp" / ".skills.sock")
        compiled = {}
        for name in ("protocol", "cli"):
            key = "grasp/skills/" + name + ".py"
            compiled[name] = compile(_read(root, key, SOURCES[key]), str(root / key), "exec",
                                     dont_inherit=True)
        # settings.py defines ROOT as its parent. No camera config import.
        self.protocol = _load(compiled["protocol"], {("settings", 0): SimpleNamespace(ROOT=root / "grasp")})
        _require(str(self.protocol.SOCKET) == self.path, "unexpected_client_destination")
        active = self._active_cli = ContextVar("fixed_client_call")

        def write_output(*values, **options):
            print(*values, **options, file=active.get()[1])

        self._cli = _load(compiled["cli"], {
            ("protocol", 1): self.protocol,
            ("socket", 0): SimpleNamespace(AF_UNIX=_Connection.AF_UNIX,
                                           socket=lambda family: active.get()[0].socket(family)),
            ("select", 0): SimpleNamespace(select=lambda *args: active.get()[0].select(*args)),
        }, print=write_output)

    def _invoke(self, inv, owner):
        _require(isinstance(inv, FixedInvocation), "fixed_invocation_required")
        call = inv.call
        fx._native_request(call)
        inv.check_registration()
        if owner is not None:
            _require(type(self) is OriginalClient and self._site, "original_station_client_required")
            _require(type(owner) is ExistingSkillOwner, "pinned_skill_listener_required")
            inv.reserve_connection(owner.check_before_connect(inv, self))
        wire = _Connection(inv, call, self.path, owner, lambda: self.clock())
        stream = StringIO()
        token = self._active_cli.set((wire, stream))
        try:
            status = self._cli.main(list(call["native_args"]))
        except (Exception, KeyboardInterrupt):
            # A malformed service body can make the original main() fail
            # after printing. Retain that exact output, never synthesize a reply.
            status = None
        finally:
            self._active_cli.reset(token)
        raw = dict(request=call["request"], invocation_ref=call["invocation_ref"],
                   stdout=stream.getvalue().encode("utf-8"), stderr=b"", exit_code=status)
        return raw, wire

    def stop_before_write(self, inv):
        """Consume the callback without constructing or connecting a socket."""
        raw, wire = self._invoke(inv, None)
        # The CLI prints a local failure when the guard raises. It is not a
        # service receipt. Keep it separate even on a rejected timing check.
        action = raw["request"]["action"]
        fx._save(inv.trial.folder, action + "-client-stop.json", dict(
            invocation_ref=raw["invocation_ref"], native_args=wire.call["native_args"],
            trace=wire.trace, exit_code=raw["exit_code"], stdout=raw["stdout"].decode("utf-8"),
            stderr="", sent=False, socket_opened=False, service_reply=False,
            client_sha256=SOURCES["grasp/skills/cli.py"], protocol_sha256=SOURCES["grasp/skills/protocol.py"]))
        if wire.phase != "closed" or raw["exit_code"] != 1:
            inv.trial.pause("client_boundary_not_reached")
            raise ValueError("client_boundary_not_reached")
        return inv.boundary.copy()

    def invoke_owned(self, inv, *, owner):
        """Port for the separately authorized dispatcher. No default transport.

        The owner supplies its original AF_UNIX socket factory and select.
        The CLI still opens exactly its own fixed path. The host rechecks the
        external reservation and child immediately before its first write.
        """
        _require(owner is not None and callable(inv.adapter.station_exclusion),
                 "workstation_exclusion_required")
        raw, wire = self._invoke(inv, owner)
        if (wire.phase == "refused" and wire.reply is None and wire.refusal is not None
                and inv._record_refusal(wire.refusal, raw)):
            raise ValueError(wire.refusal["reason"])
        if wire.reply is not None:
            action, folder = raw["request"]["action"], inv.trial.folder
            line, received = wire.reply
            with (folder / (action + ".line")).open("xb") as f:
                f.write(line)
            fx._save(folder, action + "-service.json", dict(invocation_ref=raw["invocation_ref"],
                     line_sha256=sha256(line).hexdigest(), received_ns=received,
                     stdout_sha256=sha256(raw["stdout"]).hexdigest()))
            try:
                check_service_reply(folder, action, raw["invocation_ref"], raw["stdout"],
                                    sent_ns=inv.trial._dispatch["sent_ns"], completed_ns=fx.time_ns())
            except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
                # Preserve the CLI result via the ordinary quarantine path.
                inv.trial.pause("different_original_service_reply")
            if inv._guard is not None:
                try:
                    inv._guard.reconcile(inv, line)
                except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
                    inv.trial.pause("missing_guarded_service_result")
        return inv.receive_exit(**raw)
