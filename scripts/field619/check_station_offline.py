"""Preflight the pinned health client and Linux peer checks without a listener.

Only the explicit Linux check creates one throwaway socketpair. No messages
cross it. The original skill handler consumes BytesIO, never a real socket.
"""
from contextlib import redirect_stderr
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from scene_memory.v6_log import _require
from .fixed_client import SOURCES, _read, _stream_pair


def health_client(base, response, *, skill_present=True):
    """Exercise health.py check('web') with only HTTP and path presence replaced."""
    name = "g1config/health.py"
    source = _read(base, name, SOURCES[name])
    namespace = dict(__name__="offline_health", __file__=str(base / name))
    exec(compile(source, namespace["__file__"], "exec", dont_inherit=True), namespace)
    trace = []

    def open_page(url, timeout):
        _require(url == "http://127.0.0.1:18766/" and timeout == 2, "unexpected_health_target")
        _require(response.status_code == 200, "fixed_health_http_failed")
        trace.append("root")
        return BytesIO(response.body)

    class Endpoint:
        def __init__(self, root):
            _require(root == str(base / "grasp"), "unexpected_skill_root")

        def __truediv__(self, filename):
            _require(filename == ".skills.sock", "unexpected_skill_endpoint")
            return self

        def is_socket(self):
            trace.append("skill")
            return skill_present

    namespace.update(os=NS(environ={"DEX_ROOT": str(base / "grasp")}), socket=None,
                     Path=Endpoint, build_opener=lambda _: NS(open=open_page))
    namespace["check"]("web")
    _require(trace == ["root", "skill"], "incomplete_stock_web_health")


def handler_rejections(skills, *, credentials=None):
    """A valid request with no authorization must never reach Actions.run."""
    cls = skills.RequestHandlerClass

    def refused(payload, reason):
        handler = cls.__new__(cls)
        handler.server = skills
        handler.rfile = BytesIO(json.dumps(payload).encode() + b"\n")
        handler.wfile = BytesIO()
        handler.connection = NS(getsockopt=credentials, shutdown=lambda _: None)
        with redirect_stderr(StringIO()) as diagnostics:
            handler.handle()
        _require(json.loads(handler.wfile.getvalue()) == dict(
            status="failed", finished=True, verified=False, error=reason), "unexpected_skill_reply")
        return diagnostics.getvalue()

    refused(dict(action="release_for_navigation"), "fixed_navigation_excluded")
    if credentials is not None:
        denial = refused(dict(action="grasp", hand="right", method="auto", frame=1, x=1, y=1),
                          "fixed_request_not_admitted")
        _require("stage=request code=unregistered_fixed_request " in denial,
                 "unexpected_skill_admission_stage")


def _peer_check(rows, address, first, second, accepted):
    _require(_stream_pair(rows, address, first, second, accepted=accepted) == (first, second),
             "unexpected_private_pair")
    try:
        _stream_pair(rows, address, first + 1, second, accepted=accepted)
    except ValueError as exc:
        if str(exc) == "fixed_connection_unconfirmed":
            return
        raise
    raise ValueError("wrong_private_peer_accepted")


def check(base, folder):
    """For the isolated Linux launcher only. Process-wide restrictions remain set."""
    from .station_check import _restrict

    _require(sys.platform == "linux" and base == Path.home() / "robot", "linux_station_required")
    # No station import or external code before the socket and subprocess ban.
    with TemporaryDirectory(dir="/tmp", prefix="619-peer-") as temp:
        address = str(Path(temp) / "private.sock")
        client, accepted = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        with client, accepted:
            accepted.bind(address)
            _require(accepted.getsockname() == client.getpeername() == address,
                     "private_peer_address_changed")
            first, second = (os.fstat(s.fileno()).st_ino for s in (client, accepted))
            rows = subprocess.check_output(["/usr/bin/ss", "-Hxn"], timeout=.2, text=True)
            blocked = _restrict()
            _peer_check(rows, address, first, second, accepted)
            from .fixed_assembly import assembly
            report = assembly(base, folder, credentials=accepted.getsockopt)
    _require(not blocked, "unexpected_station_assembly_access")
    return dict(report, private_pair_checked=True, private_pair_bytes_sent=0,
                private_peer_mismatch_refused=True, audit_blocks=blocked)
