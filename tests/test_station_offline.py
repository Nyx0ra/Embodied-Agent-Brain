"""Field regressions for the missing Web root and hidden AF_UNIX peer path."""
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS

import pytest

from scene_memory.fixed_guard import FixedGuard
from scripts.field619 import check_station_offline as offline
from scripts.field619 import fixed_admission, fixed_arm_stream, fixed_assembly, fixed_service


@pytest.fixture
def base():
    root = os.environ.get("FIXED_619_STATION_SOURCE")
    if not root:
        pytest.skip("requires the reviewed 619 snapshot")
    return Path(root).resolve(strict=True)


def test_stock_health_checks_root_content_and_skill_presence_without_network(base):
    page = NS(status_code=200, body=b"619 fixed receiver")
    offline.health_client(base, page)
    with pytest.raises(ValueError, match="fixed_health_http_failed"):
        offline.health_client(base, NS(status_code=404, body=b"not found"))
    with pytest.raises(ValueError, match="无页面内容"):
        offline.health_client(base, NS(status_code=200, body=b""))
    with pytest.raises(ValueError, match="请启用 Web"):
        offline.health_client(base, page, skill_present=False)


def test_real_handler_rejects_unarmed_request_for_the_right_reason(base, tmp_path, monkeypatch):
    _, deps = fixed_assembly._dependencies(base)
    deps["actions", 1] = fixed_service.private_module(base, "skills.actions", deps)
    handler = fixed_service.private_module(base, "skills.service", deps).Handler
    peer = (11, 12, 13)
    guard = FixedGuard(reservation=fixed_assembly._closed, sender=peer, listener=peer,
                       journal=tmp_path, stream_pair=fixed_assembly._closed)
    skills = NS(RequestHandlerClass=fixed_admission.guarded_handler(handler, guard),
                actions=NS(run=fixed_assembly._closed), stopping=Event())
    monkeypatch.setattr(fixed_admission, "peer_identity", lambda c: c.getsockopt())
    offline.handler_rejections(skills)
    offline.handler_rejections(skills, credentials=lambda: peer)
    with pytest.raises(ValueError, match="unexpected_skill_admission_stage"):
        offline.handler_rejections(skills, credentials=fixed_assembly._closed)
    assert guard.phase == "new"


def test_offline_pair_detects_hidden_peer_with_verified_accepted_endpoint(monkeypatch):
    path = "/tmp/private.sock"
    server = NS(getsockname=lambda: path)
    monkeypatch.setattr(fixed_arm_stream, "_inode", lambda endpoint: 19 if endpoint is server else 20)
    rows = f"u_str ESTAB 0 0 * 17 * 19\nu_str ESTAB 0 0 {path} 19 * 17\n"
    offline._peer_check(rows, path, 17, 19, server)
    with pytest.raises(ValueError, match="fixed_connection_unconfirmed"):
        offline._peer_check(rows, path, 17, 19, NS(getsockname=lambda: path))
    with pytest.raises(ValueError, match="fixed_connection_unconfirmed"):
        offline._peer_check(rows.replace("* 17 * 19", "* 17 * 20"), path, 17, 19, server)


def test_linux_precheck_closes_pair_and_blocks_io_before_assembly(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from scripts.field619 import station_check

    calls = []

    class Endpoint:
        def __init__(self, inode):
            self.inode = inode

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls.append("close")

        def bind(self, path):
            assert self is accepted and path == address
            calls.append("bind")

        def fileno(self):
            return self.inode

        def getpeername(self):
            return address

        getsockname = getpeername

        def getsockopt(self):
            return self.inode

    def listing(command, *, text, timeout):
        assert command == ["/usr/bin/ss", "-Hxn"] and timeout == .2 and text
        calls.append("ss")
        return f"u_str ESTAB 0 0 * 17 {address} 19\nu_str ESTAB 0 0 {address} 19 * 17\n"

    def assemble(base, folder, *, credentials):
        assert base == Path.home() / "robot" and folder == tmp_path and credentials() == 19
        calls.append("assembly")
        return {"sent": False}

    address = str(tmp_path / "private.sock")
    client, accepted = Endpoint(17), Endpoint(19)
    monkeypatch.setattr(offline, "sys", NS(platform="linux"))
    monkeypatch.setattr(offline, "TemporaryDirectory", lambda **kw: nullcontext(tmp_path))
    monkeypatch.setattr(offline, "socket", NS(AF_UNIX=1, SOCK_STREAM=1, socketpair=lambda *_: (client, accepted)))
    monkeypatch.setattr(offline, "subprocess", NS(check_output=listing))
    monkeypatch.setattr(offline, "os", NS(fstat=lambda fd: NS(st_ino=fd)))
    monkeypatch.setattr(station_check, "_restrict", lambda: calls.append("ban") or [])
    monkeypatch.setattr(fixed_assembly, "assembly", assemble)
    result = offline.check(Path.home() / "robot", tmp_path)
    assert calls == ["bind", "ss", "ban", "assembly", "close", "close"]
    assert result["private_pair_checked"] and result["private_peer_mismatch_refused"]
    assert not result["sent"] and result["private_pair_bytes_sent"] == 0
