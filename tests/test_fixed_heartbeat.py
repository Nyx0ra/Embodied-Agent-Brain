"""Exercise the keeper's rotating proof at both live consumers, without a controller."""
import json
import os
from types import SimpleNamespace

import pytest

from scripts.field619 import fixed_driver as driver, fixed_window as window, fixed_heartbeat as live


@pytest.fixture
def heartbeat(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    current = root / "current.json"
    keeper = dict(pid=os.getppid(), process_ticks=10)
    bridge = dict(pid=14, process_ticks=20)
    common = dict(keeper=keeper, keeper_fds={"arm": 11}, locks={"arm": 42}, ref="round",
                  clock_id="boot", body_mode="WRITE")
    startup = dict(common, receiver=[12, root.stat().st_uid, 10],
                   directory=[root.stat().st_dev, root.stat().st_ino])
    proof = dict(common, bridge=bridge, backup=dict(pid=13, process_ticks=10),
                 body_other_readers=[], nav_absent_from_bridge=True, status="shared_with_bridge",
                 started_s=1., sampled_s=1.01)
    current.write_text(json.dumps(proof))
    current.chmod(0o600)
    root.chmod(0o700)
    if os.name == "nt":
        # NTFS doesn't expose POSIX permission bits or effective UIDs.
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        monkeypatch.setattr(window, "_private", lambda _: startup["directory"])
        monkeypatch.setattr(driver, "stat", SimpleNamespace(S_IMODE=lambda _: 0o700))

        def metadata(fd):
            info = os.fstat(fd)
            row = _links(info, info.st_nlink)
            row.st_mode &= ~0o022
            return row

        monkeypatch.setattr(live, "os", SimpleNamespace(
            geteuid=os.geteuid, O_RDONLY=os.O_RDONLY | os.O_BINARY,
            O_NOFOLLOW=0, O_CLOEXEC=0, O_NONBLOCK=0, open=os.open, read=os.read,
            close=os.close, fstat=metadata))
    monkeypatch.setattr(window, "now_peer", lambda pid: (pid, os.geteuid(), 10))
    monkeypatch.setattr(driver, "_ticks", lambda _: 10)
    for module in (window, driver):
        monkeypatch.setattr(module, "monotonic", lambda: 1.1)
    return root, startup, bridge, proof


def _links(info, count):
    return SimpleNamespace(**{key: count if key == "st_nlink" else getattr(info, key)
                              for key in dir(info) if key.startswith("st_")})


@pytest.mark.parametrize("consumer", ["receiver", "driver"])
def test_rotation_during_metadata_lookup_does_not_stop_a_valid_window(heartbeat, monkeypatch, consumer):
    root, startup, bridge, proof = heartbeat
    fstat = live.os.fstat
    seen = []

    def metadata(info):
        # Linux can return a detached inode after lookup raced with os.replace.
        if not seen:
            seen.append(True)
            return _links(info, 0)
        return info

    monkeypatch.setattr(live.os, "fstat", lambda fd: metadata(fstat(fd)))
    if consumer == "receiver":
        assert window.keeper_live(root, startup, bridge=bridge) == proof
    else:
        assert driver._live(root, startup, bridge) is True
    assert seen


def test_current_skips_detached_bytes_and_limits_churn(heartbeat, monkeypatch):
    root, _, _, proof = heartbeat
    real = live.os.fstat
    count = 0

    def rotated(fd):
        nonlocal count
        count += 1
        return _links(real(fd), 0) if count <= 3 else real(fd)

    monkeypatch.setattr(live.os, "fstat", rotated)
    assert live.read_current(root) == proof
    monkeypatch.setattr(live.os, "fstat", lambda fd: _links(real(fd), 0))
    with pytest.raises(ValueError, match="rotation_unresolved"):
        live.read_current(root)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX replacement of an open file")
@pytest.mark.parametrize("at", [1, 2])
def test_real_rotation_discards_the_old_inode(heartbeat, monkeypatch, at):
    root, _, _, proof = heartbeat
    expected = dict(proof, sampled_s=1.02)
    pending = root / ".renewing"
    pending.write_text(json.dumps(expected))
    pending.chmod(0o600)
    real = live.os.fstat
    calls = 0

    def rotate(fd):
        nonlocal calls
        calls += 1
        if calls == at:
            os.replace(pending, root / "current.json")
            assert real(fd).st_nlink == 0
        return real(fd)

    monkeypatch.setattr(live.os, "fstat", rotate)
    assert live.read_current(root) == expected


@pytest.mark.parametrize("consumer", ["receiver", "driver"])
@pytest.mark.parametrize("change", ["expired", "future", "wrong_keeper", "wrong_bridge", "stop"])
def test_replacement_does_not_authorize_invalid_proof(heartbeat, monkeypatch, consumer, change):
    root, startup, bridge, proof = heartbeat
    proof.update({"expired": {"started_s": 0.8}, "future": {"sampled_s": 1.2},
                  "wrong_keeper": {"keeper": dict(pid=555, process_ticks=10)},
                  "wrong_bridge": {"bridge": None}, "stop": {}}[change])
    (root / "current.json").write_text(json.dumps(proof))
    real = live.os.fstat
    seen = []

    def rotate(fd):
        info = real(fd)
        if not seen:
            seen.append(True)
            if change == "stop":
                (root / "stop.request").touch()
            return _links(info, 0)
        return info

    monkeypatch.setattr(live.os, "fstat", rotate)
    with pytest.raises((ValueError, RuntimeError)):
        if consumer == "receiver":
            window.keeper_live(root, startup, bridge=bridge)
        else:
            driver._live(root, startup, bridge)
    assert seen


@pytest.mark.parametrize("issue", ["hardlink", "permissions", "owner", "size", "mutated"])
def test_untrusted_or_changed_current_fails_closed(heartbeat, monkeypatch, issue):
    root = heartbeat[0]
    real = live.os.fstat
    calls = []

    def changed(fd):
        calls.append(True)
        info = _links(real(fd), 1)
        if issue == "mutated" and len(calls) == 2:
            info.st_mtime_ns += 1
        elif len(calls) == 1:
            if issue == "hardlink":
                info.st_nlink = 2
            elif issue == "permissions":
                info.st_mode |= 0o020
            elif issue == "owner":
                info.st_uid += 1
            elif issue == "size":
                info.st_size = 0
        return info

    monkeypatch.setattr(live.os, "fstat", changed)
    with pytest.raises(ValueError, match="(untrusted|changed)_keeper_current"):
        live.read_current(root)
