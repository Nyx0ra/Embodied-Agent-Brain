"""Private foreground child of the separately authorized 619 keeper.

Never import a driver or touch a controller on import. This module is loaded
in the original tv_1.5 environment. Do not import the host/model stack here.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys
from time import monotonic, sleep

from .fixed_arm_gate import build_guarded_drive
from .fixed_arm_stream import arm_proof
from .fixed_heartbeat import read_current
from .fixed_launch import InheritedBridgePort


def _expect(ok):
    if not ok:
        raise RuntimeError("fixed_foreground_provenance_required")


def _ticks(pid):
    proc = Path("/proc") / str(pid)
    raw = (proc / "stat").read_bytes()
    head, sep, rest = raw.rpartition(b") ")
    values = rest.split()
    _expect(proc.stat().st_uid == os.geteuid() and sep and head.startswith(f"{pid} (".encode())
            and values[0] not in (b"Z", b"X", b"x") and int(values[19]) > 0)
    return int(values[19])


def _read(path):
    info = path.lstat()
    _expect(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and info.st_uid == os.geteuid() and not info.st_mode & 0o022 and 0 < info.st_size <= 65536)
    return json.loads(path.read_bytes())


def _bind_fds(original):
    # These descriptors were inherited through pass_fds, never re-opened.
    for role, target in (("arm", 7), ("body", 8)):
        parent_fd = original["keeper_fds"][role]
        info = os.fstat(parent_fd)
        _expect(type(parent_fd) is int and parent_fd > 8 and stat.S_ISREG(info.st_mode)
                and [os.major(info.st_dev), os.minor(info.st_dev), info.st_ino] == original["locks"][role]["path_device"])
        try:
            os.fstat(target)
        except OSError as exc:
            import errno
            _expect(exc.errno == errno.EBADF)
        else:
            raise RuntimeError("foreground_fd_already_in_use")
        os.dup2(parent_fd, target, inheritable=False)
        os.close(parent_fd)


def _live(folder, original, bridge):
    blocked = ("interrupted.json", "revoked.json", "release-request.json", "released.json", "exit.json",
               "stop.request", "lock-backup-hold.json", "lock-backup-close.json")
    _expect(not any(os.path.lexists(folder / name) for name in blocked))
    process = original["keeper"]
    peer = original["receiver"]
    info = folder.lstat()
    _expect([info.st_dev, info.st_ino] == original["directory"] and info.st_uid == os.geteuid()
            and stat.S_IMODE(info.st_mode) == 0o700 and folder.resolve() == folder
            and os.getppid() == process["pid"] and _ticks(process["pid"]) == process["process_ticks"]
            and _ticks(peer[0]) == peer[2] and peer[1] == os.geteuid())
    row = read_current(folder)
    _expect(not any(os.path.lexists(folder / name) for name in blocked))
    _expect(_ticks(row["backup"]["pid"]) == row["backup"]["process_ticks"]
            and all(row.get(key) == original[key] for key in ("keeper", "keeper_fds", "locks", "ref", "clock_id"))
            and row["bridge"] == bridge and row["nav_absent_from_bridge"] is True
            and row["status"] == "shared_with_bridge" and row["body_other_readers"] == []
            and original["body_mode"] == row["body_mode"] == "WRITE"
            and row["started_s"] <= row["sampled_s"] <= monotonic() <= row["started_s"] + .25)
    return True


def child(folder):
    home = Path.home()
    release = Path(__file__).resolve().parents[2]
    parent = home / "agent/station"
    dex = home / "robot/grasp"
    _expect(folder.parent == parent / "operator-windows" and folder.resolve() == folder
            and release.parent == parent and sys.stdin.isatty() and os.tcgetpgrp(0) == os.getpgrp()
            and Path.cwd() == dex and not os.path.lexists(dex / ".arm.sock")
            and Path(sys.executable).resolve() == (home / "anaconda3/envs/tv_1.5/bin/python").resolve())
    original = _read(folder / "keeper.json")
    _expect(original["keeper"] == dict(pid=os.getppid(), process_ticks=_ticks(os.getppid()))
            and original["clock_id"] == sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()[:16]
            and original["manifest"] == sha256((release / "installed.json").read_bytes()).hexdigest())
    _bind_fds(original)
    port = InheritedBridgePort(original["direct"])
    bridge = dict(pid=os.getpid(), process_ticks=_ticks(os.getpid()))
    # Publish the new FD table only after both transfers. The parent does
    # not treat its initial shell process as a ready driver.
    mapped = folder / ".mapping"
    with mapped.open("x", encoding="ascii") as file:
        json.dump(dict(bridge, ref=original["ref"]), file)
    _expect(not os.path.lexists(folder / "mapped.json"))
    os.rename(mapped, folder / "mapped.json")
    deadline = monotonic() + 2
    while not (folder / "current.json").is_file():
        _expect(monotonic() < deadline)
        sleep(.01)
    _live(folder, original, bridge)
    for name, expected in original["driver_files"].items():
        path = home / "robot" / name
        _expect(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == expected)
    from control import drive
    import importlib.util
    sdk = importlib.util.find_spec("unitree_sdk2py")
    _expect(sdk is not None and Path(sdk.origin).resolve().parent ==
            home / "vendor/robot/unitree_sdk2_python/unitree_sdk2py")
    _expect(Path(drive.__file__).resolve() == dex / "control/drive.py" and drive.ARM_SOCKET == dex / ".arm.sock")
    peer = tuple(original["receiver"])
    protected = build_guarded_drive(drive, allowed_peer=peer, port=port,
                                    live=lambda: _live(folder, original, bridge),
                                    proof=arm_proof(folder=folder, peer=peer, address=drive.ADDR))
    _live(folder, original, bridge)
    ready = folder / ".bridge-ready"
    with ready.open("x", encoding="ascii") as file:
        json.dump(dict(bridge, ref=original["ref"], gate_installed=True, keeper=original["keeper"]), file)
        file.flush()
        os.fsync(file.fileno())
    _expect(not os.path.lexists(folder / "bridge.json"))
    os.rename(ready, folder / "bridge.json")
    _live(folder, original, bridge)
    protected()


if __name__ == "__main__":
    _expect(len(sys.argv) == 2)
    child(Path(sys.argv[1]))
