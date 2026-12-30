"""One local, status-only sample of the 619 G1config installation.

Run on the workstation with /usr/bin/python3 -I -B. Works from stdin too.
Only the existing dashboard reads sensor services (camera query is 'status').
Never call run.sh, start a service, probe a control socket, take a lock or
open a controller. Output contains no images, joint angles or credentials.
"""
from base64 import b64encode
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import time


# The 619 deployment has no git metadata. Re-check the actual reader before
# importing it: an upstream change must not silently expand the operations.
READER = {
    "dashboard.py": "67645cd16f28d8eb6c4673549200ed3e9795285edfbc2a18dad92280c6a6745c",
    "health.py": "b0e26963d14ad09b99c077b874c118ced7a05ab8da6ccda2e51228bd560d654f",
}
# Prior resources.sh layout. Only used to check absence during migration.
LEGACY_CARRY = "RealWorldG1/.cache/carry"


def _lock_mode(path, locks):
    """Linux flock inventory by filesystem and inode. No open, test lock or unlock."""
    try:
        st = path.lstat()
        if not path.is_file() or path.is_symlink() or locks is None:
            return "unknown"
    except OSError:
        return "unknown"
    device = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    modes = []
    for line in locks.splitlines():
        cols = line.split()
        waiting = cols[1:2] == ["->"]
        if waiting:
            del cols[1]
        if len(cols) < 6:
            return "unknown"
        try:
            major, minor, inode = cols[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == device:
                if waiting or cols[1:3] != ["FLOCK", "ADVISORY"] or cols[6:] != ["0", "EOF"]:
                    return "unknown"
                int(cols[4])  # A malformed kernel row is not a lock observation.
                modes.append(cols[3])
        except ValueError:
            return "unknown"
    if not modes:
        return "not_observed"
    # A second body reader may be navigation with a different nav.lock root.
    # Two READ rows are not the isolated single-bridge state required here.
    return "shared" if modes == ["READ"] else "exclusive" if modes == ["WRITE"] else "unknown"


def _carry_path(root):
    navigation = root.parent / "RealWorldG1"
    if "G1_NAV_ROOT" in os.environ and Path(os.environ["G1_NAV_ROOT"]) != navigation:
        raise ValueError("unreviewed_navigation_lock_root")
    # The reviewed 28 Dec resources.sh owns both channels, independently
    # of the navigation payload. Never fall back to the former lock tree.
    carry = root / ".carry"
    if "G1_SESSION" in os.environ and Path(os.environ["G1_SESSION"]) != carry:
        raise ValueError("unreviewed_channel_lock_root")
    if carry.resolve() != carry:
        raise ValueError("redirected_navigation_lock_root")
    return carry


def _no_tmux_server(error):
    """A missing default socket and an explicit tmux 'no server' must agree."""
    if (os.name != "posix" or "TMUX" in os.environ or "TMUX_TMPDIR" in os.environ
            or error.returncode != 1 or error.stdout != "" or not isinstance(error.stderr, str)):
        return False
    path = Path("/tmp") / ("tmux-" + str(os.geteuid())) / "default"
    if error.stderr.strip() not in (f"no server running on {path}",
                                    f"error connecting to {path} (No such file or directory)"):
        return False
    try:
        if path.parent.is_symlink():
            return False
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _channel_vetoes(root, carry):
    try:
        sessions = subprocess.run(
            ["/usr/bin/tmux", "list-sessions", "-F", "#{session_name}"],
            capture_output=True, timeout=1, check=True, text=True,
        ).stdout.splitlines()
        name = os.environ.get("G1_HANDOFF_SESSION")
        handoff = name in sessions if name else None
    except subprocess.CalledProcessError as error:
        handoff = False if _no_tmux_server(error) else None
    except (OSError, subprocess.SubprocessError):
        handoff = None
    return dict(
        handoff_session=handoff,
        interlock=any(os.path.lexists(p / "unconfirmed") for p in (root / ".agent-nav", carry)),
        field_pending=not os.path.isabs(os.environ.get("G1_PENDING_FILE", "")) or os.path.lexists(os.environ["G1_PENDING_FILE"]),
    )


def _channels(root):
    carry = _carry_path(root)
    try:
        locks = Path("/proc/locks").read_text(encoding="ascii")
    except OSError:
        locks = None
    return dict(
        body=_lock_mode(Path("/tmp/psi0-sonic-collect.lock"), locks),
        arm=_lock_mode(carry / "arm.lock", locks),
        nav=_lock_mode(carry / "nav.lock", locks),
        **_channel_vetoes(root, carry),
    )


def workstation_clock_id():
    return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()[:16]


def _installation():
    root = Path.home() / "robot" / "g1config"
    dex = root.parent / "grasp"
    if root.resolve() != root or dex.resolve() != dex:
        raise ValueError("unexpected_installation_path")
    for path in (root / ".monitor.sock", root / ".radar.sock", dex / ".camera.sock"):
        if path.is_symlink():
            raise ValueError("redirected_status_socket")
    # Use the deployed sample function, including its 500 ms validity rule.
    # No shell initialization or user environment, especially no service overrides.
    env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", DEX_ROOT=str(dex),
               G1_CAMERA_SOCKET=str(dex / ".camera.sock"))
    return root, env, workstation_clock_id()


def _reader_identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("g1config_status_reader_changed")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _reader_payload(root):
    """Keep the exact reviewed bytes in memory for the child's stdin."""
    sources, identities = {}, {}
    for name, expected in READER.items():
        path = root / name
        identities[path] = identity = _reader_identity(path.lstat())
        with path.open("rb") as stream:
            raw = stream.read(identity[2] + 1)
            if (_reader_identity(os.fstat(stream.fileno())) != identity
                    or _reader_identity(path.lstat()) != identity
                    or sha256(raw).hexdigest() != expected):
                raise ValueError("g1config_status_reader_changed")
        sources[name] = b64encode(raw).decode("ascii")
    return json.dumps(sources) + "\n", identities


def _check_readers(installation, identities):
    if (_installation() != installation
            or any(_reader_identity(path.lstat()) != identity for path, identity in identities.items())):
        raise ValueError("g1config_status_reader_changed")


_PYTHON = ["/usr/bin/python3", "-I", "-B", "-S", "-c"]
_READER_CODE = """\
import base64, json, os, sys, types

sources = json.loads(sys.stdin.readline())
for name in ("health", "dashboard"):
    filename = name + ".py"
    module = types.ModuleType(name)
    module.__file__ = os.path.abspath(filename)
    sys.modules[name] = module
    exec(compile(base64.b64decode(sources.pop(filename)), module.__file__, 'exec'), vars(module))
mode = sys.stdin.readline()
dashboard = sys.modules["dashboard"]
if mode == "fixed-click\\n":
    # Private globals for this one call. Keep the upstream camera, listener
    # and DDS reads, including its timestamps and validity checks.
    health = sys.modules["health"]
    def fixed_read(path):
        if path == health.RADAR:
            return {}
        return dashboard.read(path)
    sample = types.FunctionType(dashboard.sample.__code__, dict(vars(dashboard), read=fixed_read))
    omitted = {"MID-360", "雷达点云", "FAST-LIO"}
    rows = [(label, None, "not_sampled") if label in omitted else (label, ok, detail)
            for label, ok, detail in sample()]
elif mode == "sample\\n":
    rows = dashboard.sample()
else:
    raise SystemExit(2)
print(json.dumps(rows, allow_nan=False))
"""


def _snapshot(clock, start, output, channels):
    return dict(source="g1config.dashboard.sample", clock_id=clock, started_s=start,
                sampled_s=time.monotonic(), observed_unix_ns=time.time_ns(),
                rows=json.loads(output), channels=channels)


def read_snapshot():
    root, env, clock = _installation()
    payload, identities = _reader_payload(root)
    start = time.monotonic()
    rows = subprocess.run(
        [*_PYTHON, _READER_CODE], cwd=root, env=env, input=payload + "sample\n",
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=3, check=True,
    )
    _check_readers((root, env, clock), identities)
    return _snapshot(clock, start, rows.stdout, _channels(root))


@contextmanager
def prepare_snapshot(*, fixed_click=False):
    """Overlap isolated imports with preview. No readings until the caller has checked the bridge."""
    root, env, clock = _installation()
    payload, identities = _reader_payload(root)
    prepared = time.monotonic()
    with subprocess.Popen([*_PYTHON, _READER_CODE], cwd=root, env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        used = False

        def sample():
            nonlocal used
            if used:
                raise ValueError("status_reader_consumed")
            used = True
            start = time.monotonic()
            if not 0 <= start - prepared <= 25 or proc.poll() is not None:
                raise ValueError("status_reader_expired")
            _check_readers((root, env, clock), identities)
            # Start both independent reads *after* the click and bridge check.
            # A lock, tmux handoff or interlock can change during the read.
            # Require a second complete match before returning the snapshot.
            proc.stdin.write("fixed-click\n" if fixed_click else "sample\n")
            proc.stdin.flush()
            channels = _channels(root)
            output, _ = proc.communicate(timeout=3)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
            if _channels(root) != channels:
                raise ValueError("channels_changed_during_sample")
            _check_readers((root, env, clock), identities)
            row = _snapshot(clock, start, output, channels)
            if fixed_click:
                row["source"] = "g1config.dashboard.fixed_click"
            return row

        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            del payload
            yield sample
        finally:
            used = True
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    try:
        print(json.dumps(read_snapshot(), allow_nan=False, ensure_ascii=False))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps(dict(status="unknown", error=type(error).__name__)))
        raise SystemExit(2)
