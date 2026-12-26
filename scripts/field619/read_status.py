"""One local, status-only sample of the 619 G1config installation.

Run on the workstation with /usr/bin/python3 -I -B. Works from stdin too.
Only the existing dashboard reads sensor services (camera query is 'status').
Never call run.sh, start a service, probe a control socket, take a lock or
open a controller. Output contains no images, joint angles or credentials.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time


# The 619 deployment has no git metadata. Re-check the actual reader before
# importing it: an upstream change must not silently expand the operations.
READER = {
    "dashboard.py": "67645cd16f28d8eb6c4673549200ed3e9795285edfbc2a18dad92280c6a6745c",
    "health.py": "b0e26963d14ad09b99c077b874c118ced7a05ab8da6ccda2e51228bd560d654f",
}


def _lock_info(path, locks):
    """Linux flock inventory by filesystem and inode. No open, test lock or unlock."""
    try:
        st = path.lstat()
        if not path.is_file() or path.is_symlink() or locks is None:
            return "unknown", None
    except OSError:
        return "unknown", None
    device = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    modes, holders = set(), []
    for line in locks.splitlines():
        cols = line.split()
        if len(cols) < 6 or cols[1] != "FLOCK":
            continue
        try:
            major, minor, inode = cols[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == device:
                modes.add(cols[3])
                holders.append(int(cols[4]))
        except ValueError:
            return "unknown", None
    if not modes:
        return "not_observed", None
    mode = "shared" if modes == {"READ"} else "exclusive" if modes == {"WRITE"} else "unknown"
    return mode, holders[0] if mode == "exclusive" and len(holders) == 1 and holders[0] > 0 else None


def _lock_mode(path, locks):
    return _lock_info(path, locks)[0]


def _channels(root, *, with_arm_owner=False):
    carry = root.parent / "RealWorldG1" / ".cache" / "carry"
    try:
        locks = Path("/proc/locks").read_text(encoding="ascii")
    except OSError:
        locks = None
    try:
        sessions = subprocess.run(
            ["/usr/bin/tmux", "list-sessions", "-F", "#{session_name}"],
            capture_output=True, timeout=1, check=True, text=True,
        ).stdout.splitlines()
        name = os.environ.get("G1_HANDOFF_SESSION")
        handoff = name in sessions if name else None
    except (OSError, subprocess.SubprocessError):
        handoff = None
    arm, owner = _lock_info(carry / "arm.lock", locks)
    channels = dict(
        body=_lock_mode(Path("/tmp/psi0-sonic-collect.lock"), locks),
        arm=arm,
        nav=_lock_mode(carry / "nav.lock", locks),
        handoff_session=handoff,
        interlock=any(os.path.lexists(p / "unconfirmed") for p in (root / ".agent-nav", carry)),
        field_pending=not os.path.isabs(os.environ.get("G1_PENDING_FILE", "")) or os.path.lexists(os.environ["G1_PENDING_FILE"]),
    )
    return (channels, owner) if with_arm_owner else channels


def workstation_clock_id():
    return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()[:16]


def _installation():
    root = Path.home() / "robot" / "g1config"
    dex = root.parent / "grasp"
    if root.resolve() != root or dex.resolve() != dex:
        raise ValueError("unexpected_installation_path")
    for name, expected in READER.items():
        file = root / name
        if file.is_symlink() or sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("g1config_status_reader_changed")
    for path in (root / ".monitor.sock", root / ".radar.sock", dex / ".camera.sock"):
        if path.is_symlink():
            raise ValueError("redirected_status_socket")
    # Use the deployed sample function, including its 500 ms validity rule.
    # No shell initialization or user environment, especially no service overrides.
    env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", DEX_ROOT=str(dex),
               G1_CAMERA_SOCKET=str(dex / ".camera.sock"))
    return root, env, workstation_clock_id()


_PYTHON = ["/usr/bin/python3", "-s", "-E", "-B", "-S", "-c"]
_SAMPLE = "print(json.dumps(dashboard.sample(), allow_nan=False))"


def _snapshot(clock, start, output, channels):
    return dict(source="g1config.dashboard.sample", clock_id=clock, started_s=start,
                sampled_s=time.monotonic(), observed_unix_ns=time.time_ns(),
                rows=json.loads(output), channels=channels)


def read_snapshot():
    root, env, clock = _installation()
    start = time.monotonic()
    rows = subprocess.run(
        [*_PYTHON, "import dashboard,json; " + _SAMPLE], cwd=root, env=env,
        capture_output=True, text=True, timeout=3, check=True,
    )
    return _snapshot(clock, start, rows.stdout, _channels(root))


@contextmanager
def prepare_snapshot():
    """Overlap isolated imports with preview. No readings until the caller has checked the bridge."""
    root, env, clock = _installation()
    prepared = time.monotonic()
    code = ("import dashboard,json,sys\n"
            "if sys.stdin.readline() != 'sample\\n': raise SystemExit(2)\n" + _SAMPLE)
    with subprocess.Popen([*_PYTHON, code], cwd=root, env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        used = False

        def sample():
            nonlocal used
            if used:
                raise ValueError("status_reader_consumed")
            used = True
            start = time.monotonic()
            if not 0 <= start - prepared <= 25 or proc.poll() is not None:
                raise ValueError("status_reader_expired")
            if _installation() != (root, env, clock):
                raise ValueError("status_reader_changed")
            # Start both independent reads *after* the click and bridge check.
            # dashboard.sample can block for a radar update. Do not spend that
            # time waiting to start the lock and tmux checks. A lock, tmux
            # handoff or interlock can change while the radar read is pending.
            # Require a second complete match before returning the snapshot.
            proc.stdin.write("sample\n")
            proc.stdin.flush()
            channels = _channels(root)
            output, _ = proc.communicate(timeout=3)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
            if _channels(root) != channels:
                raise ValueError("channels_changed_during_sample")
            return _snapshot(clock, start, output, channels)

        try:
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
