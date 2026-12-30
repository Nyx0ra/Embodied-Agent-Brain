"""Reserve the two original direct launch resources, without any listener.

Only the future interactive keeper acquires either resource. There is never
a second TCP bind in the driver, or an unlock operation in a child.
"""
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import stat


_ADDRESS = ("127.0.0.1", 5556)
_PROC = Path("/proc")


def _check(ok):
    if not ok:
        raise ValueError("direct_launch_reservation_unconfirmed")


def _identity(info):
    _check(stat.S_ISSOCK(info.st_mode))
    return [info.st_dev, info.st_ino]


def _check_port(sock, info):
    _check(sock.family == socket.AF_INET and sock.type == socket.SOCK_STREAM
           and sock.getsockname() == _ADDRESS and not sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
           and not sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)
           and not sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT)
           and _identity(os.fstat(sock.fileno())) == info["port_id"] and sock.fileno() == info["port_fd"])


def _stack():
    return Path.home() / "robot/grasp/.stack.lock"


def _stack_device():
    from scene_memory.fixed_ownership import _stat_device
    path = _stack()
    info = path.lstat()
    _check(path.resolve() == path and info.st_uid == os.geteuid() and info.st_nlink == 1)
    return _stat_device(info, "stack")


def check_descriptors(row, pid, inventory=None):
    """Read only kernel records. Also usable in the socket-disabled backup."""
    from scene_memory.fixed_ownership import _lock_check, _stat_device
    base = _PROC / str(pid)
    fd, tcp = row["stack_fd"], row["port_fd"]
    _check(all(type(n) is int and n > 8 for n in (fd, tcp)) and fd != tcp)
    _check(_identity((base / "fd" / str(tcp)).stat()) == row["port_id"])
    actual = _stat_device((base / "fd" / str(fd)).stat(), "stack")
    device = _stack_device()
    _check(device == row["stack_device"])
    data = (base / "fdinfo" / str(fd)).read_text(encoding="ascii")
    locks = inventory if inventory is not None else (_PROC / "locks").read_text(encoding="ascii")
    return _lock_check(device, actual, locks, data, kind="stack", mode="WRITE")


def check_stack_absent(row):
    """Check the original stack file and kernel locks, including after the keeper exited."""
    from scene_memory.fixed_ownership import _LOCK_ROW
    _check(_stack_device() == row["stack_device"])
    for line in (_PROC / "locks").read_text(encoding="ascii").splitlines():
        match = _LOCK_ROW.fullmatch(line.strip())
        _check(match is not None)
        major, minor, inode = match.groups()[5:8]
        _check([int(major, 16), int(minor, 16), int(inode)] != row["stack_device"])


def check_dropped(row):
    """Look for remaining references to this guard in the original keeper."""
    check_stack_absent(row)
    for name, key in (("port_fd", "port_id"), ("stack_fd", "stack_device")):
        try:
            info = os.fstat(row[name])
        except OSError as exc:
            import errno
            _check(exc.errno == errno.EBADF)
        else:
            _check(info.st_ino != row[key][-1])


class DirectLaunch:
    """The owner holds the stock stack lock and bind-only TCP reservation."""
    @classmethod
    def acquire(cls):
        import fcntl
        with ExitStack() as rollback:
            stack = _stack_device()
            with ExitStack() as source:
                raw = os.open(_stack(), os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
                source.callback(os.close, raw)
                fd = fcntl.fcntl(raw, fcntl.F_DUPFD_CLOEXEC, 9)
                rollback.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                sock = source.enter_context(socket.socket())
                sock.bind(_ADDRESS)
                copy = fcntl.fcntl(sock.fileno(), fcntl.F_DUPFD_CLOEXEC, 9)
                port = rollback.enter_context(socket.socket(fileno=copy))
            result = cls()
            result.port = port
            result.row = dict(stack_fd=fd, stack_device=stack, port_fd=copy,
                              port_id=_identity(os.fstat(copy)))
            result.verify()
            result.cleanup = rollback.pop_all()
            return result

    def verify(self):
        _check_port(self.port, self.row)
        check_descriptors(self.row, os.getpid())

    def close(self):
        self.cleanup.close()


class InheritedBridgePort:
    """The original drive.main must confirm the same reserved address before use."""
    def __init__(self, row):
        self.row = row
        self.port = socket.socket(fileno=row["port_fd"])
        os.set_inheritable(self.port.fileno(), False)
        _check_port(self.port, row)
        self.confirmed = False

    def bind(self, address):
        _check(address == _ADDRESS and not self.confirmed)
        _check_port(self.port, self.row)
        self.confirmed = True

    def close(self):
        self.port.close()
