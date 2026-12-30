"""Read one complete keeper proof. Only current.json is replaced in a live window."""
import os
import stat

from core.structured_output import strict_json


_LIMIT = 65536


def _validate(info):
    if not (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o022 and 0 < info.st_size <= _LIMIT
            and info.st_nlink in (0, 1)):
        raise ValueError("untrusted_keeper_current")


def read_current(folder):
    """The caller checks the private directory, generation, lock set and clock.

    Pin the inode before checking it. Replacement can detach the old inode even
    before the first fstat. Discard that descriptor, never consume its bytes.
    No fallback to a previous proof, waiting, transport or action retry here.
    """
    path = folder / "current.json"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    # Even an extreme publisher can win several consecutive opens. Bound the
    # work without sleeping or resetting the timestamp checked by each caller.
    for _ in range(8):
        fd = os.open(path, flags)
        try:
            before = os.fstat(fd)
            _validate(before)
            if before.st_nlink == 0:
                continue
            raw = os.read(fd, _LIMIT + 1)
            after = os.fstat(fd)
            _validate(after)
            if after.st_nlink == 0:
                continue
            if (len(raw) != before.st_size or after.st_size != before.st_size
                    or after.st_mtime_ns != before.st_mtime_ns or after.st_ctime_ns != before.st_ctime_ns):
                raise ValueError("changed_keeper_current")
        finally:
            os.close(fd)
        row = strict_json(raw)
        if not isinstance(row, dict):
            raise ValueError("invalid_keeper_current")
        return row
    raise ValueError("keeper_current_rotation_unresolved")
