"""Descriptor custody and passive evidence for a fixed-station guard.

Callers supply already-open descriptors; this module never opens a lock path,
acquires or unlocks a flock, or launches a process. A single kernel flock can
have multiple descriptor references. The sampled proof only covers the file
descriptions that were checked.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import os
from pathlib import Path
import stat

from .fixed_ownership import (ARM_LOCK_FD, ARM_LOCK_SOURCE, BODY_LOCK_FD, _LOCK_ROW,
                              _device, _lock_check, _stat_device, arm_lock_check, body_lock_check, reserved_body_check)
from .v6_log import _require


_BRIDGE_FDS = {"arm": ARM_LOCK_FD, "body": BODY_LOCK_FD}
_ROLES = (*_BRIDGE_FDS, "nav")


def _dedicated_fds(descriptors):
    return (all(type(fd) is int and fd >= 3 for fd in descriptors)
            and len(set(descriptors)) == len(descriptors))


def _distinct_devices(devices):
    return all(_device(device) for device in devices) and len({tuple(d) for d in devices}) == len(devices)


def _duplicates(descriptors, cleanup):
    copies = {}
    for name, fd in descriptors.items():
        copy = os.dup(fd)
        cleanup.callback(os.close, copy)
        copies[name] = copy
    return copies


class GuardLockKeeper:
    """Own duplicates of the already-open arm, body and navigation descriptions.

    The caller retains its originals. These duplicates are non-inheritable by
    default and close independently. Closing this owner does not unlock any
    other references to those open descriptions.
    """

    def __init__(self, *, arm_fd, body_fd, nav_fd):
        descriptors = dict(arm=arm_fd, body=body_fd, nav=nav_fd)
        _require(_dedicated_fds(descriptors.values()), "invalid_guard_descriptors")
        with ExitStack() as cleanup:
            self._fds = _duplicates(descriptors, cleanup)
            stats = [os.fstat(fd) for fd in self._fds.values()]
            _require(all(stat.S_ISREG(info.st_mode) for info in stats)
                     and len({(info.st_dev, info.st_ino) for info in stats}) == len(_ROLES),
                     "invalid_guard_descriptors")
            self._cleanup = cleanup.pop_all()

    @property
    def descriptors(self):
        """Return the owned numbers for passive inspection by the caller."""
        _require(self._fds, "guard_descriptors_closed")
        return dict(self._fds)

    def observe(self, paths):
        """Cross-check the caller's original paths and Linux kernel evidence.

        Never re-open the lock files. Reopening a path gives a different
        description and cannot demonstrate custody of the original lock.
        """
        numbers = self.descriptors
        _require(set(paths) == set(_ROLES), "invalid_guard_devices")
        proc = Path("/proc")

        def snapshot():
            return {k: dict(fd=fd, path_device=_stat_device(paths[k].lstat(), k),
                            fd_device=_stat_device(os.fstat(fd), k),
                            fdinfo=(proc / "self" / "fdinfo" / str(fd)).read_text(encoding="ascii"))
                    for k, fd in numbers.items()}

        first = snapshot()
        inventory = (proc / "locks").read_text(encoding="ascii")
        before = check_guard_locks(inventory, keeper=first)
        _require(check_guard_locks(inventory, keeper=snapshot()) == before, "guard_locks_changed")
        return before

    @contextmanager
    def duplicate_bridge_fds(self):
        """Supply temporary copies keyed by the bridge's destination numbers.

        It does not replace the current process's FD slots 7 and 8. The parent
        retains custody while another process is preparing its own FD table.
        """
        kept = self.descriptors
        with ExitStack() as cleanup:
            yield _duplicates({number: kept[role] for role, number in _BRIDGE_FDS.items()}, cleanup)

    def close(self):
        self._fds.clear()
        self._cleanup.close()

    def __enter__(self):
        _require(self._fds, "guard_descriptors_closed")
        return self

    def __exit__(self, *_):
        self.close()


def _nav_lock_check(device, fd_device, locks, fdinfo):
    return _lock_check(device, fd_device, locks, fdinfo, kind="nav", mode="WRITE")


_CHECKS = {"arm": arm_lock_check, "body": body_lock_check, "nav": _nav_lock_check}


def _checked_process(locks, observations, roles, *, reserved):
    _require(isinstance(observations, dict) and set(observations) == set(roles)
             and all(isinstance(row, dict) and type(row.get("fdinfo")) is str for row in observations.values()),
             "invalid_guard_observations")
    fds = {role: observations[role].get("fd") for role in roles}
    _require(_dedicated_fds(fds.values()), "invalid_guard_descriptors")
    devices = [observations[role].get("path_device") for role in roles]
    _require(_distinct_devices(devices), "invalid_guard_devices")
    readers = dict(_CHECKS, body=reserved_body_check) if reserved else _CHECKS
    checks = {role: readers[role](row["path_device"], row.get("fd_device"), locks, row["fdinfo"])
              for role, row in observations.items()}
    return fds, checks


def check_guard_locks(locks, *, keeper, bridge=None, reserved=False):
    """Verify the specified descriptor snapshots against a single kernel table.

    Each process supplies a mapping of role to FD number, path/FD devices and
    fdinfo text from a trusted reader. The caller binds the process generations
    and resamples as needed. The result cannot exclude additional references
    to the same open descriptions or establish continuity across observations.
    """
    _require(type(locks) is str, "invalid_guard_inventory")
    keeper_fds, checks = _checked_process(locks, keeper, _ROLES, reserved=reserved)
    evidence = dict(source=ARM_LOCK_SOURCE, status="keeper_observed", keeper_fds=keeper_fds, locks=deepcopy(checks))
    if reserved:
        evidence.update(body_mode="WRITE")
    if bridge is not None:
        bridge_fds, bridge_checks = _checked_process(locks, bridge, _BRIDGE_FDS, reserved=reserved)
        _require(bridge_fds == _BRIDGE_FDS and all(bridge_checks[k] == checks[k] for k in _BRIDGE_FDS),
                 "different_bridge_guard_descriptions")
        evidence.update(status="shared_with_bridge", bridge_fds=bridge_fds)
    return evidence


def check_guard_lock_absence(locks, *, previous, paths):
    """Check that the same three path inodes have no lock in a later kernel table.

    Record this separately from a keeper observation. It says nothing about
    unlocked FD references or the physical handback.
    """
    _require(type(locks) is str, "invalid_guard_inventory")
    _require(isinstance(previous, dict) and previous.get("source") == ARM_LOCK_SOURCE
             and previous.get("status") in ("keeper_observed", "shared_with_bridge")
             and isinstance(previous.get("locks"), dict) and set(previous["locks"]) == set(_ROLES)
             and all(isinstance(row, dict) for row in previous["locks"].values()), "invalid_prior_guard_observation")
    expected = {role: previous["locks"][role].get("path_device") for role in _ROLES}
    _require(isinstance(paths, dict) and paths == expected and _distinct_devices(list(paths.values())),
             "guard_lock_paths_changed")
    require_unlocked_devices(locks, expected.values())
    return dict(source=ARM_LOCK_SOURCE, status="absence_observed", paths=deepcopy(paths))


def require_unlocked_devices(locks, devices):
    """Check kernel identities only. Cannot attest to the current path names."""
    _require(type(locks) is str, "invalid_guard_inventory")
    devices = list(devices)
    _require(bool(devices) and _distinct_devices(devices), "invalid_guard_devices")
    for line in locks.splitlines():
        row = _LOCK_ROW.fullmatch(line.strip())
        _require(row is not None, "guard_lock_evidence_unavailable")
        major, minor, inode = row.groups()[5:8]
        _require([int(major, 16), int(minor, 16), int(inode)] not in devices, "guard_locks_busy")
