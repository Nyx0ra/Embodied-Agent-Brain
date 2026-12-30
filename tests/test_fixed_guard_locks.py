"""Exercise the guard only with generated inventories and temporary files."""
from copy import deepcopy
import os
import sys

import pytest

from scene_memory.fixed_guard_locks import (GuardLockKeeper, check_guard_lock_absence,
                                            check_guard_locks)


def _record(number, inode, lock):
    return dict(fd=number, path_device=[8, 1, inode], fd_device=[8, 1, inode],
                fdinfo=f"ino:\t{inode}\nlock:\t1: {lock}\n")


@pytest.fixture
def evidence():
    arm = "FLOCK ADVISORY WRITE 21 08:01:71 0 EOF"
    body = "FLOCK ADVISORY READ 21 08:01:72 0 EOF"
    nav = "FLOCK ADVISORY WRITE 42 08:01:73 0 EOF"
    locks = f"17: {arm}\n24: {body}\n31: {nav}\n"
    keeper = dict(arm=_record(5, 71, arm), body=_record(6, 72, body), nav=_record(4, 73, nav))
    bridge = dict(arm=_record(7, 71, arm), body=_record(8, 72, body))
    return locks, keeper, bridge


def test_inventory_distinguishes_observed_keeper_and_a_bridge_sharing_the_descriptions(evidence):
    locks, keeper, bridge = evidence
    observed = check_guard_locks(locks, keeper=keeper)
    assert observed["status"] == "keeper_observed" and "bridge_fds" not in observed
    shared = check_guard_locks(locks, keeper=keeper, bridge=bridge)
    assert shared["status"] == "shared_with_bridge" and shared["bridge_fds"] == {"arm": 7, "body": 8}
    assert shared["locks"] == observed["locks"]
    assert shared["locks"]["arm"]["fd_lock"][0] == 21
    assert shared["locks"]["nav"]["fd_lock"][0] == 42


@pytest.mark.parametrize("case, reason", [
    ("reopened_arm", "arm_lock_unconfirmed"),
    ("reopened_body", "body_lock_conflict"),
    ("changed_arm", "arm_lock_changed"),
    ("wrong_bridge_fd", "different_bridge_guard_descriptions"),
    ("wrong_nav_mode", "nav_lock_conflict"),
    ("other_nav", "nav_lock_conflict"),
    ("bridge_nav", "invalid_guard_observations"),
])
def test_guard_requires_the_same_descriptions_without_foreign_locks(evidence, case, reason):
    locks, keeper, bridge = evidence
    if case == "reopened_arm":
        bridge["arm"]["fdinfo"] = "ino:\t71\n"
    elif case == "reopened_body":
        locks += "25: FLOCK ADVISORY READ 99 08:01:72 0 EOF\n"
        bridge["body"]["fdinfo"] = bridge["body"]["fdinfo"].replace(" 21 ", " 99 ")
    elif case == "changed_arm":
        bridge["arm"]["fd_device"] = [8, 1, 81]
    elif case == "wrong_bridge_fd":
        bridge["arm"]["fd"] = 9
    elif case == "wrong_nav_mode":
        keeper["nav"]["fdinfo"] = keeper["nav"]["fdinfo"].replace("WRITE", "READ")
    elif case == "other_nav":
        locks += "32: -> FLOCK ADVISORY WRITE 99 08:01:73 0 EOF\n"
    else:
        bridge["nav"] = keeper["nav"]
    with pytest.raises(ValueError, match=reason):
        check_guard_locks(locks, keeper=keeper, bridge=bridge)


def test_observing_absence_requires_no_lock_rows_and_the_original_paths(evidence):
    locks, keeper, bridge = evidence
    previous = check_guard_locks(locks, keeper=keeper, bridge=bridge)
    paths = {role: row["path_device"] for role, row in keeper.items()}
    with pytest.raises(ValueError, match="guard_locks_busy"):
        check_guard_lock_absence(locks, previous=previous, paths=paths)
    with pytest.raises(ValueError, match="guard_lock_paths_changed"):
        check_guard_lock_absence("", previous=previous, paths=dict(paths, nav=[8, 1, 74]))
    with pytest.raises(ValueError, match="guard_lock_evidence_unavailable"):
        check_guard_lock_absence("truncated kernel table", previous=previous, paths=paths)
    result = check_guard_lock_absence("32: FLOCK ADVISORY WRITE 99 08:01:74 0 EOF\n",
                                      previous=previous, paths=deepcopy(paths))
    assert result["status"] == "absence_observed" and result["paths"] == paths


def test_keeper_leaves_original_fds_alone_and_bridge_copies_exclude_nav(tmp_path):
    with (tmp_path / "arm").open("xb+") as arm, (tmp_path / "body").open("xb+") as body, \
            (tmp_path / "nav").open("xb+") as nav:
        originals = dict(arm_fd=arm.fileno(), body_fd=body.fileno(), nav_fd=nav.fileno())
        with GuardLockKeeper(**originals) as keeper:
            copies = keeper.descriptors
            assert set(copies.values()).isdisjoint(originals.values())
            with keeper.duplicate_bridge_fds() as bridge:
                assert set(bridge) == {7, 8}
                assert os.path.samestat(os.fstat(bridge[7]), os.fstat(arm.fileno()))
                assert os.path.samestat(os.fstat(bridge[8]), os.fstat(body.fileno()))
                assert all(not os.get_inheritable(fd) for fd in bridge.values())
                keeper.close()
                assert os.path.samestat(os.fstat(bridge[7]), os.fstat(arm.fileno()))
                with pytest.raises(ValueError, match="guard_descriptors_closed"):
                    keeper.descriptors
            for fd in (*copies.values(), *bridge.values()):
                with pytest.raises(OSError):
                    os.fstat(fd)
        assert all(os.fstat(fd).st_size == 0 for fd in originals.values())


def test_keeper_rejects_two_descriptions_for_one_path(tmp_path):
    path = tmp_path / "arm"
    with path.open("xb+") as arm, path.open("rb") as duplicate, (tmp_path / "nav").open("xb+") as nav:
        with pytest.raises(ValueError, match="invalid_guard_descriptors"):
            GuardLockKeeper(arm_fd=arm.fileno(), body_fd=duplicate.fileno(), nav_fd=nav.fileno())
        assert all(os.fstat(f.fileno()).st_size == 0 for f in (arm, duplicate, nav))


@pytest.mark.skipif(sys.platform != "linux", reason="temporary-file flock test needs Linux semantics")
def test_linux_holds_same_flock_after_closing_originals_and_then_keeper(tmp_path):
    import fcntl

    arm_path, body_path, nav_path = (tmp_path / role for role in ("arm", "body", "nav"))
    exclusive = fcntl.LOCK_EX | fcntl.LOCK_NB
    with arm_path.open("xb+") as arm, body_path.open("xb+") as body, nav_path.open("xb+") as nav:
        fcntl.flock(arm.fileno(), exclusive)
        fcntl.flock(body.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(nav.fileno(), exclusive)
        with GuardLockKeeper(arm_fd=arm.fileno(), body_fd=body.fileno(), nav_fd=nav.fileno()) as keeper:
            arm.close()
            body.close()
            nav.close()
            paths = dict(arm=arm_path, body=body_path, nav=nav_path)
            observed = keeper.observe(paths)
            assert observed["status"] == "keeper_observed"
            with keeper.duplicate_bridge_fds(), arm_path.open("rb") as arm_contender, \
                    body_path.open("rb") as body_contender, nav_path.open("rb") as nav_contender:
                for contender in (arm_contender, body_contender, nav_contender):
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(contender.fileno(), exclusive)
                assert keeper.observe(paths) == observed
                keeper.close()
                for contender in (arm_contender, body_contender):
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(contender.fileno(), exclusive)
                fcntl.flock(nav_contender.fileno(), exclusive)
                with pytest.raises(ValueError, match="guard_locks_busy"):
                    _absence(observed)
            assert _absence(observed)["status"] == "absence_observed"
            with arm_path.open("rb") as arm_contender, body_path.open("rb") as body_contender:
                fcntl.flock(arm_contender.fileno(), exclusive)
                fcntl.flock(body_contender.fileno(), exclusive)


def _absence(previous):
    from pathlib import Path
    identities = {name: row["path_device"] for name, row in previous["locks"].items()}
    return check_guard_lock_absence(Path("/proc/locks").read_text(encoding="ascii"),
                                    previous=previous, paths=identities)
