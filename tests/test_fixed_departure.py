"""Post-exit checks use temporary ledgers and a controlled kernel inventory."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace as NS

import pytest

from scene_memory import topagent_entry
from scripts.field619 import fixed_departure as check, fixed_service, fixed_window


def read(folder, name):
    return json.loads((folder / name).read_bytes())


def write(folder, name, **row):
    (folder / name).write_text(json.dumps(row), encoding="utf-8")
    return row


def kernel(folder, monkeypatch):
    original = read(folder, "keeper.json")
    exited = read(folder, "exit.json")
    seen = NS(pids=[], busy={}, sources=[], locks=[], ss={"-Hxa": "", "-Htan": ""})

    def ticks(pid):
        seen.pids.append(pid)
        if pid not in seen.busy:
            raise FileNotFoundError
        return seen.busy[pid]

    def inventory(argv, **opts):
        assert argv[0] == "/usr/bin/ss" and opts == dict(text=True, timeout=1)
        seen.sources.append(argv[1])
        return seen.ss[argv[1]]

    def read_log(path, *, log_id, owner, size):
        assert path == folder / "bridge.log" and owner == original["receiver"][1]
        assert log_id == exited["log_id"]
        return path.read_bytes(), exited["observed_ns"]

    for module in (check, fixed_window):
        monkeypatch.setattr(module, "_private", lambda _: original["directory"])
        monkeypatch.setattr(module, "_load", read)
    monkeypatch.setattr(check, "_log_bytes", read_log)
    monkeypatch.setattr(check, "_process_ticks", ticks)
    monkeypatch.setattr(check, "workstation_clock_id", lambda: original["clock_id"])
    monkeypatch.setattr(check, "role_paths", lambda: {})
    monkeypatch.setattr(check, "check_stack_absent", lambda row: seen.locks.append(row["stack_device"]))
    monkeypatch.setattr(check, "read_window_absence", lambda *_: read(folder, "released.json")["absence"])
    monkeypatch.setattr(fixed_service, "subprocess", NS(check_output=inventory))
    monkeypatch.setattr(fixed_service, "os", NS(path=NS(lexists=lambda _: False)))
    return seen


@pytest.fixture
def closed(tmp_path, monkeypatch):
    f = tmp_path / "window-00000001"
    f.mkdir()
    ref = "window-" + "a" * 32
    keeper, backup, bridge = [dict(pid=i, process_ticks=i * 10) for i in (2, 3, 4)]
    owner = write(f, "receiver.json", purpose="transfer", ref=ref, clock_id="clock",
                  directory=[14, 15], receiver=[1, 1000, 10])
    locks = {name: dict(path_device=[0, 1, i]) for i, name in enumerate(("arm", "body", "nav"))}
    original = write(f, "keeper.json", **owner, keeper=keeper, locks=locks, direct=dict(stack_device=[0, 1, 4]))
    write(f, "lock-backup-original.json", **original)
    prefix = check.STANDBY_START + b"\n"
    (f / "bridge.log").write_bytes(prefix + check._CYCLE + check._EXIT)
    initial = dict(**bridge, keeper=keeper, purpose=owner["purpose"], clock_id=owner["clock_id"],
                   exclusion_ref=ref, run_id=ref, managed=True, bridge_mode="standby", log_id=[7, 8],
                   prefix_sha256=sha256(prefix).hexdigest(), offset=len(prefix), start_ns=1)
    write(f, "attached.json", bridge=initial, ref=ref)
    write(f, "bridge.json", **bridge, ref=ref, keeper=keeper, gate_installed=True)
    write(f, "exit.json", **bridge, keeper=keeper, returncode=0, log_id=[7, 8], observed_ns=2)
    parent = dict(run_id=ref, task_id="fixed", call_id="fixed.c0005", step_id="move",
                  plan_version=1, scene_version=2)
    write(f, "parent.json", parent=parent)
    host = f / ("host-" + check.digest([ref, "fixed"])[:32])
    host.mkdir()
    handback = write(host, "handback.json", parent=parent)
    guard = write(f, "guard-checked.json", parent=parent, exclusion_ref=ref,
                  checkpoint_sha256=check.digest(handback))
    request = write(f, "release-request.json", ref=ref, host=host.name, source="guarded_station_window",
                    guard_sha256=check.digest(guard))
    ids = dict(backup=backup, original_sha256=check.digest(original))
    write(f, "lock-backup-ready.json", **ids, ref=ref, keeper=keeper, status="backup_holding", clock_id="clock")
    close = write(f, "lock-backup-close.json", **ids, ref=ref, keeper=keeper, status="close_after_handback",
                  release_sha256=check.digest(request))
    write(f, "lock-backup-exit.json", **ids, status="backup_exit_authorized", request_sha256=check.digest(close))
    absence = dict(status="absence_observed", paths={k: v["path_device"] for k, v in locks.items()})
    receipt = write(f, "released.json", ref=ref, source=request["source"], guard_sha256=check.digest(guard),
                    direct_closed=check.digest(original["direct"]), absence=absence)
    write(f, "closed.json", window=f.name, status="closed", release_sha256=check.digest(receipt))
    trial = check.transfer_id(parent)
    view = f / trial / "view3"
    view.mkdir(parents=True)
    (view / "color.jpg").write_bytes(b"synthetic")
    (view / "depth-003.png").write_bytes(b"depth")
    write(view, "capture.json", run_id=ref, task_id="fixed", observation_call_id=trial + ".view3",
          after_call_id=trial + ".place", depth_file="depth-003.png", sha256=sha256(b"synthetic").hexdigest(),
          depth_sha256=sha256(b"depth").hexdigest())
    review = dict(parent=parent, query=None, receiver_guard="handback_recorded", last_hand_state="empty",
                  arm_handoff_observed=True, children=[dict(completed=True, dispatched=True)] * 2)
    bridge_review = NS(inspect_fixed_host=lambda *_: review)
    monkeypatch.setattr(topagent_entry, "reviewed_bridge", lambda: (bridge_review, "controlled"))
    return f, kernel(f, monkeypatch), review


def test_no_motion_or_reset_permission_and_no_replay_of_history(closed, monkeypatch):
    f, seen, _ = closed
    monkeypatch.setattr(fixed_window, "_prior_incidents",
                        lambda *_: [dict(ref="interrupted", retry_allowed=False, completed=None)])
    before = check._archive_digest(f)
    seen.busy[2] = 999  # Recycled pid, different generation on the same boot.
    report = check.departure(f.parent)
    assert report["status"] == "resources_clear" and check._archive_digest(f) == before
    assert report["previous_no_retry"] == ["interrupted"] and report["control_returned"] is None
    assert not any(report[k] for k in ("physical_result_verified", "sent", "execution_authorized",
                                       "retry_allowed", "reset_authorized"))
    assert seen.pids == [1, 2, 3, 4] and seen.sources == ["-Hxa", "-Htan"] and seen.locks == [[0, 1, 4]]


@pytest.mark.parametrize("pid", [1, 2, 3, 4])
def test_original_generation_still_present(closed, pid):
    f, seen, _ = closed
    seen.busy[pid] = 10 * pid
    assert check.departure(f.parent)["status"] == "hold" and not seen.sources


@pytest.mark.parametrize("problem", ["pending", "log", "backup", "photo", "checkpoint", "web", "unix",
                                     "stack", "kernel", "new_window", "changed"])
def test_incomplete_or_competing_evidence_cannot_release(closed, monkeypatch, problem):
    f, seen, review = closed
    if problem == "pending":
        review.update(query={"action": "place"})
    elif problem == "log":
        (f / "bridge.log").write_bytes(b"truncated")
    elif problem == "backup":
        write(f, "lock-backup-exit.json", status="backup_exit_authorized")
    elif problem == "photo":
        next(f.glob("transfer-*/view3/color.jpg")).write_bytes(b"changed")
    elif problem == "checkpoint":
        write(next(f.glob("host-*")), "handback.json", parent={})
    elif problem == "web":
        seen.ss["-Htan"] = "LISTEN 0 0 127.0.0.1:18766"
    elif problem == "unix":
        seen.ss["-Hxa"] = f"u_str ESTAB {Path.home() / 'robot/grasp/.skills.sock'}"
    elif problem == "stack":
        def conflict(_):
            raise ValueError("stack_lock")
        monkeypatch.setattr(check, "check_stack_absent", conflict)
    elif problem == "kernel":
        monkeypatch.setattr(check, "read_window_absence", lambda *_: dict(status="locked"))
    elif problem == "new_window":
        monkeypatch.setattr(check, "check_stack_absent", lambda _: (f.parent / "window-00000002").mkdir())
    else:
        monkeypatch.setattr(check, "check_stack_absent", lambda _: (f / "stop.request").touch())
    report = check.departure(f.parent)
    assert report["status"] == "hold" and not report["reset_authorized"] and "勿复位" in report["message"]


@pytest.mark.parametrize("number", [15, 16])
def test_readback_retained_window_with_controlled_kernel(number, tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "data/fixed-review" / f"window-{number:08d}"
    if not source.is_dir():
        pytest.skip("requires retained 619 windows")
    pytest.importorskip("agent_v1.scene_bridge.continuation")
    # Isolate the current window. Full cross-window review requires the original Linux ledger.
    f = copytree(source, tmp_path / "window-00000001")
    write(f, "closed.json", **dict(read(f, "closed.json"), window=f.name))
    monkeypatch.setattr(fixed_window, "_prior_incidents", lambda *_: [])
    kernel(f, monkeypatch)
    before = check._archive_digest(f)
    report = check.departure(tmp_path)
    assert report["status"] == "resources_clear", (report, check.inspect_latest(tmp_path))
    from scripts.field619 import fixed_progress
    monkeypatch.setattr(fixed_progress, "_private", fixed_window._private)
    monkeypatch.setattr(fixed_progress, "_load", read)
    history = fixed_progress.progress(tmp_path, read(f, "receiver.json")["manifest"])
    assert history.get("previous_scope") == ("prior_transfer" if number == 16 else "cutoff"), history
    assert history["routine_candidate"] == dict(operator="operator-a", hand="right", noun="bowl", sample=None)
    assert not history["execution_authorized"] and not history["retry_allowed"]
    assert fixed_progress.progress(tmp_path, "changed")["routine_candidate"] is None
    assert bool(report["view3_sha256"]) == (number == 16)
    assert not report["physical_result_verified"] and check._archive_digest(f) == before
