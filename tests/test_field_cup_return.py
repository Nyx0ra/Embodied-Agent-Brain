"""C bridge association and fail-closed checks. No device, server or subprocess."""
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from scene_memory import field_cup_return as cup


REQUEST = dict(run_id="fixture", task_id="02", call_id="move", scene_version=2)
IDENTITY = [123, 345, 678]
GOOD = (cup.ZERO + "\n" + cup.EXIT + "\n").encode()


def test_only_complete_native_lines_retained():
    assert cup.bridge_lines(b"ignored\n" + GOOD + b"ignored\n") == [cup.ZERO, cup.EXIT]
    assert cup.bridge_lines(b"prefix " + GOOD) == [cup.EXIT]
    assert cup.bridge_lines(GOOD[:-1]) == [cup.ZERO]
    assert cup.bridge_lines(b"unrelated\n") == []


@pytest.fixture
def logs(monkeypatch, tmp_path):
    root = tmp_path / "grasp"
    log = root / "logs" / "arm.log"
    log.parent.mkdir(parents=True)
    # A stale success must never complete the current request.
    log.write_bytes(GOOD)
    proc = tmp_path / "offline-proc"
    proc.mkdir()
    monkeypatch.setattr(cup, "_identity", lambda path: IDENTITY)
    monkeypatch.setattr(cup, "Path", lambda p: proc if p == "/proc" else Path(p))
    row = f'u_str LISTEN 0 1 {root / ".arm.sock"} 345 * 0 users:(("python",pid=91,fd=12))'
    monkeypatch.setattr(cup.subprocess, "check_output", Mock(return_value=row))
    # Pretend that fd 1 points at the dedicated output file. No /proc access.
    real_stat = Path.stat

    def fake_stat(path, **kwargs):
        return real_stat(log if path == proc / "91/fd/1" else path, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)
    return root, log, proc


def append(log, window, chunk):
    with log.open("ab") as target:
        target.write(chunk)
    ns = window["start_ns"] + 1_000_000
    os.utime(log, ns=(ns, ns))


@pytest.mark.parametrize("chunk", [
    GOOD + cup.ERRORS[0].encode(), ("prefix " + cup.ERRORS[1] + "\n").encode() + GOOD,
    b"Traceback (most recent call last):\n" + GOOD,
])
def test_tail_or_decorated_error_invalidates_bridge(logs, chunk):
    root, log, _ = logs
    win = cup.begin_bridge(root, REQUEST)
    append(log, win, chunk)
    assert cup.finish_bridge(root, REQUEST, win)["reason"] == "bridge_release_unconfirmed"


def test_bridge_window_uses_current_bytes_and_original_identity(logs):
    root, log, _ = logs
    win = cup.begin_bridge(root, REQUEST)
    assert win["bridge_id"] == IDENTITY and win["pid"] == 91 and win["offset"] == len(GOOD)
    append(log, win, b"not task evidence\n" + GOOD)
    result = cup.finish_bridge(root, REQUEST, win)
    assert "reason" not in result
    assert result["lines"] == [cup.ZERO, cup.EXIT]
    assert result["end_offset"] == log.stat().st_size
    assert "not task evidence" not in str(result)


@pytest.mark.parametrize("lines", [
    [cup.EXIT], [cup.ZERO], [cup.EXIT, cup.ZERO], [cup.ZERO, cup.ZERO, cup.EXIT],
    [cup.ZERO, cup.ERRORS[0], cup.EXIT], [cup.ERRORS[1], cup.EXIT],
])
def test_mismatched_or_interrupted_bridge_cannot_confirm_release(logs, lines):
    root, log, _ = logs
    win = cup.begin_bridge(root, REQUEST)
    append(log, win, ("\n".join(lines) + "\n").encode())
    result = cup.finish_bridge(root, REQUEST, win)
    assert result["reason"] == "bridge_release_unconfirmed"
    assert result["lines"] == lines


def test_missing_or_stale_stdout_no_input_or_replay(logs):
    root, log, _ = logs
    win = cup.begin_bridge(root, REQUEST)
    assert cup.finish_bridge(root, REQUEST, win)["reason"] == "bridge_log_changed"
    log.rename(log.with_suffix(".old"))
    assert cup.begin_bridge(root, REQUEST)["reason"] == "bridge_log_missing"
    assert cup.finish_bridge(root, REQUEST, None)["reason"] == "bridge_checkpoint_missing"


def test_process_exit_not_inferred_from_socket_removal(logs):
    root, log, proc = logs
    win = cup.begin_bridge(root, REQUEST)
    append(log, win, GOOD)
    (proc / "91").mkdir()
    assert cup.finish_bridge(root, REQUEST, win)["reason"] == "bridge_process_present"


def test_replaced_log_or_other_call_cannot_be_rebound(logs):
    root, log, _ = logs
    win = cup.begin_bridge(root, REQUEST)
    append(log, win, GOOD)
    assert cup.finish_bridge(root, dict(REQUEST, call_id="other"), win)["reason"] == "bridge_request_mismatch"
    log.rename(log.with_suffix(".old"))
    append(log, win, GOOD * 2)
    assert cup.finish_bridge(root, REQUEST, win)["reason"] == "bridge_log_changed"


def test_no_stdout_or_multiple_processes_block_collection(logs, monkeypatch):
    root, log, _ = logs
    monkeypatch.setattr(cup.os.path, "samestat", lambda *_: False)
    assert cup.begin_bridge(root, REQUEST)["reason"] == "bridge_stdout_not_logged"
    answer = cup.subprocess.check_output.return_value
    cup.subprocess.check_output.return_value = answer + "\n" + answer
    assert cup.begin_bridge(root, REQUEST)["reason"] == "bridge_owner_unknown"
    assert log.read_bytes() == GOOD


def test_classic_side_path_tracks_shared_prefix_and_retreat():
    def path(*labels):
        return [[label, [0.] * 7, [0.] * 6] for label in labels]
    carry = dict(kind="side", bottom=[0., 0., 0.], size=[.08, .08, .12],
                 rotation=[[1,0,0],[0,1,0],[0,0,1]])
    pick = [IDENTITY, path("起点", "水平伸入", "闭合右手", "抬离层板", "水平撤回"), carry]
    place = [IDENTITY, path("起点", "持物起点", "放置对齐", "放置转向", "放置转向"), None]
    assert cup.compatible_paths(pick, place)
    assert not cup.compatible_paths([IDENTITY, pick[1], {"other": 1}], place)
    assert not cup.compatible_paths(pick, [IDENTITY, place[1] + path("放置松手"), None])
    place[1][0][1][0] = .5
    assert not cup.compatible_paths(pick, place)


def web_rows():
    common = dict(hand="right", finished=True, verified=False, completed_hands=["right"], status="completed")
    return [dict(common, action="grasp", frame=801),
            dict(common, action="place", frame=843, estimated_object=False, estimated_depth=False)]


def test_dec28_hold_transition_is_required_if_reported():
    rows = web_rows()
    rows[0]["holding_arms"] = True
    for held in (None, True, 0):
        rows[1]["holding_arms"] = held
        assert not cup.review_web_results(rows)["native_pair_completed"]
    rows[1]["holding_arms"] = False
    assert cup.review_web_results(rows)["native_pair_completed"]


def test_freeze_prepared_click_before_perform():
    import json
    from types import SimpleNamespace
    import numpy as np

    req = SimpleNamespace(action="place", hand="left", frame=81, x=256, y=123)
    carry = SimpleNamespace(kind="rim", bottom=[0., 0., .2], rotation=np.eye(3), size=[.14, .14, .07])
    ready = SimpleNamespace(target=np.array([.3, .15, .12]), carry=carry,
                            steps=[("放置松手", np.zeros(7), np.ones(6))])
    plan = cup.capture_place_plan(req, ready)
    ready.steps[0][1][0] = 100
    ready.target[1] *= -1
    carry.size[2] = 0
    assert json.loads(json.dumps(plan)) == plan
    assert plan["target_torso_m"] == [.3, .15, .12]
    assert plan["steps"][0][1][0] == 0 and plan["carry"]["size"][2] == .07
    ready.target[0] = float("nan")
    with pytest.raises(ValueError):
        cup.capture_place_plan(req, ready)


def test_new_web_results_are_diagnostics_not_native_call_or_handback_proof():
    result = cup.review_web_results(web_rows())
    assert result["native_pair_completed"] and result["web_frames"] == [801, 843]
    assert result["placement_geometry"] == "no_estimate_reported"
    assert not result["final_plan_verified"] and "original_final_slot_plan" in result["missing"]
    assert result["status"] == "blocked" and result["control_returned"] is None
    assert result["physical_result_verified"] is False and "action_call_link" in result["missing"]
    rows = web_rows()
    rows[1]["estimated_object"] = True
    assert "measured_placement_geometry" in cup.review_web_results(rows)["missing"]
    assert cup.review_web_results(rows)["placement_geometry"] == "estimated"


@pytest.mark.parametrize("key,value", [
    ("hand", "left"), ("status", "timeout"), ("status", "failed"), ("status", "cancelled"),
    ("frame", 800), ("completed_hands", []), ("action", "home"), ("verified", True),
])
def test_conflicting_web_results_cannot_report_pair_completion(key, value):
    rows = web_rows()
    rows[1][key] = value
    assert not cup.review_web_results(rows)["native_pair_completed"]
