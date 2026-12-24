"""Native G1config message grammar fixtures only. No physical evidence."""
from datetime import datetime

import pytest

from scene_memory.field_shelf_return import review_shelf_return
from scene_memory.topagent_skills import SHELF


CLIENT = [
    f"{SHELF} 40000",
    "共享 RGB 在线 (480, 640, 3)",
    "已连接模型，等待相机和身体、双手反馈。",
    f"{SHELF} · 40000 步已就绪。等 SONIC 持权后在交接栏按 Enter 执行。",
    "首个策略动作已发出。",
]
SPORT = [
    "sport 7101(802) 返回 0，回读 802，目标 802",
    "7110 返回 0，已进入 1000。SONIC 正向平滑 0.5 秒。",
    "已允许 VLA 输出。",
    "已关闭 VLA 输入，切回 SONIC 站立。",
    "7111(2) 返回 0，回读 801，用户写端已停止。",
    "sport 7101(501) 返回 0，回读 501，目标 501",
    "已回到宇树常规运控 501。",
]
START = int(datetime.fromisoformat("2026-12-22T18:12:02+08:00").timestamp()) * 10**9
REQUEST = dict(task=SHELF, step=40000, call_id="agent-1", started_ns=START + 3)


def write_sport(folder, lines):
    text = "".join(f"2026-12-22 18:12:{n:02} {line}\n" for n, line in enumerate(lines, 2))
    (folder / "sport.log").write_text(text, encoding="utf-8")


@pytest.fixture
def folder(tmp_path):
    child = tmp_path / "check.1apU0zrA"
    child.mkdir()
    (child / "client.log").write_text("\n".join(CLIENT), encoding="utf-8")
    write_sport(child, SPORT)
    (child / "relay.log").write_text(
        "first_write_ms_after_release_confirmation=0.12\n"
        "body_writes=50 max_leg_step_deg=0.12 max_abs_roll_pitch_deg=0.09\n", encoding="utf-8")
    for name in ("ready", "go", "stop"):
        (child / name).touch()
    return child


def test_native_trace_is_not_a_receipt(folder):
    result = review_shelf_return(folder.parent, request=REQUEST, ended_ns=START + 6 * 10**9)
    assert result["status"] == "native_trace_only" and not result["issues"]
    assert result["request_matches_selection"] and result["time_compatible"]
    assert result["policy_output_reported"] and result["return_501_reported"]
    assert not any(result[k] for k in ("agent_call_linked", "control_returned",
                                       "execution_authorized", "physical_result_verified"))
    assert not {"argv", "call_id", "result", "sent"}.intersection(result)
    unbound = review_shelf_return(folder.parent)
    assert unbound["request_matches_selection"] is unbound["time_compatible"] is None


def test_missing_or_fault_restarted_directory(tmp_path):
    assert review_shelf_return(tmp_path)["status"] == "missing"
    (tmp_path / "check.abc_1234").mkdir()
    assert review_shelf_return(tmp_path)["status"] == "incomplete"
    (tmp_path / "check.abc_5678").mkdir()
    assert review_shelf_return(tmp_path)["status"] == "ambiguous"


def test_finally_stop_and_501_exit_do_not_prove_policy_sent(folder):
    (folder / "client.log").write_text("\n".join(CLIENT[:-1]), encoding="utf-8")
    (folder / "go").unlink()
    write_sport(folder, SPORT[-2:])
    result = review_shelf_return(folder.parent)
    assert result["ready_reported"] and not result["go_reported"]
    assert not result["policy_output_reported"] and not result["return_501_reported"]
    assert result["status"] == "incomplete"


@pytest.mark.parametrize("name", ["ready", "go", "stop", "sport.log", "client.log", "relay.log"])
def test_missing_marker_or_log(folder, name):
    (folder / name).unlink()
    assert review_shelf_return(folder.parent)["status"] == "incomplete"


@pytest.mark.parametrize("patch, issue", [
    (dict(task="different"), "request_mismatch"),
    (dict(step=40000.0), "request_mismatch"),
    (dict(started_ns=True), "invalid_window"),
    (dict(started_ns=START + 10**9), "outside_window"),
])
def test_request_conflict(folder, patch, issue):
    row = review_shelf_return(folder.parent, request={**REQUEST, **patch})
    assert issue in row["issues"] and row["status"] == "conflict"
    assert row["policy_output_reported"] and not row["agent_call_linked"]


def test_session_outside_end_bound(folder):
    result = review_shelf_return(folder.parent, request=REQUEST, ended_ns=START + 6 * 10**9 - 1)
    assert result["time_compatible"] is False and result["status"] == "conflict"


@pytest.mark.parametrize("name, text", [
    ("client.log", "相机画面超过 250 ms 未更新，已暂停策略输出。"),
    ("client.log", "other_skill 40000"),
    ("client.log", CLIENT[-1]),
    ("sport.log", "2026-12-22 18:12:12 已允许 VLA 输出。"),
    ("sport.log", "2026-12-22 18:12:01 已回到宇树常规运控 501。"),
    ("sport.log", "invalid timestamp"),
    ("relay.log", "中继停发：SONIC 指令超时"),
    ("go", "not an empty marker"),
])
def test_fault_or_duplicate_is_retained(folder, name, text):
    with (folder / name).open("a", encoding="utf-8") as stream:
        stream.write("\n" + text if name != "sport.log" else text + "\n")
    assert review_shelf_return(folder.parent)["status"] == "conflict"


def test_passive_state_is_not_standing_handback(folder):
    write_sport(folder, SPORT[:4] + ["7111(1) 返回 0，回读 1，用户写端已停止。"])
    row = review_shelf_return(folder.parent)
    assert row["status"] == "conflict" and not row["return_501_reported"]


def test_preparation_and_return_can_both_log_a_switch_to_501(folder):
    write_sport(folder, [SPORT[-2], *SPORT])
    assert review_shelf_return(folder.parent)["status"] == "native_trace_only"


def test_malformed_sport_log_does_not_erase_publish_report(folder):
    (folder / "sport.log").write_text("invalid timestamp", encoding="utf-8")
    row = review_shelf_return(folder.parent)
    assert row["status"] == "conflict" and row["policy_output_reported"]
    assert not row["return_501_reported"]


def test_nonfinite_relay_summary_is_not_a_valid_write_report(folder):
    (folder / "relay.log").write_text(
        "body_writes=10 max_leg_step_deg=1e900 max_abs_roll_pitch_deg=1\n", encoding="utf-8")
    row = review_shelf_return(folder.parent)
    assert row["issues"] == ["missing_relay_writes"]
