"""No controller, camera or service. Logs use the original offline bridge doubles."""
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import stat

import pytest

from scene_memory import field_cup_return as native, fixed_bridge as bridge
from scene_memory.fixed_bridge import (
    begin_bridge, finish_bridge, review_bridge_return, review_bridge_start,
)
from test_field_cup_return import GOOD, append, logs
from test_g1config_status import snapshot


CLOCK = "c" * 16
NS = 1_800_000_000_000_000_000


def _request(action):
    n = 1 if action == "grasp" else 2
    return dict(run_id="r", task_id="fixed", call_id=f"c{n}", scene_version=n,
                hand="right", action=action)


def _operator(action, returning=False):
    row = dict(_request(action), operator="operator-a", source="operator_visual_review",
               state_ref="check3" if returning else f"check-{action}", clock_id=CLOCK,
               handoff="returned" if returning else "confirmed", hand_state="empty",
               standing_confirmed=True, sole_operator=True, workspace_clear=True,
               observed_monotonic_s=30.01)
    if action == "place" and not returning:
        row.update(hand_state="holding", holding_ref="carry-after-c1")
    return row


def _window(action):
    scope = {k: _request(action)[k] for k in native.SCOPE}
    started = NS - (2_000_000_000 if action == "grasp" else 0)
    return dict(scope, bridge_id=[1, 200, 333], pid=91, source="bridge_stdout",
                log_id=[1, 400], offset=45, start_ns=started)


def _start(snapshot, action="grasp"):
    window = _window(action)
    snapshot["observed_unix_ns"] = window["start_ns"] + 50_000_000
    snapshot["channels"].update(body="shared", arm="exclusive")
    snapshot["rows"][-2:] = [["手臂桥", True, "监听中"], ["DexHand", True, "Skill 接口"]]
    return dict(request=_request(action), snapshot=snapshot, window=window,
                operator=_operator(action), now=30.10, clock_id=CLOCK,
                previous=_window("grasp") if action == "place" else None)


def _return(snapshot):
    window = _window("place")
    release = dict(deepcopy(window), end_ns=NS + 1_000_000_000,
                   lines=[native.ZERO, native.EXIT], end_offset=45 + len(GOOD))
    snapshot["observed_unix_ns"] = release["end_ns"] + 40_000_000
    return dict(request=_request("place"), snapshot=snapshot, window=window, release=release,
                operator=_operator("place", returning=True), now=30.10, clock_id=CLOCK)


def _closed(report):
    assert all(report[k] is False for k in ("sent", "retry_allowed", "execution_authorized",
                                            "physical_result_verified", "allows_motion", "stop_verified"))


def _paused(report):
    _closed(report)
    assert report["status"] == "paused" and report["reason"] and report["control_returned"] is None


def test_bridge_on_dedicated_stdout_and_return_are_read_only(logs, monkeypatch):
    root, log, _ = logs
    req = _request("place")
    # fd 1 is mapped to the fixture's log. An arbitrary transcript is not evidence.
    other = log.with_name("another.log")
    other.write_bytes(GOOD)
    assert begin_bridge(root, req, log_path=other)["reason"] == "bridge_stdout_not_logged"
    assert begin_bridge(root, req, log_path=other.parent).get("reason")
    assert begin_bridge(root, req, log_path=Path("arm.log")).get("reason")
    assert begin_bridge(root, req, log_path=root/"missing.log").get("reason")
    log.rename(other.with_suffix(".old"))
    monkeypatch.setattr(bridge, "_tmux", lambda *args: b"")
    assert begin_bridge(root, req)["reason"] == "unique_arm_pane_required"
    original = Path.stat
    # Existing custom stdout points to a different dedicated file.
    monkeypatch.setattr(Path, "stat", lambda p, **kw: original(other if p.name == "1" else p, **kw))
    window = begin_bridge(root, req, log_path=other)
    assert window["pid"] == 91 and window["offset"] == len(GOOD)
    append(other, window, GOOD)
    assert finish_bridge(root, req, window, log_path=other)["lines"] == [native.ZERO, native.EXIT]
    assert finish_bridge(root, req, window, log_path=log).get("reason")
    assert other.read_bytes() == GOOD * 2


@pytest.mark.parametrize("extra, elapsed_ns", [
    (b"", 2_000_000), ("保持 bad feedback\n".encode(), 2_000_000), (b"", 0),
])
def test_native_stdout_allows_no_unaccounted_output(logs, snapshot, monkeypatch, extra, elapsed_ns):
    root, log, _ = logs
    # append() timestamps the new bytes at start + 1 ms. On Windows two
    # wall-clock reads can share a tick even after the file has advanced.
    stamps = iter((NS, NS + elapsed_ns))
    monkeypatch.setattr(native, "time", SimpleNamespace(time_ns=lambda: next(stamps)))
    case = _return(snapshot)
    window = begin_bridge(root, case["request"])
    append(log, window, extra + GOOD)
    release = finish_bridge(root, case["request"], window)
    assert release["lines"] == [native.ZERO, native.EXIT]
    snapshot["observed_unix_ns"] = release["end_ns"] + 30_000_000
    result = review_bridge_return(**dict(case, window=window, release=release))
    if extra or elapsed_ns == 0:
        _paused(result)
        assert result["reason"] == "bridge_release_unconfirmed"
    else:
        assert result["control_returned"] is True


@pytest.fixture
def arm_pane(logs, monkeypatch):
    root, log, proc = logs
    log.rename(log.with_name("old.log"))
    row = dict(server="42", session="$0", window="@9", role="agent-arm", tty="/dev/pts/11",
               id="%13", pid="91", dead="0", history="2", limit="2000", h="4", w="162", mode="0",
               alt="0", x="0", y="3", keep="on", rc="")
    original = [b"private", b"unrelated", b"", b"intro", bridge._START]
    data = SimpleNamespace(row=row, lines=original, capture_count=0, duplicate=False)

    def tmux(*args):
        if args[0] == "list-panes":
            assert args[1:4] == ("-a", "-f", "#{==:#{@g1_role},agent-arm}")
            return (("|".join(row.values()) + "\n") * (2 if data.duplicate else 1)).encode()
        assert args == ("capture-pane", "-p", "-t", "%13", "-S", "-", "-E", "-")
        data.capture_count += 1
        return b"\n".join(data.lines) + b"\n\n"

    def dead(delta=None):
        delta = [b"^C" + native.ZERO.encode(), native.EXIT.encode()] if delta is None else delta
        row.update(dead="1", rc="0", history=str(2 + len(delta)))
        data.lines = original + delta

    monkeypatch.setattr(bridge, "_tmux", tmux)
    monkeypatch.setattr(bridge, "_foreground", lambda pid, tty: ([5, 6], 777))
    monkeypatch.setattr(bridge, "Path", lambda path: proc if path == "/proc" else Path(path))
    stamps = iter((NS - 2_000_000_000, NS, NS + 1_000_000_000))
    monkeypatch.setattr(bridge, "time", SimpleNamespace(time_ns=lambda: next(stamps)))
    data.dead = dead
    return root, data


def test_same_arm_pane_evidence_does_not_store_terminal_text(arm_pane, snapshot):
    root, data = arm_pane
    req = _request("place")
    first = begin_bridge(root, _request("grasp"))
    window = begin_bridge(root, req)
    assert window["source"] == "bridge_tmux"
    assert window["pane"]["pane"] == "%13" and window["offset"] == 5
    case = _start(deepcopy(snapshot), "place")
    case["snapshot"]["observed_unix_ns"] = window["start_ns"] + 50_000_000
    ready = review_bridge_start(**dict(case, window=window, previous=first))
    assert ready["status"] == "ready", ready["reason"]
    data.dead()
    release = finish_bridge(root, req, window)
    assert release["lines"] == [native.ZERO, native.EXIT]
    returned = _return(snapshot)
    snapshot["observed_unix_ns"] = release["end_ns"] + 30_000_000
    # The independent web listener can survive the verified bridge release.
    snapshot["rows"][-1][1:] = [True, "Skill 接口"]
    result = review_bridge_return(**dict(returned, window=window, release=release))
    assert result["control_returned"] is True
    assert not any(word in repr([window, release, result]) for word in ("intro", "unrelated", "private"))
    _closed(result)


@pytest.mark.parametrize("changes", [
    dict(pid="990"), dict(role="agent"), dict(tty="/dev/tty"), dict(keep="off"),
    dict(mode="1"), dict(alt="1"), dict(x="2"), dict(history="2000"), dict(dead="1")
])
def test_never_capture_a_different_or_unproven_pane(arm_pane, changes):
    root, data = arm_pane
    data.row.update(changes)
    assert begin_bridge(root, _request("grasp")).get("reason") and data.capture_count == 0


def test_ambiguous_window_or_unknown_bridge_output_prevents_start(arm_pane):
    root, data = arm_pane
    data.duplicate = True
    assert begin_bridge(root, _request("grasp")).get("reason") and data.capture_count == 0
    data.duplicate = False
    data.lines[-1] = "保持 未知异常".encode()
    assert begin_bridge(root, _request("grasp"))["reason"] == "bridge_startup_unconfirmed"


@pytest.mark.parametrize("changes", [
    dict(id="%333"), dict(tty="/dev/pts/6"), dict(server="43"), dict(session="$1"),
    dict(dead="0"), dict(rc="1"), dict(rc=""), dict(pid="999"), dict(window="@10"), dict(w="100")
])
def test_exit_must_be_same_dead_window(arm_pane, changes):
    root, data = arm_pane
    req = _request("place")
    window = begin_bridge(root, req)
    data.dead()
    data.row.update(changes)
    assert finish_bridge(root, req, window).get("reason") and data.capture_count == 1


@pytest.fixture
def retained_child(arm_pane):
    root, data = arm_pane
    req = _request("place")
    window = begin_bridge(root, req)
    data.dead()
    data.row.update(rc="")
    proc = bridge.Path("/proc") / str(window["pid"])
    proc.mkdir()
    fields = ["Z", data.row["server"]] + ["0"] * 48
    fields[19] = str(window["process_ticks"])
    path = proc / "stat"

    def write():
        path.write_text("91 (app ) name) " + " ".join(fields), encoding="ascii")

    write()
    return root, req, window, data, fields, write


@pytest.mark.parametrize("rc", ["", "0"])
def test_clean_zombie_needs_same_pane_and_kernel_status(retained_child, snapshot, rc):
    root, req, window, data, _, _ = retained_child
    data.row.update(rc=rc)
    release = finish_bridge(root, req, window)
    assert release["exit_source"] == "proc_zombie" and release["pane_dead_status"] == rc
    assert release["lines"] == [native.ZERO, native.EXIT]
    assert not release.get("execution_authorized")
    case = dict(_return(snapshot), window=window, release=release)
    snapshot["observed_unix_ns"] = release["end_ns"] + 30_000_000
    report = review_bridge_return(**case)
    assert report["status"] == "returned"
    _closed(report)
    for source, status in (("tmux", ""), ("proc_zombie", "1"), (None, rc)):
        conflict = dict(release, exit_source=source, pane_dead_status=status)
        _paused(review_bridge_return(**dict(case, release=conflict)))
    snapshot["channels"]["arm"] = "exclusive"
    _paused(review_bridge_return(**case))


@pytest.mark.parametrize("index, value", [(0, "S"), (0, "R"), (0, "X"), (1, "7"),
                                          (19, "778"), (49, "9"), (49, "256"), (49, "")])
def test_tmux_zero_cannot_mask_live_reused_or_failed_child(retained_child, index, value):
    root, req, window, data, fields, write = retained_child
    fields[index] = value
    write()
    for rc in ("", "0"):
        data.row.update(rc=rc)
        assert finish_bridge(root, req, window).get("reason") and data.capture_count == 1


@pytest.mark.parametrize("change", ["exit_status", "history", "no_zero", "socket", "reused_pid"])
def test_zombie_alone_never_confirms_release(retained_child, change, monkeypatch):
    root, req, window, data, fields, write = retained_child
    if change == "exit_status":
        data.row.update(rc="1")
    elif change == "history":
        data.lines[0] = b"changed"
    elif change == "no_zero":
        data.lines[-2] = native.ERRORS[0].encode()
    else:
        capture = bridge._capture

        def mutate(*args, **kw):
            lines = capture(*args, **kw)
            if change == "socket":
                (root / ".arm.sock").touch()
            else:
                fields[19] = "779"
                write()
            return lines

        monkeypatch.setattr(bridge, "_capture", mutate)
    assert finish_bridge(root, req, window).get("reason")


@pytest.mark.parametrize("delta", [
    [], [native.EXIT], [native.EXIT, native.ZERO], [native.ZERO, native.EXIT, "异常"],
    [native.ERRORS[0], native.ZERO, native.EXIT], ["保持 interrupted", native.ZERO, native.EXIT]
])
def test_no_stale_success_or_conflict_may_confirm_release(arm_pane, delta):
    root, data = arm_pane
    req = _request("place")
    window = begin_bridge(root, req)
    data.dead([s.encode() for s in delta])
    assert finish_bridge(root, req, window)["reason"] == "bridge_release_unconfirmed"


def test_truncated_or_replaced_pane_history_never_confirms(arm_pane):
    root, data = arm_pane
    req = _request("place")
    window = begin_bridge(root, req)
    data.dead()
    data.lines[0] = b"replaced"
    assert finish_bridge(root, req, window)["reason"] == "arm_pane_history_changed"
    data.lines.pop(0)
    assert finish_bridge(root, req, window)["reason"] == "arm_pane_incomplete"


def test_terminal_requires_matching_fds_and_foreground_process(monkeypatch):
    info = SimpleNamespace(st_mode=stat.S_IFCHR, st_dev=5, st_ino=6)
    stats = {"/dev/pts/11": info, "/proc/91/fd/1": info, "/proc/91/fd/2": info}
    fields = [b"S", b"11", b"91", b"88", b"12", b"91"] + [b"0"] * 13 + [b"777"]

    class Proc(PurePosixPath):
        def stat(self):
            return stats[str(self)]

        def read_bytes(self):
            return b"91 (test app) " + b" ".join(fields)

    monkeypatch.setattr(bridge, "Path", Proc)
    assert bridge._foreground(91, "/dev/pts/11") == ([5, 6], 777)
    fields[5] = b"999"
    with pytest.raises(ValueError, match="foreground"):
        bridge._foreground(91, "/dev/pts/11")
    stats["/proc/91/fd/2"] = SimpleNamespace(st_mode=stat.S_IFCHR, st_dev=5, st_ino=7)
    with pytest.raises(ValueError, match="stdout_not_logged"):
        bridge._foreground(91, "/dev/pts/11")


def test_only_same_bridge_reaches_control_return_and_never_grants_motion(snapshot):
    grasp = review_bridge_start(**_start(deepcopy(snapshot)))
    assert grasp["status"] == "ready" and grasp["control_returned"] is None
    place_case = _start(deepcopy(snapshot), "place")
    place_case["previous"] = grasp["window"]
    place = review_bridge_start(**place_case)
    assert place["status"] == "ready" and place["holding_ref"] == "carry-after-c1"
    released = _return(snapshot)
    released["window"] = place["window"]
    returned = review_bridge_return(**released)
    assert returned["status"] == "returned" and returned["control_returned"] is True
    assert returned["state_ref"] == "check3"
    assert all(returned[k] == v for k, v in released["request"].items())
    assert returned["end_ns"] == released["release"]["end_ns"]
    for report in (grasp, place, returned):
        _closed(report)
        assert report["pid"] == 91 and report["operator"] == "operator-a"


@pytest.mark.parametrize("change", [
    dict(reason="bridge_stdout_not_logged"), dict(reason="bridge_log_missing"),
    dict(bridge_id=[1, True, 333]), dict(pid=True), dict(log_id=[1]), dict(offset=-1),
    dict(task_id="other"), dict(start_ns=NS), dict(start_ns=NS - 3_000_000_000), dict(source="web"),
])
def test_grasp_requires_current_bridge_and_stdout(snapshot, change):
    case = _start(snapshot)
    case["window"].update(change)
    result = review_bridge_start(**case)
    _paused(result)
    if "reason" in change:
        assert result["reason"] == change["reason"]


@pytest.mark.parametrize("change", [
    None, dict(call_id="c2"), dict(run_id="other"), dict(bridge_id=[1, 200, 334]),
    dict(pid=92), dict(log_id=[1, 401]), dict(offset=46), dict(offset=44),
    dict(start_ns=NS), dict(reason="bridge_changed"),
])
def test_new_call_after_grasp_must_match_the_active_bridge(snapshot, change):
    case = _start(snapshot, "place")
    if change is None:
        case["previous"] = None
    else:
        case["previous"].update(change)
    _paused(review_bridge_start(**case))


@pytest.mark.parametrize("change", [
    dict(holding_ref=None), dict(hand_state="empty"), dict(sole_operator=1),
    dict(standing_confirmed=False), dict(handoff="returned"), dict(clock_id="a"*16),
    dict(workspace_clear=False), dict(hand="left"), dict(observed_monotonic_s=29.2),
    dict(call_id="other"), dict(action="grasp"), dict(archived=True), dict(synthetic=True),
])
def test_operator_check_cannot_be_inferred_from_locks(snapshot, change):
    case = _start(snapshot, "place")
    case["operator"].update(change)
    _paused(review_bridge_start(**case))


@pytest.mark.parametrize("change", [
    dict(nav="exclusive"), dict(nav="shared"), dict(interlock=True), dict(arm="not_observed"),
    dict(body="exclusive"), dict(field_pending=True), dict(handoff_session=True),
])
def test_conflicting_control_and_unsettled_calls_pause(snapshot, change):
    case = _start(snapshot)
    snapshot["channels"].update(change)
    _paused(review_bridge_start(**case))


@pytest.mark.parametrize("index", [0, 1, 2, 3, 7, 8])
def test_unavailable_feedback_and_offline_listeners_never_start_bridges(snapshot, index):
    case = _start(snapshot)
    snapshot["rows"][index][1:] = [None, "未监听"]
    _paused(review_bridge_start(**case))


@pytest.mark.parametrize("change", [
    dict(bridge_id=[1, 200, 334]), dict(pid=92), dict(pid=True), dict(offset=49),
    dict(log_id=[1, 401]), dict(end_offset=45), dict(lines=[native.EXIT]),
    dict(lines=[native.EXIT, native.ZERO]), dict(lines=[native.ZERO, native.ERRORS[0], native.EXIT]),
    dict(end_ns=NS), dict(end_ns=NS + 2_000_000_000), dict(call_id="c1"),
    dict(reason="bridge_process_present"), dict(reason="bridge_socket_present"),
])
def test_release_requires_fresh_matching_stdout_delta(snapshot, change):
    case = _return(snapshot)
    case["release"].update(change)
    _paused(review_bridge_return(**case))


@pytest.mark.parametrize("change", [
    dict(handoff="confirmed"), dict(hand_state="holding"), dict(standing_confirmed=False),
    dict(clock_id="a"*16), dict(sole_operator=False), dict(observed_monotonic_s=30.2),
])
def test_release_must_also_be_confirmed_by_operator(snapshot, change):
    case = _return(snapshot)
    case["operator"].update(change)
    _paused(review_bridge_return(**case))


def test_no_release_from_absent_sockets_or_zero_alone(snapshot):
    case = _return(snapshot)
    _paused(review_bridge_return(**dict(case, release=None)))
    _paused(review_bridge_return(**dict(case, operator=None)))
    _paused(review_bridge_return(**dict(case, now=31)))
    snapshot["channels"]["nav"] = "exclusive"
    _paused(review_bridge_return(**case))
    snapshot["channels"]["nav"] = "not_observed"
    snapshot["rows"][-2][1:] = [True, "监听中"]
    _paused(review_bridge_return(**case))
