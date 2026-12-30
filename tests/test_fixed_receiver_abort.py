"""Pending after first write. The original CLI runs only against an in-memory peer."""
from hashlib import sha256

import pytest

from scene_memory import fixed_trial as fx, fixed_window_evidence as evidence
from scene_memory.fixed_guard import _mark
from scene_memory.fixed_window_evidence import STANDBY_START, _IDLE_EXIT
from scripts.field619 import fixed_window as window
from test_fixed_client import _inert_peer, _station_port, client
from test_fixed_station import station, installed, transfer_case, recorder, snapshot, fake, _select, interrupted_review


pytestmark = pytest.mark.parametrize("station", ["standby"], indirect=True)


def test_active_interruption_must_have_one_takeover_and_zero_before_exit(station):
    head = STANDBY_START + b"\n"
    active = "双臂桥 平滑接管中\n双臂桥 已发权重 1，动作或保持中\n".encode()
    zero = "手臂 SDK 权重已降至 0。\n".encode()
    end = "手臂控制桥已退出。\n".encode()
    valid = head + active + zero + end
    assert not window._idle_log(valid, {}, {}, False)
    assert window._interrupted_bridge_log(valid, {}, {}, "active_record_failure")
    assert window._interrupted_bridge_log(valid, {}, {}, "cancelled_before_place")
    for raw in (head + _IDLE_EXIT, head + active + end, head + zero + end,
                head + active + active + zero + end, valid + b"late\n"):
        assert not window._interrupted_bridge_log(raw, {}, {}, "active_record_failure")
        assert not window._interrupted_bridge_log(raw, {}, {}, "cancelled_before_place")
    for kind in ("receiver_abort", "planning_failure"):
        assert not window._interrupted_bridge_log(valid, {}, {}, kind)
    review = dict(status="interrupted_grasp_active_record_failure", dispatched=True,
                  accepted=None, completed=None)
    assert window._incident_kind(review) == "active_record_failure"
    for changed in (dict(accepted=True), dict(completed=False), dict(dispatched=False)):
        assert window._incident_kind(dict(review, **changed)) is None


def test_cancelled_place_retains_grasp_only_and_no_pending_query(station):
    call = dict(run_id="r", task_id="fixed", call_id="g", invocation_ref="g.invoke")
    row = dict(status="interrupted_grasp_cancelled_before_place", ref="r", last_grasp=call,
               dispatched=True, accepted=True, completed=True, place_dispatched=False, query=None,
               physical_result_verified=False, control_returned=None, retry_allowed=False)
    assert window._incident_kind(row) == "cancelled_before_place"
    assert window._incident_call(row) == call
    for changed in (dict(accepted=None), dict(completed=None), dict(place_dispatched=True),
                    dict(query=call), dict(last_grasp=dict(call, run_id="other")),
                    dict(physical_result_verified=True), dict(control_returned=True), dict(retry_allowed=True)):
        assert window._incident_kind(dict(row, **changed)) is None


def test_place_timeout_requires_the_place_query_and_matching_grasp(station):
    def call(action):
        key = "transfer-" + "d"*32 + "." + action
        return dict(run_id="r", task_id="fixed", call_id=key, invocation_ref=key + ".invoke")

    row = dict(status="interrupted_place_timeout", ref="r", last_grasp=call("grasp"), query=call("place"),
               dispatched=True, accepted=None, completed=None, place_dispatched=True,
               physical_result_verified=False, control_returned=None, retry_allowed=False)
    assert window._incident_kind(row) == "place_timeout"
    assert window._incident_call(row) == call("place")
    for changed in (dict(completed=False), dict(place_dispatched=False), dict(query=call("grasp")),
                    dict(query=None), dict(last_grasp=dict(call("grasp"), run_id="other")),
                    dict(physical_result_verified=True), dict(control_returned=True), dict(retry_allowed=True)):
        assert window._incident_kind(dict(row, **changed)) is None


def test_interrupted_handoff_keeps_two_completed_calls_but_no_effect_or_retry(station):
    head = STANDBY_START + b"\n"
    valid = head + evidence._CYCLE + evidence._EXIT
    assert window._interrupted_bridge_log(valid, {}, {}, window._HANDOFF)
    for changed in (head + _IDLE_EXIT, head + evidence._HELD + evidence._EXIT,
                    head + evidence._CYCLE, valid + b"late\n"):
        assert not window._interrupted_bridge_log(changed, {}, {}, window._HANDOFF)

    def call(action):
        key = "transfer-" + "7"*32 + "." + action
        return dict(run_id="r", task_id="fixed", call_id=key, invocation_ref=key + ".invoke")

    row = dict(status="interrupted_handoff_after_place", ref="r", last_grasp=call("grasp"),
               last_place=call("place"), query=None, dispatched=True, accepted=True, completed=True,
               place_dispatched=True, physical_result_verified=False, control_returned=None, retry_allowed=False)
    assert window._incident_kind(row) == window._HANDOFF
    assert window._incident_call(row) == call("place")
    for change in (dict(last_place=call("grasp")), dict(last_grasp=dict(call("grasp"), run_id="other")),
                   dict(query=call("place")), dict(control_returned=True), dict(accepted=None),
                   dict(completed=None), dict(physical_result_verified=True), dict(retry_allowed=True)):
        assert window._incident_kind(dict(row, **change)) is None


def test_timeout_only_accepts_a_single_post_interruption_warning_before_zero(station):
    start = dict(start_ns=1798638700000000000)
    end = dict(observed_ns=1798638982000000000)
    prefix = STANDBY_START + b"\n" + evidence._HELD
    warning = b"1798638913.108994 [0]        tev: ddsi_udp_conn_write to udp/192.0.2.10:7410 failed with retcode -1\n"

    def check(raw):
        return window._interrupted_bridge_log(raw, start, end, "place_timeout",
                                              interrupted_ns=1798638859858075263)

    valid = prefix + warning + evidence._EXIT
    assert check(valid)
    assert not window._interrupted_bridge_log(valid, start, end, "cancelled_before_place")
    for changed in (b"", warning * 2, warning.replace(b"7410", b"7411"),
                    warning.replace(b"8913", b"8858"), warning.replace(b"8913", b"8990")):
        assert not check(prefix + changed + evidence._EXIT)
    assert not check(prefix + warning + _IDLE_EXIT)
    assert not check(valid + warning)


def test_planning_failure_never_filters_control_output(station):
    start = dict(start_ns=1798630400000000000)
    end = dict(observed_ns=1798630450000000000)
    line = b" [0]        tev: ddsi_udp_conn_write to udp/192.0.2.10:7410 failed with retcode -1\n"
    first, second = b"1798630435.856871" + line, b"1798630443.856918" + line
    def log(middle):
        return STANDBY_START + b"\n" + middle + _IDLE_EXIT
    assert window._idle_log(log(first + second), start, end, True)
    assert not window._idle_log(log(first + second), start, end, False)
    for changed in (second + first, first + first, first + b"active\n" + second,
                    first + second.replace(b":7410", b":7411"), first + second + b"\n"):
        assert not window._idle_log(log(changed), start, end, True)
    assert not window._idle_log(log(first + second)[:-1], start, end, True)
    assert not window._idle_log(log(first + second), start, dict(observed_ns=1), True)


@pytest.fixture
def aborted(station, client, monkeypatch):
    class ReceiverLost(BaseException):
        pass

    def lost(*args):
        raise ReceiverLost()

    run, w = station.run, station.window
    port, _ = _station_port(run, client, monkeypatch)
    inv = _select(run, "grasp")
    peer = _inert_peer(port, station.sensor, inv, client)
    port.select = lost
    inv.attach_guard(station.guard)
    with pytest.raises(ReceiverLost):
        client.invoke_owned(inv, owner=port)
    assert peer.trace[-2:] == ["first_write", "closed"]
    f, t = w.folder, inv.trial.folder
    for n in (1, 2):
        view = f / f"view{n}"
        view.mkdir()
        for name in ("camera.json", "capture.json", "color.jpg", f"depth-{n:03d}.png",
                     "operator-inventory.json"):
            (view / name).write_bytes(b"fixture")
    (f / "camera_diagnostics.jsonl").touch()
    keeper = w.original["keeper"]
    _mark(f, "keeper-claim.json", dict(ref=w.ref, pid=keeper["pid"]))
    _mark(f, "lock-backup-original.json", w.original)
    backup = dict(pid=9000003, process_ticks=102)
    _mark(f, "lock-backup-ready.json", dict(keeper=keeper, backup=backup, ref=w.ref,
          clock_id=w.original["clock_id"], original_sha256=fx.digest(w.original),
          status="backup_holding", recorded_ns=w.initial["start_ns"]-1))
    _mark(f, "mapped.json", dict(ref=w.ref, **w.bridge))
    _mark(f, "bridge.json", dict(ref=w.ref, **w.bridge, keeper=keeper, gate_installed=True))
    (f / "bridge.log").write_bytes(STANDBY_START + b"\n" + _IDLE_EXIT)
    at = fx.time_ns()
    _mark(f, "interrupted.json", dict(ref=w.ref, check="receiver", reason="FileNotFoundError",
                                      code="FileNotFoundError", recorded_ns=at))
    _mark(f, "exit.json", dict(**w.bridge, keeper=keeper, returncode=0, log_id=w.initial["log_id"],
                               observed_ns=at+1))
    _mark(f, "current.json", dict(w.evidence(returning=True), observed_unix_ns=at+2, ref=w.ref, backup=backup))

    def exit_proof(directory, owner, *, receiver_abort):
        assert receiver_abort and owner == w.request and directory == f
        return dict(previous=f.name, operator="operator-a", ref=w.ref, retry_allowed=False, control_returned=None,
                    keeper_sha256=fx.digest(w.original), log_sha256=sha256((f / "bridge.log").read_bytes()).hexdigest(),
                    exit_sha256=fx.digest(fx._load(f, "exit.json")))

    monkeypatch.setattr(window, "_interruption_exit", exit_proof)
    return f, t


def test_abort_review_keeps_the_original_unknown(aborted):
    f, t = aborted
    before = window._archive_digest(f)
    review = window._receiver_abort_evidence(f, "operator-a")
    assert review["dispatched"] is True and review["accepted"] is review["completed"] is None
    assert review["control_returned"] is None and review["retry_allowed"] is False
    assert review["query"]["invocation_ref"] == fx._load(t, "grasp-dispatch.json")["invocation_ref"]
    reference = {k: v for k, v in review.items() if k not in ("accepted", "completed")}
    opts = dict(purpose="observe", operator="operator-a", confirm_incident=lambda _: True, reference=reference)
    for changed in (None, dict(reference, dispatched=None), dict(reference, completed=False),
                    dict(reference, records_sha256="b"*64)):
        with pytest.raises(ValueError, match="independent_incident_review_required"):
            window.next_window(f.parent, **dict(opts, reference=changed))
    with pytest.raises(ValueError, match="different_incident_review"):
        window.next_window(f.parent, **dict(opts, reference=dict(reference, query={})))
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(f.parent, **dict(opts, purpose="transfer"))
    with pytest.raises(ValueError, match="incident_review_required"):
        window.next_window(f.parent, **dict(opts, confirm_incident=lambda _: False))
    new = window.next_window(f.parent, **opts)
    assert window._archive_digest(f) == before
    assert not (f / "closed.json").exists()
    prior = window.inspect_latest(f.parent)["previous_unresolved"]
    assert prior["query"] == review["query"] and prior["dispatched"] is True
    assert prior["accepted"] is prior["completed"] is None and not prior["retry_allowed"]
    with pytest.raises(ValueError, match="cannot_authorize_transfer"):
        window.StationWindow(new, operator="operator-a", manifest="checked", purpose="transfer")
    window.cancel_unused(new)
    with pytest.raises(ValueError, match="completed_observation_required"):
        window.next_window(f.parent, purpose="transfer", operator="operator-a")
    (t / "grasp-exit.json").touch()
    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(f.parent, purpose="observe", operator="operator-a")


def test_abort_conflicting_records_and_late_evidence_stop_review(aborted):
    f, t = aborted
    reference = window._receiver_abort_evidence(f, "operator-a")
    for path in (f / "arm-stream-other", f / "stop.request", f / "revoked.json", t / "grasp.line",
                 t / "grasp-receiver-return.json", t / "place-registration.json"):
        path.touch()
        with pytest.raises(ValueError, match="conflicting_receiver_abort_evidence"):
            window._receiver_abort_evidence(f, "operator-a")
        path.unlink()
    log = f / "bridge.log"
    raw = log.read_bytes()
    log.write_bytes(STANDBY_START + b"\n" + evidence._CYCLE + _IDLE_EXIT)
    with pytest.raises(ValueError, match="different_receiver_abort_sequence"):
        window._receiver_abort_evidence(f, "operator-a")
    log.write_bytes(raw)

    def race(review):
        assert review == reference
        (f / "camera_diagnostics.jsonl").write_bytes(b"changed")
        return True

    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(f.parent, purpose="observe", operator="operator-a", reference=reference, confirm_incident=race)
    assert list(f.parent.iterdir()) == [f]


def test_abort_live_review_demands_the_same_idle_bridge_and_free_resources(interrupted_review, monkeypatch):
    from scripts.field619 import fixed_service

    f = interrupted_review

    def replace(name, **changes):
        updated = dict(fx._load(f, name), **changes)
        (f / name).unlink()
        _mark(f, name, updated)
        return updated

    owner = replace("receiver.json", purpose="transfer")
    keeper = replace("keeper.json", purpose="transfer")
    replace("lock-backup-original.json", purpose="transfer")
    replace("lock-backup-ready.json", original_sha256=fx.digest(keeper), recorded_ns=35)
    (f / "lock-backup-hold.json").unlink()
    (f / "revoked.json").unlink()
    initial = fx._load(f, "attached.json")["bridge"]
    prefix = STANDBY_START + b"\n"
    initial.update(purpose="transfer", bridge_mode="standby", bridge_phase="idle", offset=len(prefix),
                   prefix_sha256=sha256(prefix).hexdigest())
    replace("attached.json", bridge=initial)
    log = f / "bridge.log"
    monkeypatch.setattr(window.os, "geteuid", lambda: log.stat().st_uid, raising=False)
    monkeypatch.setattr(evidence, "_log_info", lambda st, owner: [st.st_dev, st.st_ino])
    log.write_bytes(prefix + _IDLE_EXIT)
    stamp = log.stat().st_mtime_ns
    replace("exit.json", observed_ns=stamp)
    review = window._interruption_exit(f, owner, receiver_abort=True)
    assert not review["retry_allowed"] and review["control_returned"] is None
    replace("exit.json", observed_ns=stamp-1)
    with pytest.raises(ValueError, match="bridge_publication_not_excluded"):
        window._interruption_exit(f, owner, receiver_abort=True)
    replace("exit.json", observed_ns=stamp)

    _mark(f, "revoked.json", dict(ref=owner["ref"]))
    with pytest.raises(ValueError, match="active_bridge_exit_not_proven"):
        window._interruption_exit(f, owner, failure_kind="active_record_failure")
    log.write_bytes(prefix + evidence._HELD + evidence._EXIT)
    replace("exit.json", observed_ns=log.stat().st_mtime_ns)
    with pytest.raises(ValueError, match="bridge_publication_not_excluded"):
        window._interruption_exit(f, owner, failure_kind="planning_failure")
    active = window._interruption_exit(f, owner, failure_kind="active_record_failure")
    assert active["control_returned"] is None and active["retry_allowed"] is False

    def busy(_):
        raise ValueError("occupied")

    monkeypatch.setattr(fixed_service, "require_vacant_endpoints", busy)
    with pytest.raises(ValueError, match="occupied"):
        window._interruption_exit(f, owner, failure_kind="active_record_failure")
    (f / "revoked.json").unlink()
    log.write_bytes(prefix + _IDLE_EXIT)
    replace("exit.json", observed_ns=log.stat().st_mtime_ns)
    with pytest.raises(ValueError, match="occupied"):
        window._interruption_exit(f, owner, receiver_abort=True)
