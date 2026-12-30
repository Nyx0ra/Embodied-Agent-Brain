"""Positive local refusal versus ambiguous send outcomes. All peers are memory doubles."""
from hashlib import sha256
import json

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.fixed_sender import review_write_refusal
from test_fixed_guard import (guarded, installed, transfer_case, recorder, snapshot, fake,
                              client, _station_port, _send, _select)


def _expire(case, monkeypatch, stage):
    trial = case.run.adapter.trial
    obj, method = ((trial, "ownership_reader") if stage == "submit" else (case.guard, "arm"))
    original = getattr(obj, method)

    def delayed(*args):
        result = original(*args)
        case.sensor.clock = trial.views[-1]["capture"]["dexhand"]["stamp"] + .265
        return result

    monkeypatch.setattr(obj, method, delayed)


@pytest.mark.parametrize("action,stage", [("grasp", "submit"), ("place", "dispatch")])
def test_connected_cli_refusal_remains_terminal(guarded, client, monkeypatch, action, stage):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    if action == "place":
        _send(case, client, monkeypatch, port, "grasp")
    inv = _select(case.run, action)
    folder = inv.trial.folder
    _expire(case, monkeypatch, stage)
    reason = "expired_frame_at_submission"
    with pytest.raises(ValueError, match=reason):
        _send(case, client, monkeypatch, port, action, selected=inv)
    assert case.traces[-1] == ["created", "connect", "peer_identity", "closed"]
    assert action not in case.calls and case.guard.phase == "hold" and case.run.adapter.lease.owner
    record = review_write_refusal(folder, action)
    assert record["invocation_ref"] == inv.call["invocation_ref"]
    assert record["stage"] == action + "-" + stage and record["reason"] == reason
    assert record["connected"] and not record["sent"] and not record["write_called"]
    assert record["exit_code"] == 1 and record["stderr"] == ""
    expected = json.dumps(dict(finished=True, status="failed", verified=False, error=reason)) + "\n"
    assert record["stdout"] == expected and record["stdout_sha256"] == sha256(expected.encode()).hexdigest()
    assert not any(folder.glob("quarantine-*"))
    for suffix in ("-unknown.json", "-dispatch.json", "-unsent.json", "-client-stop.json", ".line"):
        assert not (folder / (action + suffix)).exists()
    with pytest.raises(ValueError):
        case.run.deliver(inv, client=client, owner=port)
    report = case.run.inspect()
    index = int(action == "place")
    child = report["children"][index]
    assert child["write_refused"] is True and child["dispatched"] is False
    assert report["query"] is None and not report["resume_allowed"]
    # A later callback is quarantined even when it repeats the same failure.
    with pytest.raises(ValueError, match="unexpected_or_late_reply"):
        inv.receive_exit(request=record["request"], invocation_ref=record["invocation_ref"],
                         stdout=expected.encode(), stderr=b"", exit_code=1)
    assert review_write_refusal(folder, action) is None
    late = case.run.inspect()
    assert late["children"][index]["dispatched"] is None
    assert late["query"]["invocation_ref"] == inv.call["invocation_ref"]


def test_recheck_refuses_altered_or_conflicting_originals(guarded, client, monkeypatch):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    _expire(case, monkeypatch, "submit")
    with pytest.raises(ValueError, match="expired_frame_at_submission"):
        _send(case, client, monkeypatch, port, "grasp")
    folder = case.run.adapter.trial.folder
    assert review_write_refusal(folder, "grasp")
    for file, field, replacement in (
        ("grasp-write-refused", "refused_ns", 1), ("grasp-write-refused", "stdout", "failed"),
        ("grasp-write-refused", "exit_code", True), ("grasp-write-refused", "wire_sha256", "x"),
        ("grasp-write-refused", "write_called", True), ("grasp-boundary", "checked_s", 1),
        ("grasp-wire", "clock_id", "d" * 16), ("grasp-wire", "line", "{}\n"),
        ("grasp-registration", "invocation_ref", "another"), ("guard-bound", "listener", [1, 2, 3]),
        ("pause", "reason", "stopped_before_first_write"),
    ):
        path = folder / (file + ".json")
        old = path.read_bytes()
        path.write_text(json.dumps(dict(json.loads(old), **{field: replacement})), encoding="utf-8")
        assert review_write_refusal(folder, "grasp") is None, field
        path.write_bytes(old)
    for suffix in ("-unknown.json", "-dispatch.json", "-receiver-return.json", "-service.json", ".line"):
        path = folder / ("grasp" + suffix)
        path.write_bytes(b"{}")
        assert review_write_refusal(folder, "grasp") is None, suffix
        path.unlink()
    assert review_write_refusal(folder, "grasp")


@pytest.mark.parametrize("fault", ["delay", "partial", "same_error_during_write", "wrong_cli"])
def test_ambiguous_client_failure_stays_unknown(guarded, client, monkeypatch, fault):
    case = guarded
    port, _ = _station_port(case.run, client, monkeypatch)
    if fault == "same_error_during_write":
        from test_fixed_client import MemoryOwner

        def fail(self, data):
            self.trace.append("first_write")
            raise ValueError("expired_frame_at_submission")

        monkeypatch.setattr(MemoryOwner, "sendall", fail)
    if fault == "wrong_cli":
        _expire(case, monkeypatch, "submit")
        original = client._invoke

        def altered(*args):
            raw, connection = original(*args)
            return dict(raw, exit_code=0), connection

        monkeypatch.setattr(client, "_invoke", altered)
    with pytest.raises(ValueError):
        _send(case, client, monkeypatch, port, "grasp", fault=fault)
    folder = case.run.adapter.trial.folder
    assert ("first_write" in case.traces[-1]) == (fault in ("partial", "same_error_during_write"))
    assert not (folder / "grasp-write-refused.json").exists()
    assert review_write_refusal(folder, "grasp") is None
    assert fx._load(folder, "grasp-unknown.json")["sent"] is None
    assert next(folder.glob("quarantine-*.stdout")).read_bytes()
    assert case.guard.phase == "hold" and case.run.adapter.lease.owner
