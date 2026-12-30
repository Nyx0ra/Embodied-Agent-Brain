"""Reproduce the two independent failures in a cancelled no-send observation."""
from hashlib import sha256
from threading import Event
from types import SimpleNamespace as NS

import pytest

from scene_memory import fixed_trial as fx, fixed_window_evidence as evidence
from scene_memory.fixed_guard import _mark
from scripts.field619 import fixed_station as console, fixed_window as window
from test_fixed_station import station, installed, transfer_case, recorder, snapshot, fake, interrupted_review


def _replace(folder, name, **updates):
    row = fx._load(folder, name)
    (folder / name).unlink()
    _mark(folder, name, dict(row, **updates))


@pytest.mark.parametrize("station", ["standby"], indirect=True)
def test_review_checks_both_unregistered_children_and_preserves_old_timeout(station, monkeypatch):
    w, run = station.window, station.run
    folder = w.folder
    _replace(folder, "receiver.json", purpose="observe")
    (run.adapter.trial.folder / "view1").mkdir(exist_ok=True)
    run.pause("preview_timeout")
    _mark(folder, "observation-failed.json", dict(ref=w.ref, error="ValueError", reason="preview_timeout",
                                                  at=fx.time_ns()))
    _mark(folder, "interrupted.json", dict(ref=w.ref))
    _mark(folder, "revoked.json", dict(ref=w.ref, at=fx.time_ns()))
    _mark(folder, "exit.json", dict(observed_ns=fx.time_ns()+1))

    def exit_proof(directory, owner, *, selection_timeout):
        assert selection_timeout and owner["purpose"] == "observe" and directory == folder
        return dict(previous=folder.name, operator="operator-a", ref=w.ref, retry_allowed=False, control_returned=None)

    monkeypatch.setattr(window, "_interruption_exit", exit_proof)
    opts = dict(purpose="observe", operator="operator-a", confirm_review=lambda r: True)
    before = window._archive_digest(folder)
    with pytest.raises(ValueError, match="missing_closed"):
        window.next_window(folder.parent, **dict(opts, purpose="transfer"))
    with pytest.raises(ValueError, match="interruption_review_required"):
        window.next_window(folder.parent, **dict(opts, confirm_review=lambda r: False))
    for item in (folder / "arm-stream-other", folder / "stop.request",
                 run.adapter.trial.folder / "grasp-dispatch.json", run.adapter.trial.folder / "view1/color.jpg"):
        item.touch()
        with pytest.raises(ValueError, match="conflicting_observation_evidence"):
            window.next_window(folder.parent, **opts)
        item.unlink()
    new = window.next_window(folder.parent, **opts)
    assert before == window._archive_digest(folder)
    review = fx._load(new, "previous-observation-review.json")
    assert review["status"] == "interrupted_selection_timeout" and review["records_sha256"] == before
    with pytest.raises(ValueError, match="cannot_authorize_transfer"):
        window.StationWindow(new, operator="operator-a", manifest="checked", purpose="transfer")
    window.cancel_unused(new)
    assert not list(window._prior_incidents(folder.parent, [folder.name, new.name]))
    (folder / "arm-stream-late").touch()
    with pytest.raises(ValueError, match="interruption_evidence_changed"):
        window.next_window(folder.parent, **opts)


def test_timeout_exit_proof_requires_an_idle_bridge(interrupted_review, monkeypatch):
    f = interrupted_review
    owner = fx._load(f, "receiver.json")
    (f / "lock-backup-hold.json").unlink()
    _replace(f, "lock-backup-ready.json", recorded_ns=35)
    initial = fx._load(f, "attached.json")["bridge"]
    prefix = evidence.STANDBY_START + b"\n"
    initial.update(purpose="observe", bridge_mode="standby", bridge_phase="idle", offset=len(prefix),
                   prefix_sha256=sha256(prefix).hexdigest())
    _replace(f, "attached.json", bridge=initial)
    log = f / "bridge.log"
    monkeypatch.setattr(window.os, "geteuid", lambda: log.stat().st_uid, raising=False)
    monkeypatch.setattr(evidence, "_log_info", lambda st, owner: [st.st_dev, st.st_ino])
    log.write_bytes(prefix + evidence._IDLE_EXIT)
    proof = window._interruption_exit(f, owner, selection_timeout=True)
    assert not proof["retry_allowed"] and proof["control_returned"] is None
    log.write_bytes(prefix + evidence._CYCLE + evidence._IDLE_EXIT)
    with pytest.raises(ValueError):
        window._interruption_exit(f, owner, selection_timeout=True)


def test_model_loading_finishes_before_the_bridge_prompt(monkeypatch):
    perception = NS(status="加载模型")
    session = NS(perception=perception, stop=Event())
    receiver = NS(web=NS(should_exit=False), app=NS(session=session))
    monkeypatch.setattr(console, "sleep", lambda wait: setattr(perception, "status", "就绪"))
    console._wait_perception(receiver)
    assert perception.status == "就绪"
    perception.status = "sensitive failure"
    with pytest.raises(ValueError, match="^stock_perception_load_failed$"):
        console._wait_perception(receiver)
    perception.status = "加载模型"
    ticks = iter([1., 152.])
    monkeypatch.setattr(console, "monotonic", lambda: next(ticks))
    with pytest.raises(ValueError, match="stock_perception_load_timeout"):
        console._wait_perception(receiver)
    monkeypatch.setattr(console, "monotonic", lambda: 1.)
    session.stop.set()
    with pytest.raises(ValueError, match="perception_start_interrupted"):
        console._wait_perception(receiver)
