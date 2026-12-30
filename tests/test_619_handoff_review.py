"""Replay retained cup incidents on copies. No device, service or process inspection."""
from pathlib import Path
from shutil import copytree

import pytest

from scene_memory.fixed_trial import _load
from scripts.field619 import fixed_progress, fixed_window as window
from scripts.field619.stage_fixed import _incident_reference
from scripts.review_619_handoff import review


@pytest.fixture
def retained():
    root = Path(__file__).resolve().parents[1] / "data/cup-review"
    if not (root / "site27-reviewed.json").is_file():
        pytest.skip("requires independent retained 619 cup evidence")
    pytest.importorskip("agent_v1.scene_bridge.continuation")
    return root


def test_handoff_incident_allows_only_a_new_observation_on_a_copy(retained, tmp_path, monkeypatch):
    source = retained / "window-00000027"
    ref = _incident_reference(retained / "site27-reviewed.json")
    replay = review(source, "operator-a")
    assert replay["review"] == {k: v for k, v in ref.items() if k != "retired_carry"}
    assert not replay["host_handback_complete"] and not replay["view3_present"]
    assert replay["interrupt_to_exit_observation_ns"] == 27_605_459
    assert ref["query"] is None and ref["completed"] is True and not ref["physical_result_verified"]
    assert ref["last_place"]["invocation_ref"].endswith(".place.invoke")
    assert not ref["retry_allowed"] and ref["control_returned"] is None

    # Isolate this incident in a scratch ledger. Only POSIX ownership and live
    # process/lock inspection are substituted. The original host replay is real.
    folder = copytree(source, tmp_path / "window-00000001")
    ref = dict(ref, previous=folder.name)
    monkeypatch.setattr(window, "_load", _load)
    monkeypatch.setattr(window, "_private", lambda _: _load(folder, "receiver.json")["directory"])
    monkeypatch.setattr(fixed_progress, "_private", window._private)
    state = fixed_progress.progress(tmp_path, _load(folder, "receiver.json")["manifest"])
    assert state["status"] == "hold" and state["phase"] == "handoff_interrupted"
    assert state["routine_candidate"] is None and not state["execution_authorized"]
    checks = []

    def exit_check(f, owner, *, failure_kind):
        assert f == folder and failure_kind == window._HANDOFF
        checks.append(owner["ref"])
        return {k: ref[k] for k in ("ref", "keeper_sha256", "exit_sha256", "log_sha256")}

    monkeypatch.setattr(window, "_interruption_exit", exit_check)
    with pytest.raises((ValueError, FileNotFoundError)):
        window.next_window(tmp_path, purpose="transfer", operator="operator-a", reference=ref)
    assert not checks
    with pytest.raises(ValueError, match="incident_review_required"):
        window.next_window(tmp_path, purpose="observe", operator="operator-a", reference=ref,
                           confirm_incident=lambda _: False)
    assert checks == [ref["ref"]]
    new = window.next_window(tmp_path, purpose="observe", operator="operator-a", reference=ref,
                             confirm_incident=lambda row: row["last_place"] == ref["last_place"])
    assert checks == [ref["ref"]] * 3
    receipt = _load(new, "previous-transfer-review.json")
    assert receipt["last_grasp"] == ref["last_grasp"] and receipt["last_place"] == ref["last_place"]
    assert window.inspect_latest(tmp_path)["previous_unresolved"]["last_place"] == ref["last_place"]
    assert receipt["new_purpose"] == "observe" and receipt["query"] is None
    with pytest.raises(ValueError, match="completed_observation_required"):
        window.next_window(tmp_path, purpose="transfer", operator="operator-a")
    assert window._archive_digest(folder) == window._archive_digest(source) == ref["records_sha256"]


def test_handoff_does_not_consume_timeout_or_conflicting_evidence(retained, tmp_path):
    timeout = retained / "window-00000025"
    if timeout.is_dir():
        old = window._interrupted_grasp_evidence(timeout, "operator-a", kind=window._PLACE_TIMEOUT)
        assert old["query"] and old["completed"] is None
        with pytest.raises(ValueError):
            review(timeout, "operator-a")
    folder = copytree(retained / "window-00000027", tmp_path / "window-00000027")
    trial, = folder.glob("transfer-*")
    for path in (trial / "view3", folder / "closed.json", folder / "stop.request"):
        path.touch()
        with pytest.raises(ValueError):
            review(folder, "operator-a")
        path.unlink()
    with (folder / "bridge.log").open("ab") as stream:
        stream.write(b"unexpected\n")
    with pytest.raises(ValueError):
        review(folder, "operator-a")
