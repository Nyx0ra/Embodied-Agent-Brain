"""Use a disposable local module to verify the one-shot reader, never a real dashboard."""
from hashlib import sha256
import sys
from types import SimpleNamespace

import pytest

from scripts.field619 import read_status as status


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    root = tmp_path / "robot" / "g1config"
    root.mkdir(parents=True)
    module = root / "dashboard.py"
    module.write_text(
        "from pathlib import Path\n"
        "def sample():\n"
        "    Path('called').touch()\n"
        "    return [Path('value').read_text()]\n", encoding="ascii")
    (root / "value").write_text("before")
    monkeypatch.setattr(status.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(status, "_PYTHON", [sys.executable, "-s", "-E", "-B", "-S", "-c"])
    monkeypatch.setattr(status, "READER", {module.name: sha256(module.read_bytes()).hexdigest()})
    monkeypatch.setattr(status, "workstation_clock_id", lambda: "a" * 16)
    monkeypatch.setattr(status, "_channels", lambda path: {"read": (path / "value").read_text()})
    return root


def test_preparation_does_not_cache_status_or_channels(dashboard):
    with status.prepare_snapshot() as sample:
        assert not (dashboard / "called").exists()
        (dashboard / "value").write_text("after")
        start = status.time.monotonic()
        row = sample()
        assert start <= row["started_s"] <= row["sampled_s"]
        assert row["rows"] == ["after"] and row["channels"] == {"read": "after"}
        with pytest.raises(ValueError, match="consumed"):
            sample()
    assert (dashboard / "called").exists()
    assert status.read_snapshot()["rows"] == row["rows"]


@pytest.mark.parametrize("channel", ["body", "arm", "nav", "handoff_session", "interlock", "field_pending"])
def test_channel_change_while_dashboard_pending_stops_sample(dashboard, monkeypatch, channel):
    states = iter(({channel: False}, {channel: True}))
    monkeypatch.setattr(status, "_channels", lambda root: next(states))
    with status.prepare_snapshot() as sample:
        with pytest.raises(ValueError, match="channels_changed_during_sample"):
            sample()
        with pytest.raises(ValueError, match="consumed"):
            sample()


@pytest.mark.parametrize("reason", ["cancel", "source", "clock", "timeout"])
def test_no_sample_on_cancel_reader_change_or_late_use(dashboard, monkeypatch, reason):
    with status.prepare_snapshot() as sample:
        if reason == "source":
            (dashboard / "dashboard.py").write_text("raise AssertionError()")
        elif reason == "clock":
            monkeypatch.setattr(status, "workstation_clock_id", lambda: "b" * 16)
        elif reason == "timeout":
            later = status.time.monotonic() + 26
            monkeypatch.setattr(status, "time", SimpleNamespace(monotonic=lambda: later))
        if reason != "cancel":
            with pytest.raises(ValueError, match="changed|expired"):
                sample()
    assert not (dashboard / "called").exists()
    with pytest.raises(ValueError, match="consumed"):
        sample()
