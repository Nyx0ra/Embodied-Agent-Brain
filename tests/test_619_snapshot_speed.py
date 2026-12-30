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
    health = root / "health.py"
    health.write_text("from pathlib import Path\ndef read(): return Path('value').read_text()\n", encoding="ascii")
    module = root / "dashboard.py"
    module.write_text(
        "import health\nfrom pathlib import Path\n"
        "def sample():\n"
        "    Path('called').touch()\n"
        "    return [health.read()]\n", encoding="ascii")
    (root / "json.py").write_text("raise AssertionError('local json must not run')", encoding="ascii")
    (root / "value").write_text("before")
    monkeypatch.setattr(status.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(status, "_PYTHON", [sys.executable, *status._PYTHON[1:]])
    monkeypatch.setattr(status, "READER", {p.name: sha256(p.read_bytes()).hexdigest() for p in (module, health)})
    monkeypatch.setattr(status, "workstation_clock_id", lambda: "a" * 16)
    monkeypatch.setattr(status, "_channels", lambda path: {"read": (path / "value").read_text()})
    return root


def test_preparation_does_not_cache_status_or_channels(dashboard, monkeypatch):
    with status.prepare_snapshot() as sample:
        assert not (dashboard / "called").exists()
        (dashboard / "value").write_text("after")
        start = status.time.monotonic()
        with monkeypatch.context() as hot:
            hot.setattr(status, "sha256", lambda _: pytest.fail("post-click reader rehash"))
            row = sample()
        assert start <= row["started_s"] <= row["sampled_s"]
        assert row["rows"] == ["after"] and row["channels"] == {"read": "after"}
        with pytest.raises(ValueError, match="consumed"):
            sample()
    assert (dashboard / "called").exists()
    assert status.read_snapshot()["rows"] == row["rows"]


def test_fixed_click_uses_live_monitor_without_blocking_on_radar(dashboard, monkeypatch):
    health = dashboard / "health.py"
    module = dashboard / "dashboard.py"
    health.write_text("RADAR='radar'\nMONITOR='monitor'\n", encoding="ascii")
    module.write_text(
        "import health\nfrom pathlib import Path\n"
        "def read(path):\n"
        "    Path(path).touch()\n"
        "    return {'value': Path('value').read_text()}\n"
        "def sample():\n"
        "    radar=read(health.RADAR)\n"
        "    return [['MID-360',bool(radar),'imu'],['monitor',True,read(health.MONITOR)['value']]]\n",
        encoding="ascii")
    monkeypatch.setattr(status, "READER", {p.name: sha256(p.read_bytes()).hexdigest() for p in (module, health)})
    with status.prepare_snapshot(fixed_click=True) as sample:
        assert not (dashboard / "monitor").exists()
        (dashboard / "value").write_text("live")
        row = sample()
    assert row["source"] == "g1config.dashboard.fixed_click"
    assert row["rows"] == [["MID-360", None, "not_sampled"], ["monitor", True, "live"]]
    assert (dashboard / "monitor").exists() and not (dashboard / "radar").exists()
    assert status.read_snapshot()["rows"][0][1] is True and (dashboard / "radar").exists()


@pytest.mark.parametrize("channel", ["body", "arm", "nav", "handoff_session", "interlock", "field_pending"])
def test_channel_change_while_dashboard_pending_stops_sample(dashboard, monkeypatch, channel):
    states = iter(({channel: False}, {channel: True}))
    monkeypatch.setattr(status, "_channels", lambda root: next(states))
    with status.prepare_snapshot() as sample:
        with pytest.raises(ValueError, match="channels_changed_during_sample"):
            sample()
        with pytest.raises(ValueError, match="consumed"):
            sample()


@pytest.mark.parametrize("reason", ["cancel", "dashboard", "health", "clock", "timeout"])
def test_no_sample_on_cancel_reader_change_or_late_use(dashboard, monkeypatch, reason):
    with status.prepare_snapshot() as sample:
        if reason in ("dashboard", "health"):
            (dashboard / (reason + ".py")).write_text("raise AssertionError()")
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
