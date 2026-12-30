"""Check edited copies of the 619 source snapshot without starting any service."""
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pytest

from scripts.field619 import fixed_assembly, fixed_client, fixed_service


@pytest.fixture
def station_copy(tmp_path, monkeypatch):
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source or not (Path(source) / "grasp/skills/protocol.py").is_file():
        pytest.skip("requires reviewed station sources")
    source = Path(source).resolve()
    base = tmp_path / "robot"
    for relative in {*fixed_service.reviewed_files(source), *fixed_service.DISPLAY_ASSETS}:
        target = base / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / relative, target)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return base


def test_display_drift_is_audited_and_client_starts_offline(station_copy, caplog):
    style = "grasp/web/static/style.css"
    edited = station_copy / style
    edited.write_bytes(edited.read_bytes() + b"\n/* local compatibility check */\n")
    old_page = "grasp/web/index.html"
    (station_copy / old_page).unlink()
    observed = {}
    checked = fixed_service.reviewed_files(station_copy, display_audit=observed)
    assert not set(observed).intersection(checked)
    assert observed[style] == dict(reviewed_sha256=fixed_service.DISPLAY_ASSETS[style],
                                   observed_sha256=sha256(edited.read_bytes()).hexdigest())
    assert observed[old_page]["observed_sha256"] is None
    assert style in caplog.text and observed[style]["observed_sha256"] in caplog.text
    client = fixed_client.OriginalClient.workstation()
    assert client.path == str(station_copy / "grasp/.skills.sock")


def test_changed_grasp_protocol_still_blocks_assembly(station_copy):
    relative = "grasp/skills/protocol.py"
    protocol = station_copy / relative
    before = protocol.read_bytes()
    after = before.replace(b"    method: Literal", b"    action_mode: Literal", 1)
    assert after != before
    protocol.write_bytes(after)
    with pytest.raises(ValueError, match="unreviewed_sources grasp/skills/protocol.py"):
        fixed_service.reviewed_files(station_copy)


def test_real_stop_assembly_uses_no_stock_display_assets(station_copy, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    for relative in fixed_service.DISPLAY_ASSETS:
        (station_copy / relative).unlink()
    (station_copy / "grasp/web/static").rmdir()
    if os.name == "nt":
        from scripts.field619 import fixed_arm_gate, fixed_arm_stream

        # Windows cannot validate Linux peer credentials/directory modes.
        # Substitute only those preconditions for this in-memory Web check.
        monkeypatch.setattr(fixed_assembly, "os", SimpleNamespace(getpid=lambda: 17, geteuid=lambda: 23))
        monkeypatch.setattr(fixed_assembly, "_process_ticks", lambda _: 31)
        monkeypatch.setattr(fixed_arm_gate, "isabs", os.path.isabs)
        monkeypatch.setattr(fixed_arm_stream, "isabs", os.path.isabs)
        monkeypatch.setattr(fixed_arm_stream, "_directory", lambda path, _: (path.stat().st_dev, path.stat().st_ino))
    folder = tmp_path / "in-memory-assembly"
    folder.mkdir(mode=0o700)
    report = fixed_assembly.assembly(station_copy, folder)
    assert report["status"] == "assembled_without_start"
    assert report["web_health_checked"]
    assert report["authenticated_software_stop"] and report["stop_only_page"] and report["ordinary_web_routes_blocked"]
    assert all(row["observed_sha256"] is None for row in report["display_assets"].values())
    assert not report["service_started"] and not report["sent"] and report["real_connections"] == 0
