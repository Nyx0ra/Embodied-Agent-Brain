"""Use the normal fixed entry with only the staged runtime and pinned selector."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace

import pytest

from scripts.field619 import review_runtime as runtime


def test_station_strict_user_and_failed_preflight_steps(tmp_path, monkeypatch):
    """Exercise the clean environment and strict guard with local shell stubs only."""
    from scripts.field619 import fixed_keeper as keeper

    bash = Path("C:/Program Files/Git/usr/bin/bash.exe" if os.name == "nt" else "/bin/bash")
    if not bash.is_file():
        pytest.skip("offline launcher check needs bash")
    root = tmp_path / "robot/g1config"
    cfg = root / "G1Skills/configs"
    cfg.mkdir(parents=True)
    station = Path(keeper.__file__).with_name("station").read_text(encoding="utf-8")
    shell = station[station.index("account="):station.index('"$HOME/robot/grasp/env/runtime/bin/python"')]
    assert "env -i" in shell
    # Use the real launcher environment with no executable from the workstation.
    # The only health commands here are functions in the temporary test directory.
    (cfg / "env.sh").write_text(
        'DEX_ROOT="$HOME/robot/grasp"\nG1_CAMERA_SOCKET="$DEX_ROOT/.camera.sock"\n'
        'lock=/tmp/psi0-sonic-collect.lock\n'
        '[[ ! -f mismatch ]] || DEX_ROOT=invalid\n'
        'python3() { echo "${3:-feedback}" >> stages; [[ ! -f "${3:-feedback}" ]]; }\n',
        encoding="utf-8", newline="\n")
    (root / "guard.sh").write_text(
        'set -eu\n[[ "$1" == dex && "$USER" == "$(/usr/bin/id -un)" ]]\n'
        'echo dex >> stages\n[[ ! -f dex ]]\n', encoding="utf-8", newline="\n")

    def run(args, *, cwd, check, close_fds):
        assert cwd == root and check and close_fds and args[:2] == ["/bin/bash", "-ec"]
        cmd = ('set -eu\nHOME=$PWD\nUSER=forged\nrelease=$PWD\n' + shell
               + '/bin/bash -ec ' + shlex.quote('cd "$HOME/robot/g1config"\n' + args[2]))
        env = {k: os.environ[k] for k in ("WINDIR", "SystemRoot", "TEMP", "TMP") if k in os.environ}
        env.update(PATH="/usr/bin:/bin")
        return subprocess.run([str(bash), "-ec", cmd], check=True, cwd=tmp_path, env=env, timeout=8)

    monkeypatch.setattr(keeper, "subprocess", SimpleNamespace(
        run=run, CalledProcessError=subprocess.CalledProcessError))
    paths = ["feedback", "web", "dex"]
    for failure in ("mismatch", *paths, None):
        folder = tmp_path / (failure or "ok")
        folder.mkdir(mode=0o700)
        log = root / "stages"
        log.write_bytes(b"")
        if failure:
            sentinel = root / failure
            sentinel.touch()
            with pytest.raises(ValueError, match="station_") as exc:
                keeper._prerequisites(tmp_path, folder)
            sentinel.unlink()
            record = json.loads((folder / "preflight-failed.json").read_bytes())
            expected = {"mismatch": "station_environment_mismatch", "feedback": "station_feedback_check_failed",
                        "web": "station_web_check_failed", "dex": "station_dex_guard_failed"}[failure]
            assert record["reason"] == str(exc.value) == expected
            assert set(record) == {"pid", "at", "reason"}
        else:
            keeper._prerequisites(tmp_path, folder)
            assert not (folder / "preflight-failed.json").exists()
        seen = [] if failure == "mismatch" else paths[:paths.index(failure or "dex") + 1]
        assert log.read_text().splitlines() == seen


@pytest.fixture
def reviewed_sources():
    agent = importlib.util.find_spec("agent_v1")
    brain = os.environ.get("AGENT_V1_BRAIN_ROOT")
    if not agent or not agent.origin or not brain:
        pytest.skip("Set PYTHONPATH and AGENT_V1_BRAIN_ROOT to the reviewed sources")
    topagent = Path(agent.origin).resolve().parents[1]
    if not (topagent / ".git").exists() or runtime._git(topagent, "rev-parse", "HEAD") not in runtime.TOPAGENT:
        pytest.skip("Requires local 1915506 or 8d83da9 TopAgent checkout")
    return topagent, Path(brain)


def test_clean_runtime_loads_the_fixed_entry_and_pinned_selector(reviewed_sources, record_property):
    report = runtime.review_runtime(*reviewed_sources)
    files = report["files"]
    assert report["status"] == "assembled" and report["python_3_10_syntax_checked"]
    assert report["command"][1:] == ["-E", "-s", "-B", "-m", runtime.ENTRY, "--check"]
    assert report["guarded_import"]["python_dependencies"]["agent_v1"] == "agent_v1/__init__.py"
    assert report["guarded_import"]["python_dependencies"]["scene_memory"] == "scene_memory/__init__.py"
    assert {"tkinter", "PIL"} <= report["guarded_import"]["python_dependencies"].keys()
    assert report["guarded_import"]["controlled_preapproval"] == {
        "status": "waiting_approval", "jpeg_frames": 2, "sent": False}
    assert files["agent_v1/g1_release.json"]["source"] == "topagent"
    assert files["selector/scene_memory/__init__.py"]["sha256"] == runtime.BRAIN_SHA256
    assert "agent_v1/scene.json" not in files and not any("artifacts/" in path for path in files)
    assert report["check"]["approvals"] == report["check"]["model_requests"] == 0
    assert report["check"]["sent"] is False
    record_property("fixed_runtime", json.dumps(report))


def test_isolation_detects_missing_release_catalog(reviewed_sources, monkeypatch):
    monkeypatch.setattr(runtime, "HOST", tuple(path for path in runtime.HOST if path != "agent_v1/g1_release.json"))
    with pytest.raises(RuntimeError, match=r"FileNotFoundError.*g1_release\.json"):
        runtime.review_runtime(*reviewed_sources)


def test_native_continuation_comment_drift_still_reaches_controlled_preapproval(reviewed_sources, monkeypatch):
    topagent, brain = reviewed_sources
    revision = runtime._git(topagent, "rev-parse", "HEAD")
    if runtime.TOPAGENT[revision] != "1915506_native_continuation":
        pytest.skip("requires native continuation")
    relative = "agent_v1/scene_bridge/continuation.py"
    audited = {}
    sources = runtime._sources

    def changed_source(*args, **kwargs):
        for name, data, meta in sources(*args, **kwargs):
            if name == relative:
                data += b"\n# compatibility regression on a private copy\n"
                audited["sha256"] = sha256(data).hexdigest()
                meta = dict(meta, sha256=audited["sha256"])
            yield name, data, meta

    monkeypatch.setattr(runtime, "_sources", changed_source)
    monkeypatch.setitem(runtime.TOPAGENT, revision, "compatible_native_continuation")
    report = runtime.review_runtime(topagent, brain)
    assert report["files"][relative]["sha256"] == audited["sha256"]
    assert report["check"]["entry"] == "compatible_native_continuation" and not report["check"]["sent"]
    assert report["guarded_import"]["controlled_preapproval"] == {
        "status": "waiting_approval", "jpeg_frames": 2, "sent": False}
