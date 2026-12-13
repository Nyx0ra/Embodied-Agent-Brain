"""Optional pinned-host replay, always isolated from the project's imports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_v5_search_feedback_and_native_host_recovery(tmp_path):
    checkout = os.environ.get("V5_619_CHECKOUT")
    if not checkout:
        pytest.skip("set V5_619_CHECKOUT to the clean 48426ab checkout for the real host replay")
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "replay"
    env = dict(os.environ, PYTHONUTF8="1",
               PYTHONPATH=os.pathsep.join(("third_party",
                                           os.environ.get("PYTHONPATH", ""),
                                           checkout)))
    subprocess.run([sys.executable, "-B", "-m", "scripts.replay_619_v5", "--checkout", checkout, "--out", out],
                   cwd=root, env=env, check=True, timeout=60)
    record = json.loads((out / "replay.json").read_bytes())
    assert not record["original_scene"] and not record["physical_result_verified"] and not record["model_calls"]
    assert record["direct"]["offered"] == [85, 179]
    initial = json.loads((out / "retry/initial/summary.json").read_bytes())
    assert initial["unresolved_tables"] == [179] and initial["refuted_tables"] == [85]
    assert initial["search_outcome"] == "unresolved"
    last = json.loads((out / "retry/resume/hypothesis-01/feedback.json").read_bytes())
    assert last["anchor_id"] == 179 and last["conclusion"] == "success"
    assert last["navigation"]["request_id"] == record["retry"]["answer"]["evidence_refs"]["nav_request_id"]
    assert record["retry"]["session"] == record["stale"]["session"]
    assert record["pending"]["blocked"] == "awaiting_evidence"
    assert not (out / "pending/resume").exists()
