"""Fail closed when the installed continuation loses a required call form."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scene_memory.topagent_entry import reviewed_bridge


@pytest.mark.parametrize("invalid", ["inspect_fixed_host", "connect_story", "story_evidence"])
def test_incompatible_native_continuation_does_not_fall_back(tmp_path, monkeypatch, caplog, invalid):
    source = tmp_path / "continuation.py"
    source.write_bytes(b"# separate local continuation\n")

    def unused(*args, **kwargs):
        raise AssertionError("assembly must not call continuation ports")

    def invalid_connect(instruction, *, number):
        return unused(instruction, number)

    def invalid_evidence(run_id, task_id, *, folder, **kwargs):
        return unused(run_id, task_id, folder, **kwargs)

    exports = dict.fromkeys(("fixed_host", "inspect_fixed_host", "story_evidence", "connect_story",
                             "story_progress", "reviewed_session_class", "story_registry"), unused)
    exports[invalid] = {"inspect_fixed_host": None, "connect_story": invalid_connect,
                        "story_evidence": invalid_evidence}[invalid]
    bridge_module = ModuleType("agent_v1.scene_bridge")
    bridge_module.continuation = SimpleNamespace(__file__=str(source), **exports)
    monkeypatch.setitem(sys.modules, "agent_v1.scene_bridge", bridge_module)
    with pytest.raises(ValueError, match="incompatible_topagent_continuation"):
        reviewed_bridge()
    assert invalid in caplog.text
