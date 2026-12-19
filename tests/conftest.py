"""Public checkout only. Use example task names in scripted host fixtures."""
import pytest


@pytest.fixture
def example_shelf_catalog(monkeypatch):
    # Tests using this fixture exercise correlation with an example catalog.
    # The unmodified host must still reject mismatches in test_topagent_readonly.
    from importlib.util import find_spec
    if find_spec("agent_v1") and find_spec("agent_v1.whole_body"):
        from agent_v1.whole_body import WHOLE_BODY
        from scene_memory.topagent_skills import SHELF

        if SHELF != "example_shelf":
            return
        _, *spec = WHOLE_BODY["shelve_bowl"]
        monkeypatch.setitem(WHOLE_BODY, "shelve_bowl", (SHELF, *spec))
