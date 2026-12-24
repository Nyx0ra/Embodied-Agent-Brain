"""A matched file snapshot never proves resource availability or authority."""
import pytest

from scene_memory import field_shared_shelf as shared


@pytest.fixture
def snapshot(monkeypatch):
    from hashlib import sha256
    monkeypatch.setattr(shared, "REVIEWED", sha256(b'{"a":"b"}').hexdigest())
    return dict(files={"G1config": {"a": {"git_blob": "b"}}}, matched_config_paths=True,
                profile=dict(release_run="release", release_step=40000, instruction="shelf"),
                weights=[dict(task_id="task", step=40000, run="release", artifact_id="one",
                              raw_state_dimension=41, controller_action_dimension=76, weight_sha256="abc")])


def check(snapshot):
    return shared.compare_station(snapshot, release=("task", 40000, (), "shelf"),
                                  artifact="one", weight="abc")


def test_only_shared_profile(snapshot):
    result = check(snapshot)
    assert result["status"] == "profile_matches"
    for k in ("sent", "execution_authorized", "live_resources_checked",
              "legacy_direct_compatible", "physical_result_verified"):
        assert result[k] is False


@pytest.mark.parametrize("key,value", [
    ("matched_config_paths", 1), ("files", None), ("files", {"G1Skills": {}}),
    ("profile", {}), ("weights", []), ("weights", [None]),
])
def test_missing_facts(snapshot, key, value):
    assert check(dict(snapshot, **{key: value}))["status"] == "review_station"


@pytest.mark.parametrize("field,value", [
    ("run", "other"), ("step", 40000.0), ("artifact_id", "old"), ("weight_sha256", "other"),
    ("task_id", "other"), ("controller_action_dimension", 41), ("raw_state_dimension", 76),
])
def test_release_pins(snapshot, field, value):
    snapshot["weights"][0][field] = value
    assert "check_unique_deployed_adapter" in check(snapshot)["issues"]


def test_duplicate_checkpoint(snapshot):
    snapshot["weights"] *= 2
    assert "check_unique_deployed_adapter" in check(snapshot)["issues"]
