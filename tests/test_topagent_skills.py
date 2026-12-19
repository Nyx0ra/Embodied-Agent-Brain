import pytest

from scene_memory.topagent_skills import BOX, SHELF, assess, compare_catalog
from scene_memory.v6_log import digest


def inputs(box=False, step=40000, instruction="second shelf"):
    target = BOX if box else SHELF
    request = (dict(skill="move_box", subgoal_id="box", target="empty_box", parameters={"destination": "mat"})
               if box else dict(skill="shelve_bowl", subgoal_id="shelf", target="bowl", parameters={"layer": 2}))
    packet = dict(request=dict(request, execution_authorized=False))
    body = dict(task=target, step=40000)
    review = dict(preview_sha256=digest(packet), selection=None if box else body, reason="offline")
    config = {target: dict(release_step=step, instruction=instruction)}
    catalog = compare_catalog(config, {"example": (target, 40000)}, "second shelf")
    return packet, review, dict(request, **body), catalog


def test_exact_match_is_only_a_preview_and_requires_host_binding():
    packet, review, binding, catalog = inputs()
    result = assess(packet, review, binding, catalog)
    assert result["status"] == "selection_preview" and result["selection"] == review["selection"]
    assert result["execution_authorized"] is result["physical_result_verified"] is False
    assert assess(packet, review, None, catalog)["selection"] is None
    assert len(catalog) == 6 and not catalog[BOX]["configured"]


@pytest.mark.parametrize("step,instruction", [(40000.0, "second shelf"), (50000, "second shelf"),
                                              (40000, "different destination")])
def test_catalog_drift_blocks_preview(step, instruction):
    row = assess(*inputs(step=step, instruction=instruction))
    assert row["status"] == "catalog_mismatch" and row["selection"] is None


def test_box_checkpoint_does_not_prove_load_or_landing_even_if_host_omits_reuse_flag():
    packet, review, binding, catalog = inputs(box=True)
    for extra in ({}, {"policy_reuse": {"hardware_validated": False}}):
        row = assess(packet, review, dict(binding, **extra), catalog)
        assert row["status"] == "reuse_only" and row["selection"] is None
        assert row["target"] == "empty_box" and row["parameters"] == {"destination": "mat"}


def test_rejects_changed_binding_or_stale_review():
    packet, review, binding, catalog = inputs()
    with pytest.raises(ValueError, match="different host binding"):
        assess(packet, review, dict(binding, parameters={"layer": 2.0}), catalog)
    packet["request"]["target"] = "another_bowl"
    with pytest.raises(ValueError, match="reviewed offline preview"):
        assess(packet, review, binding, catalog)


def test_paired_catalog_never_infers_names_or_accepts_wrong_steps(monkeypatch):
    from hashlib import sha256
    from scene_memory import topagent_skills as skills

    monkeypatch.setattr(skills, "_PINS", {"box": (sha256(b"expected").hexdigest(), 17)})
    assert skills._tasks(None) == {"box": "example_box"}
    assert skills._tasks({"expected": {"release_step": 17}}) == {"box": "expected"}
    for data in ({}, {"other": {"release_step": 17}}, {"expected": {"release_step": 17.0}},
                 {"expected": {"release_step": 16}}, {"expected": None}):
        with pytest.raises(ValueError):
            skills._tasks(data)
