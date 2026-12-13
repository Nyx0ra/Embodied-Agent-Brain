from dataclasses import replace

import pytest

from scene_memory.identity_recovery import Reading, Recovery, Reference


REF = Reference("find", "camera.1", "pink", "seconds")
BOX = (0, 0, 10, 10)


def sample(t, cue="match", ref=REF, box=BOX, points=(), image=None):
    digest = f"{int(t*100) if image is None else image:064x}"
    return Reading(ref, t, digest, cue, box if cue == "match" else (), frozenset(points))


def test_loss_decays_without_voting_and_recovery_uses_new_episode():
    m = Recovery(REF, 1)
    assert m.step(sample(0))["state"] == "pending"
    active = m.step(sample(1))
    assert active["state"] == "visual_review"
    lost = m.step(sample(2, "missing"))
    assert lost["search_hint"] == .75 and lost["support"] == 0
    assert lost["revoked"] == active["episode"] and lost["episode"] is None
    fresh = m.step(sample(2.1))
    assert fresh["support"] == 1 and fresh["episode"] != active["episode"]
    recovered = m.step(sample(2.5))
    assert recovered["state"] == "visual_review" and recovered["physical_identity"] == "unknown"


@pytest.mark.parametrize("cue", ["ambiguous", "conflict"])
def test_negative_dominates_even_saturated_support(cue):
    m = Recovery(REF, 1)
    for i in range(10):
        old = m.step(sample(i/10))
    rejected = m.step(sample(1, cue))
    assert old["support"] == 2 and rejected["revoked"] == old["episode"]
    assert rejected["support"] == rejected["search_hint"] == 0
    assert m.step(sample(1.1))["state"] == "pending"
    assert m.step(sample(1.2))["episode"] != old["episode"]


def test_expiry_with_and_without_intermediate_ticks():
    for ticks in [(), (.2, .5, 1.5)]:
        m = Recovery(REF, 1)
        m.step(sample(0))
        for tick in ticks:
            m.step(sample(tick, "missing"))
        result = m.step(sample(2))
        assert result["reason"] == "expired" and result["support"] == 1
    m = Recovery(REF, 1)
    m.step(sample(0))
    assert m.step(sample(1.2))["reason"] == "decayed"


def test_no_drift_through_neighbor_and_no_duplicate_votes():
    m = Recovery(REF, 1)
    m.step(sample(0))
    assert m.step(sample(.1, box=(4, 0, 14, 10)))["state"] == "visual_review"
    jump = m.step(sample(.2, box=(8, 0, 18, 10)))
    assert jump["reason"] == "discontinuity" and jump["state"] == "pending"
    assert m.step(sample(.3, image=0))["cue"] == "duplicate"
    assert m.step(sample(.4))["state"] == "pending"


def test_same_box_replacement_cannot_reuse_reference_points():
    ref = replace(REF, unit="frames", anchors=frozenset(range(6)))
    m = Recovery(ref, 4)
    def at(t, ids):
        return m.step(sample(t, ref=ref, points=ids))
    at(0, range(6))
    assert at(1, range(3))["state"] == "map_candidate"
    swapped = at(2, range(3, 6))
    assert swapped["revoked"] == 1 and swapped["state"] == "pending"
    assert at(3, range(6, 9))["cue"] == "weak_anchor"
    assert at(4, range(3))["state"] == "pending"
    recovered = at(5, range(3))
    assert recovered["state"] == "map_candidate" and recovered["episode"] == 3
    assert recovered["physical_identity"] == "unknown"


def test_bad_readings_do_not_mutate_or_resurrect():
    m = Recovery(REF, 1)
    m.step(sample(1))
    for item in (sample(.9), sample(1), sample(2, ref=replace(REF, stream="other")),
                 sample(2, ref=replace(REF, task="other")), sample(2, ref=replace(REF, template="other"))):
        with pytest.raises(ValueError):
            m.step(item)
    assert m.step(sample(2))["state"] == "visual_review"
    assert m.step(sample(3, "conflict"))["revoked"] == 1
    with pytest.raises(ValueError):
        m.step(sample(2.5))
    assert m.step(sample(4))["state"] == "pending"


@pytest.mark.parametrize("invalid", [dict(stamp=float("inf")), dict(stamp=-1), dict(digest=""),
                                     dict(box=(0, 1, float("nan"), 4)), dict(cue="missing"),
                                     dict(points=frozenset({1})), dict(cue="same_instance")])
def test_malformed(invalid):
    with pytest.raises(ValueError):
        replace(sample(1), **invalid)


def test_lookalike_warning_outlives_votes_but_map_can_reacquire():
    m = Recovery(REF, 1)
    m.step(sample(0))
    m.step(sample(.5))
    assert m.step(sample(1, "lookalike"))["revoked"] == 1
    for t in (20, 20.1, 20.2):
        assert m.step(sample(t))["state"] == "unknown"
    ref = replace(REF, anchors=frozenset(range(5)))
    m = Recovery(ref, 1)
    m.step(sample(1, "lookalike", ref))
    assert m.step(sample(20, ref=ref, points=range(3)))["state"] == "pending"
    assert m.step(sample(20.5, ref=ref, points=range(3)))["state"] == "map_candidate"


def test_identical_replacement_is_an_explicit_failure_of_visual_only_review():
    from scripts.evaluate_619_identity_recovery import controlled

    cases = controlled()
    assert [r["decisions"] for r in cases["return"]["rows"]] == [
        r["decisions"] for r in cases["clone"]["rows"]]
    assert cases["clone"]["counts"]["recovery"]["other"] == 2
    assert cases["rival"]["counts"]["transient"]["other"] == 1
    assert cases["rival"]["counts"]["recovery"]["other"] == 0
    assert cases["jump"]["counts"]["recovery"]["other"] == 0
    assert cases["different"]["rows"][-1]["decisions"]["recovery"]["state"] == "visual_review"


def test_two_same_colour_windows_are_not_two_votes():
    import numpy as np
    from scene_memory.bowl_appearance import _chroma
    from scripts.evaluate_619_identity_recovery import colour_observation

    rgb = np.full((10, 20, 3), [204, 136, 166], dtype=float)
    hue, _ = _chroma(rgb[0, 0])
    methods = {k: dict(status="candidate", boxes=[BOX, BOX]) for k in ("peak2", "full", "single")}
    assert colour_observation(rgb, hue, methods)[1] == "match"
    methods["single"]["boxes"] = [(10, 0, 20, 10)] * 2
    assert colour_observation(rgb, hue, methods)[1:] == ("lookalike", [])
