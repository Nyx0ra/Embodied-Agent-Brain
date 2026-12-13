from dataclasses import replace

import numpy as np
import pytest

from scene_memory.active_reinspection import Option, Reading, feedback, recommend
from scene_memory.observation_demand import ProjectedCoverage
from scene_memory.recognition_utility import View


def option(frame, pixels=96., side=False, context=.5, prior=1.):
    index = ProjectedCoverage("task", "graph", 79, "v1", frozenset(range(4)))
    view = View(index, 0., np.ones(4, bool), np.full((4, 3), pixels))
    return Option(frame, view, np.full(4, prior), np.array([0., 1., 0.] if side else [1., 0., 0.]), context)


def vote(reason="weak_only", kind="inconclusive"):
    return dict(kind=kind, reason=reason, boxes=[], rect=(0, 0, 12, 12), digest="a")


def observed(o, reason="weak_only", kind="inconclusive", depth="unknown"):
    return Reading(o, (vote(reason, kind),), (depth,) * 4)


def test_failure_specific_choices_and_equal_budget_controls():
    a, b, c = option(1), option(2, context=.25), option(3, 48., True, 1.)
    options = [a, b, c]
    for reason, need, expected in [
            ("weak_only", "detail", 2), ("edge_or_small", "context", 3),
            ("insufficient_context", "context", 3), ("conflicting_category", "alternate", 3)]:
        start = [observed(a, reason)]
        advice = recommend(options, start, budget=2)
        assert (advice["need"], advice["frame"]) == (need, expected)
        assert recommend(options, start, budget=2, policy="fixed")["frame"] == 2
        assert not advice["allows_motion"] and not advice["allows_3d_object_binding"]
    assert feedback([vote()], extra_crop=True) == "inspect_same_image"
    assert recommend(options, [observed(a), observed(b)], budget=3)["need"] == "alternate"


def test_depth_changes_reveal_only_for_measured_foreground():
    a, b, c = option(1), option(2), option(3, 48., True)
    for state in ["nearer", "unknown", "farther", "matched"]:
        start = observed(a, "no_semantic_proposal", "no_signal", state)
        decision = recommend([a, b, c], [start], budget=2)
        assert decision["need"] == ("parallax" if state == "nearer" else "coverage")
        assert decision["frame"] == (3 if state == "nearer" else 2)
        assert decision["scores"][3]["reveal"] == (1 if state == "nearer" else 0)


def test_prior_absence_and_observed_complement():
    a, b, c = option(1), option(2, prior=0.), option(3, 70.)
    history = [observed(a)]
    assert recommend([a, b, c], history, budget=2)["frame"] == 3
    assert recommend([a, b, c], history, budget=2, policy="detail")["frame"] == 2
    assert recommend([a, b], history, budget=2)["frame"] == 2
    assert recommend([a], history, budget=2)["next"] == "no_projected_view"
    assert recommend([a, b], history, budget=1)["next"] == "budget_exhausted"
    partial = replace(history[0], depth=("matched", "unknown", "matched", "unknown"))
    assert recommend([a, b], [partial], budget=2)["scores"][2]["gain"] == .25


@pytest.mark.parametrize("kind", ["unique", "competing_regions", "outside_target"])
def test_no_rescue_after_stop(kind):
    a, b = option(1), option(2)
    start = observed(a, kind=kind, depth="nearer")
    advice = recommend([a, b], [start], budget=2)
    assert advice["next"] == ("verify_identity" if kind == "unique" else "clarify_target")
    assert advice["frame"] is None
    with pytest.raises(ValueError):
        recommend([a, b], [start, observed(b)], budget=2)


def test_stale_or_invalid_history():
    a, b = option(1), option(2)
    stale = replace(b, view=replace(b.view, index=replace(b.view.index, binding="other")))
    for candidates, history in [([a, a], [observed(a)]), ([a, stale], [observed(a)]),
                                ([b], [observed(a)]), ([a, b], [observed(a)] * 2)]:
        with pytest.raises(ValueError):
            recommend(candidates, history, budget=3)
    with pytest.raises(ValueError):
        observed(a, depth="outside")
    with pytest.raises(ValueError):
        option(3, prior=float("nan"))
    with pytest.raises(ValueError):
        feedback([vote(), vote()])

def test_recent_failure_and_predicted_foreground():
    assert feedback([vote()], extra_crop=True, recent_failure=True) == "detail"
    assert feedback([vote(kind="competing_regions")], recent_failure=True) == "clarify_target"
    a = option(1)
    b = replace(option(2, context=1., prior=0.), foreground=np.ones(4))
    c = option(3, 48., context=.25)
    history = [observed(a, reason="insufficient_context")]
    assert recommend([a, b, c], history, budget=2, policy="adaptive")["frame"] == 2
    assert recommend([a, b, c], history, budget=2)["frame"] == 3
    assert recommend([a, b], history, budget=2)["scores"][2]["area"] > 0
    with pytest.raises(ValueError):
        replace(b, foreground=np.array([1., 2.]))


def test_replay_never_reads_unchosen_frames_and_stops_at_conflict():
    from scripts.evaluate_619_active_reinspection import replay

    a = option(1)
    b = replace(option(2, context=1., prior=0.), foreground=np.ones(4))
    c = option(3, 48., context=.25)
    available = {1: observed(a, reason="edge_or_small"),
                 3: observed(c, kind="competing_regions")}
    calls = []

    def read(frame):
        calls.append(frame)
        return available[frame]

    result = replay([a, b, c], read, 1, "risk_only", 3)
    assert calls == result["path"] == [1, 3]
    assert result["end"] == "clarify_target" and not result["lead"]
