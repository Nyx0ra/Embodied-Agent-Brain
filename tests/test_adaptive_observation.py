import numpy as np
import pytest

from scene_memory.adaptive_observation import Aperture, adaptive_choice, recognition_need, feedback
from scene_memory.observation_demand import ProjectedCoverage


def view(density, span, yaw=0, task="a"):
    index = ProjectedCoverage(task, "graph", 374, "cloud", frozenset([0, 1]))
    return Aperture(index, yaw, np.arange(len(density)), np.array(density), np.array(span))


def select(a, b, priority="balanced", extra=(), guard=False):
    routes = {"a": [(1, dict(archive=a, fixed=b)), *extra]}
    return adaptive_choice(routes, shots=1, start_yaw=0, limit_m=1, priority=priority, guard=guard)


def test_different_needs_and_invariance_under_unit_change():
    for scale in (1., .001, 1000.):
        a = view([.9*scale]*2, [.4/scale]*2, 45)
        b = view([.3*scale]*2, [2./scale]*2)
        assert select(a, b, "detail").turn_deg == 45
        assert select(a, b, "context").turn_deg == 0
        assert select(a, b, "detail", guard=True).turn_deg == 0
        assert select(a, view([], []), "detail", guard=True).turn_deg == 45
        assert select(a, b) == select(a, b, extra=[(2, dict(archive=None, fixed=None))])
    with pytest.raises(ValueError):
        select(a, b, "verify_support")


def test_no_signal_and_no_mixed_binding():
    assert select(view([], []), view([], [])) is None
    with pytest.raises(ValueError):
        select(view([1], [.5], 45), view([1], [.5], task="b"))
    with pytest.raises(ValueError):
        view([1], [1.1])


@pytest.mark.parametrize("status,reason,expected", [
    ("unique", "consistent_2d_candidate", "verify_support"),
    ("not_detected", "no_semantic_proposal", "coverage"),
    ("poor_quality", "weak_only", "detail"),
    ("poor_quality", "edge_or_small", "context"),
    ("poor_quality", "insufficient_context", "context"),
    ("poor_quality", "conflicting_category", "alternate_view"),
    ("ambiguous", "multiple_candidates", "clarify_target"),
])
def test_evidence_policy(status, reason, expected):
    v = dict(scope="semantic_2d_only", status=status, reason=reason, candidates=[dict(clipped=True)])
    assert recognition_need(v) == expected
    assert recognition_need(dict(v, scope="text_conditioned_2d_only")) is None


def test_feedback_is_bound_to_latest_uncertain_same_table_review():
    req = dict(scope="tabletop", review_only=False, surface_id=9, target_label="bowl", reason="quality")
    visual = dict(scope="semantic_2d_only", status="poor_quality", reason="weak_only",
                  target_label="bowl", image_sha256="a"*64)
    report = dict(checks=dict(freshness_verified_post_settled=True), table_object_id=9, target_label="bowl",
                  verdict="uncertain", hypothesis_id="h", reason_code="quality", visual=visual,
                  evidence_refs=dict(resource_id="r", observe_call_id="o"))
    state = dict(observation_request=req, station_still_current=True, pending=[], visits_remaining=1,
                 latest_review=report, search_status="observation_required")
    assert feedback(state)["priority"] == "detail"
    for changes in (dict(station_still_current=False), dict(pending=["v"]), dict(visits_remaining=0),
                    dict(observation_request=dict(req, surface_id=8)), dict(observation_request=None),
                    dict(latest_review=dict(report, review_method="manual")),
                    dict(latest_review=dict(report, verdict="present")),
                    dict(latest_review=dict(report, target_label="cup"))):
        assert feedback(dict(state, **changes)) is None
