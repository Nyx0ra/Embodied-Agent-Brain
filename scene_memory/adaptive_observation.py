"""Read-only visual feedback and size-independent archived prefix selection."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .observation_demand import ProjectedCoverage
from .recognition_utility import Choice, feasible_sequences


def recognition_need(visual):
    """Only use the recognizer's current verdict, never evaluation boxes or object size."""
    if not visual or visual.get("scope") != "semantic_2d_only":
        return None
    status, reason = visual["status"], visual["reason"]
    if status == "unique":
        return "verify_support"
    if status == "ambiguous":
        return "clarify_target"
    if status == "not_detected":
        return "coverage"
    if status != "poor_quality":
        return None
    if reason == "insufficient_context":
        return "context"
    if reason == "edge_or_small":
        return "context" if any(c["clipped"] for c in visual["candidates"]) else "detail"
    if reason == "conflicting_category":
        return "alternate_view"
    if reason in ("weak_only", "weak_or_inconsistent"):
        return "detail"
    return None


def feedback(state):
    """Refine an existing native request. Never resume a blocked review."""
    req, report = state.get("observation_request"), state.get("latest_review")
    if (not req or req["scope"] != "tabletop" or req["review_only"] or not report
            or not state["station_still_current"] or state["pending"]
            or state["search_status"] != "observation_required" or state["visits_remaining"] <= 0
            or req["surface_id"] != report["table_object_id"] or report["verdict"] != "uncertain"
            or not report["checks"]["freshness_verified_post_settled"]
            or report.get("review_method") or req["reason"] != report["reason_code"]):
        return None
    visual = report.get("visual")
    need = recognition_need(visual)
    if (not need or need == "clarify_target" or visual.get("target_label") != req["target_label"]
            or req["target_label"] != report["target_label"]):
        return None
    refs = report["evidence_refs"]
    return dict(priority=need, reason=visual["reason"], hypothesis_id=report["hypothesis_id"],
                image_sha256=visual["image_sha256"], resource_id=refs["resource_id"],
                observe_call_id=refs["observe_call_id"], allows_motion=False,
                allows_3d_object_binding=False)


@dataclass(frozen=True)
class Aperture:
    """One row per visible point, preserving paired magnification and edge clearance."""
    index: ProjectedCoverage
    yaw: float
    rows: np.ndarray
    density: np.ndarray  # fraction of frame width per transverse metre
    span: np.ndarray  # largest unclipped centred horizontal extent, metres

    def __post_init__(self):
        if (not isfinite(self.yaw) or self.index.seen or self.rows.ndim != 1
                or self.rows.dtype.kind not in "iu" or np.any(self.rows < 0)
                or np.any(self.rows >= len(self.index.universe))
                or any(a.shape != self.rows.shape or not np.isfinite(a).all() or np.any(a < 0)
                       for a in (self.density, self.span))
                or np.any(self.density <= 0) or np.any(self.density*self.span > 1+1e-8)):
            raise ValueError("invalid projected aperture")


def adaptive_choice(routes, *, shots, start_yaw, limit_m, priority="balanced", fixed=False, guard=True):
    """Protect the worst relative coverage over empirical sampling scenarios.

    Each scenario requires both density and span from the same point in one view.
    Use only feasible prefix offers, so an unaffordable or future view cannot change
    the reference distribution. Fixed-only is an ablation on the same scenarios.
    """
    if priority not in ("balanced", "detail", "context", "coverage"):
        raise ValueError("no geometric comparison for this evidence need")
    sequences = list(feasible_sequences(routes, shots=shots, start_yaw=start_yaw, limit_m=limit_m))
    views = {id(v): v for *_, seq in sequences for v in seq}
    if not views or not any(len(v.rows) for v in views.values()):
        return None
    # Shared start/waypoints must not acquire additional mass through duplicate routes.
    unique = {(v.rows.tobytes(), v.density.tobytes(), v.span.tobytes()): v for v in views.values()}
    def levels(attr):
        values = np.concatenate([getattr(v, attr) for v in unique.values()])
        return np.unique(np.r_[0., np.quantile(values, [.25, .5, .75])])
    densities, spans = levels("density"), levels("span")
    d, s = [v.ravel() for v in np.meshgrid(densities, spans)]
    masks = {}
    for key, v in views.items():
        mask = np.zeros((len(v.index.universe), len(d)), dtype=bool)
        np.logical_or.at(mask, v.rows, (v.density[:, None] >= d) & (v.span[:, None] >= s))
        masks[key] = mask
    counts = np.array([np.logical_or.reduce([masks[id(v)] for v in seq]).sum(axis=0)
                       for *_, seq in sequences])
    best = counts.max(axis=0)
    active = best > 0
    focus = {"balanced": active, "detail": d == d.max(), "context": s == s.max(),
             "coverage": (s == 0) & (d == 0)}[priority] & active
    choices = []
    fixed_choices = []
    for (name, keys, metres, turn, seq), values in zip(sequences, counts, strict=True):
        if fixed and any(key != "fixed" for key in keys):
            continue
        union = np.zeros_like(masks[id(seq[0])])
        cumulative = []
        for v in seq:
            union |= masks[id(v)]
            cumulative.append(float((union.sum(axis=0)[focus]/best[focus]).min()))
        mean = float((values[active]/best[active]).mean())
        candidate = Choice(name, keys, metres, turn, tuple(cumulative))
        item = ((candidate.score, mean, sum(cumulative), -metres, -turn), candidate, union)
        choices.append(item)
        if all(key == "fixed" for key in keys):
            fixed_choices.append(item)
    if guard:
        if not fixed_choices:
            return None
        reference = max(fixed_choices, key=lambda item: item[0])
        # Preserve paired density/span opportunities per cell without consulting
        # the previous physical sizes or any held-out pixel threshold.
        choices = [reference] + [c for c in choices if c[0][:2] > reference[0][:2]
                                 and c[2][reference[2]].all()]
    return max(choices, key=lambda item: item[0])[1] if choices else None
