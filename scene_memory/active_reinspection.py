"""Offline next-look advice. No motion, physical identity or absence decisions."""
from dataclasses import dataclass

import numpy as np

from .recognition_utility import SATURATION_PX, View
from .window_consensus import decide
from .recognition_review import RegionReview, corroborates


@dataclass(frozen=True)
class Option:
    """Rows are aligned with sorted task point IDs. Prior uses mapping frames only."""
    frame: int
    view: View
    support: np.ndarray
    bearing: np.ndarray  # unit vector from target to camera, in the same world frame
    context: float       # fraction of target samples away from the image boundary
    foreground: np.ndarray | None = None  # mapping neighbours, not the candidate image

    framing: float | None = None

    def __post_init__(self):
        risk = self.foreground
        if (type(self.frame) is not int or self.frame < 0 or not self.view.index.universe
                or self.support.shape != self.view.visible.shape
                or not np.isfinite(self.support).all() or (self.support < 0).any()
                or (self.support > 1).any() or self.support[~self.view.visible].any()
                or (risk is not None and (risk.shape != self.support.shape
                    or not np.isfinite(risk).all() or (risk < 0).any() or (risk > 1).any()
                    or risk[~self.view.visible].any()))
                or self.bearing.shape != (3,) or not np.isclose(np.linalg.norm(self.bearing), 1.)
                or (self.framing is not None and not 0 <= self.framing <= 1)
                or not 0 <= self.context <= self.view.visible.mean()):
            raise ValueError("invalid viewpoint")


@dataclass(frozen=True)
class Reading:
    option: Option
    votes: tuple
    depth: tuple
    review: RegionReview | None = None

    def __post_init__(self):
        valid = {"matched", "nearer", "farther", "outside", "unknown"}
        if (len(self.depth) != len(self.option.support) or not set(self.depth) <= valid
                or any((state == "outside") == seen
                       for state, seen in zip(self.depth, self.option.view.visible))):
            raise ValueError("unbound depth states")
        feedback(self.votes)
        if self.review is not None:
            index = self.option.view.index
            matched = {i for i, state in zip(sorted(index.universe), self.depth) if state == "matched"}
            if (self.review.index != index or self.review.frame != self.option.frame
                    or self.review.digest != self.votes[-1]["digest"]
                    or not self.review.shared <= matched):
                raise ValueError("unbound region evidence")


def feedback(votes, *, extra_crop=False, recent_failure=False):
    """Classify symptoms, not physical causes. Never promote a single lead to identity."""
    result = decide(votes, budget=2, proposal_only=True)
    if result["next"] in ("verify_identity", "clarify_target"):
        return result["next"]
    reasons = {v["reason"] for v in votes}
    if "conflicting_category" in reasons:
        return "alternate"
    if reasons & {"edge_or_small", "insufficient_context"}:
        return "context"
    if all(v["kind"] == "no_signal" for v in votes):
        return "coverage"
    if extra_crop and not recent_failure and result["next"] == "inspect_same_image":
        return "inspect_same_image"
    if any(v["kind"] == "overlap_only" for v in votes):
        return "alternate"
    return "detail" if reasons & {"weak_only", "weak_or_inconsistent"} else "coverage"


def _extent(reading):
    return (reading.review is not None and reading.review.kind == "extent_change"
            and len(reading.review.shared) >= 3
            and reading.votes[-1]["kind"] == "competing_regions"
            and all(v["kind"] in ("inconclusive", "no_signal") for v in reading.votes[:-1]))


def _need(history, recheck=False):
    current = history[-1]
    need = feedback(current.votes)
    if recheck:
        pending = [r.review for r in history[:-1] if _extent(r)]
        if need == "clarify_target" and _extent(current) and not pending:
            return "context"
        if need == "verify_identity" and pending and not corroborates(pending[0], current.review):
            return "clarify_target"
    if need in ("verify_identity", "clarify_target"):
        return need
    front = current.depth.count("nearer")
    if front >= 3 and front > current.depth.count("matched"):
        return "parallax"
    if (need == "detail" and len(history) >= 2
            and feedback(history[-2].votes) == "detail"):
        return "alternate"
    return need


def _scores(option, history, guarded):
    view = option.view
    # The existing multi-width score saturates at 96 px. Unconfirmed rays
    # retain half weight, so missing depth alone never excludes a view.
    px = np.minimum(view.pixels / SATURATION_PX, 1.).mean(axis=1)
    predicted = view.visible * (.5 + .5 * option.support)
    if guarded and option.foreground is not None:
        predicted *= 1. - .75 * option.foreground
    seen = np.zeros_like(view.visible)
    blocked = np.zeros_like(seen)
    separation = 1.
    for old in history:
        states = np.asarray(old.depth)
        seen |= states == "matched"
        blocked |= states == "nearer"
        separation = min(separation, float(np.linalg.norm(option.bearing-old.option.bearing)))
    fresh = ~seen
    detail = float(np.mean(predicted * px))
    area = float(predicted.mean())
    gain = float(np.mean(predicted * fresh * (.5 + .5 * px)))
    reveal = float(np.mean(predicted * fresh * blocked))
    return dict(detail=detail, area=area, gain=gain, reveal=reveal,
                context=option.context, separation=separation)


def recommend(options, history, *, budget, policy="guarded", recheck=False):
    """Choose an unspent recorded view using only the observed prefix.

    Call again with the actual observation appended. Static baselines keep
    identical stopping and conflict handling. All actions are advisory.
    """
    if (type(recheck) is not bool or policy not in ("recognition", "adaptive", "guarded", "context_only", "risk_only", "fixed", "detail", "coverage")
            or type(budget) is not int or not 1 <= len(history) <= budget <= 6):
        raise ValueError("invalid policy or exposure budget")
    by_id = {o.frame: o for o in options}
    spent = {r.option.frame for r in history}
    index = history[0].option.view.index
    if (len(by_id) != len(options) or len(spent) != len(history)
            or any(o.view.index != index for o in options)
            or (policy == "recognition" and any(o.framing is None for o in options))
            or any(by_id.get(r.option.frame) is not r.option for r in history)
            or any(_need(history[:i], recheck) in ("verify_identity", "clarify_target")
                   for i in range(1, len(history)))):
        raise ValueError("mixed, repeated or already closed prefix")
    need = _need(history, recheck)
    result = dict(need=need, frame=None, scores={}, allows_motion=False,
                  allows_3d_object_binding=False)
    if need in ("clarify_target", "verify_identity"):
        return dict(result, next=need)
    if len(history) == budget:
        return dict(result, next="budget_exhausted")
    for frame, option in by_id.items():
        if frame in spent or not option.view.visible.any():
            continue
        use_risk = policy in ("guarded", "risk_only", "recognition")
        s = _scores(option, history, use_risk)
        detail, area, angle = s["detail"], s["area"], s["separation"]
        # Uniform detail ignores support and history. Fixed uses the same
        # prior as adaptive but never conditions ranking on a failure.
        utility = {
            "fixed": detail,
            "detail": float(np.minimum(option.view.pixels / SATURATION_PX, 1.).mean()),
            "coverage": s["gain"] + .25 * area,
            "context": s["context"] + .5 * area,
            "alternate": (area + detail) * (.25 + angle),
            "parallax": (s["reveal"] + .5 * s["gain"] + .25 * area) * (.25 + angle),
        }
        if policy == "risk_only" and option.foreground is not None:
            # Discount the centring bonus too, with the same per-ray penalty.
            risk = float(option.foreground[option.view.visible].mean())
            utility["context"] -= .75 * risk * s["context"]
        if policy in ("guarded", "context_only"):
            # Centring unobserved rays cannot by itself justify a return.
            utility["context"] = utility["coverage"] + s["context"] * float(option.support.mean())
        if policy == "recognition":
            # A dimensionless rank proxy, not a fitted success probability.
            readiness = option.framing * (.5 * area + .5 * detail)
            emphasis = {"detail": detail, "context": area, "coverage": s["gain"],
                        "alternate": angle, "parallax": angle * (.5 + .5 * s["reveal"])}
            utility["recognition"] = readiness * (.5 + .5 * emphasis[need])
            s.update(framing=option.framing, readiness=readiness)
        mode = policy
        if policy in ("adaptive", "guarded", "context_only", "risk_only"):
            mode = "fixed" if need == "detail" else need
        result["scores"][frame] = dict(s, utility=utility[mode])
    if not result["scores"]:
        return dict(result, next="no_projected_view")
    best = max(result["scores"], key=lambda f: (result["scores"][f]["utility"], -f))
    return dict(result, next="review_recorded_view", frame=best)
