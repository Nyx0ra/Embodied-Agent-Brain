"""Summarize independent evidence for one complete table-to-floor box skill.

The caller resolves the original same-attempt observations, configuration and
versioned judging rule. This interface accepts scoped physical judgements; it
does not judge pixels, command a skill, release control or classify autonomy.
"""
from dataclasses import dataclass
from typing import Iterable, Literal


BoxCheck = Literal[
    "off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone",
]
BOX_CHECKS: tuple[BoxCheck, ...] = (
    "off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone",
)


@dataclass(frozen=True)
class BoxAttempt:
    session_id: str
    task_id: str
    execution_call_id: str
    object_id: str
    configuration_ref: str
    floor_zone: str | None


@dataclass(frozen=True)
class BoxObservation:
    attempt: BoxAttempt
    check: BoxCheck
    # False requires positive evidence of failure; occlusion alone gives None.
    value: bool | None
    source: Literal["automatic", "human_review"]
    verifier: str
    observation_ref: str
    rule_ref: str


@dataclass(frozen=True)
class BoxCheckResult:
    check: BoxCheck
    value: bool | None
    reason: str
    observations: tuple[BoxObservation, ...]


@dataclass(frozen=True)
class BoxOutcome:
    attempt: BoxAttempt
    outcome: Literal["success", "failed", "unknown"]
    checks: tuple[BoxCheckResult, ...]


def _named(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _execution_identity(attempt: BoxAttempt) -> tuple[str, ...]:
    return (
        attempt.session_id, attempt.task_id, attempt.execution_call_id,
        attempt.object_id, attempt.configuration_ref,
    )


def summarize_box_outcome(
    attempt: BoxAttempt,
    observations: Iterable[BoxObservation],
    *,
    rule_ref: str,
) -> BoxOutcome:
    """Conjoin four whole-attempt judgements, retaining their original evidence.

    For floor stability the agreed rule covers tip-over or movement after set-down.
    Only the region check needs a bound floor zone. An explicitly different zone
    is never a source for the requested configuration. Records from other skills
    or execution calls are ignored. One uncontradicted negative fact is enough
    to establish failure even when another predicate is still unknown.
    """
    if type(attempt) is not BoxAttempt:
        raise TypeError("summarize_box_outcome requires a BoxAttempt")

    identity = _execution_identity(attempt)
    valid_context = all(_named(field) for field in (*identity, rule_ref))
    valid_context = valid_context and (attempt.floor_zone is None or isinstance(attempt.floor_zone, str))
    by_check: dict[BoxCheck, list[BoxObservation]] = {check: [] for check in BOX_CHECKS}
    for observation in observations:
        if type(observation) is not BoxObservation or type(observation.attempt) is not BoxAttempt:
            continue
        if (not valid_context or _execution_identity(observation.attempt) != identity
                or observation.rule_ref != rule_ref or observation.check not in BOX_CHECKS
                or observation.source not in ("automatic", "human_review")
                or not _named(observation.verifier) or not _named(observation.observation_ref)
                or (observation.value is not None and type(observation.value) is not bool)):
            continue
        zone = observation.attempt.floor_zone
        if zone is not None and not isinstance(zone, str):
            continue
        if _named(zone) and _named(attempt.floor_zone) and zone != attempt.floor_zone:
            continue
        if observation.check == "inside_floor_zone" and (not _named(zone) or zone != attempt.floor_zone):
            continue
        by_check[observation.check].append(observation)

    checks = []
    for check, rows in by_check.items():
        values = {row.value for row in rows if row.value is not None}
        value = None
        if not valid_context:
            reason = "missing_attempt_identity_or_rule"
        elif check == "inside_floor_zone" and not _named(attempt.floor_zone):
            reason = "missing_floor_zone"
        elif len(values) > 1:
            reason = "conflicting_observations"
        elif values:
            value = values.pop()
            reason = "observed"
        else:
            reason = "not_observable" if rows else "no_matching_observation"
        checks.append(BoxCheckResult(check, value, reason, tuple(rows)))

    if any(check.value is False for check in checks):
        outcome = "failed"
    elif all(check.value is True for check in checks):
        outcome = "success"
    else:
        outcome = "unknown"
    return BoxOutcome(attempt, outcome, tuple(checks))