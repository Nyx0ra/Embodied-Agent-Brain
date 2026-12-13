"""Summarize independent judgements about one tabletop attempt.

The caller resolves original observations and the agreed, versioned judging rule
before constructing these inputs. A record ID or a provider's exit status alone
is not an observation. This module neither interprets pixels nor updates the
task ledger. Intervention, navigation handoff and autonomy are separate results.
"""
from dataclasses import dataclass
from typing import Iterable, Literal


Check = Literal["lifted", "released_upright", "inside_mark"]
CHECKS: tuple[Check, ...] = ("lifted", "released_upright", "inside_mark")
Source = Literal["automatic", "human_review"]
Outcome = Literal["success", "failed", "unknown"]


@dataclass(frozen=True)
class TabletopAttempt:
    session_id: str
    task_id: str
    execution_call_id: str
    object_id: str
    # Identifies the pre-run marker/boundary definition, not the intended goal text.
    target_mark: str | None


@dataclass(frozen=True)
class TabletopObservation:
    attempt: TabletopAttempt
    check: Check
    # None means this observation cannot decide the predicate (e.g. occluded).
    value: bool | None
    source: Source
    verifier: str
    observation_ref: str
    rule_ref: str


@dataclass(frozen=True)
class CheckResult:
    check: Check
    value: bool | None
    reason: str
    observations: tuple[TabletopObservation, ...]


@dataclass(frozen=True)
class TabletopOutcome:
    attempt: TabletopAttempt
    outcome: Outcome
    checks: tuple[CheckResult, ...]


def _named(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def summarize_tabletop_outcome(
    attempt: TabletopAttempt,
    observations: Iterable[TabletopObservation],
    *,
    rule_ref: str,
) -> TabletopOutcome:
    """Use only independent, in-scope observations under the selected rule.

    Each value describes the whole named predicate for this attempt. In
    particular, a negative lift judgement requires coverage of the action;
    absence of the bowl in a single frame should be supplied as None.
    Repeated observations are not votes: contradicting definite values yield
    unknown for that predicate. A definite failure of any required predicate
    suffices for failure, even when another predicate could not be observed.
    """
    valid_context = all(_named(value) for value in (
        attempt.session_id, attempt.task_id, attempt.execution_call_id,
        attempt.object_id, rule_ref,
    ))
    by_check: dict[Check, list[TabletopObservation]] = {check: [] for check in CHECKS}
    for observation in observations:
        if (valid_context and observation.attempt == attempt
                and observation.check in by_check and observation.rule_ref == rule_ref
                and observation.source in ("automatic", "human_review")
                and _named(observation.verifier) and _named(observation.observation_ref)
                and (observation.value is None or type(observation.value) is bool)):
            by_check[observation.check].append(observation)

    checks = []
    for check, records in by_check.items():
        values = {record.value for record in records if record.value is not None}
        value = None
        if not valid_context:
            reason = "missing_attempt_identity_or_rule"
        elif check == "inside_mark" and not _named(attempt.target_mark):
            reason = "missing_target_mark"
        elif len(values) > 1:
            reason = "conflicting_observations"
        elif values:
            value = values.pop()
            reason = "observed"
        else:
            reason = "not_observable" if records else "no_matching_observation"
        checks.append(CheckResult(check, value, reason, tuple(records)))

    if any(result.value is False for result in checks):
        outcome = "failed"
    elif all(result.value is True for result in checks):
        outcome = "success"
    else:
        outcome = "unknown"
    return TabletopOutcome(attempt, outcome, tuple(checks))