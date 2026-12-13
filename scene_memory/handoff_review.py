"""Offline review of one navigation-to-operation handoff snapshot.

A site adapter must verify original source records, goal/call correlation,
time validity at the review point and absence of intervening motion. Preserve
the snapshot identity across its facts; start a new snapshot after adjustment.
This module compares normalized evidence. It never dispatches hardware.
"""
from dataclasses import dataclass
from math import hypot, isfinite, pi, remainder, tau
from typing import Iterable, Literal

from Go2_Embodied_Navigation.navigation_feedback import validate_final_pose, validate_pose_fields


@dataclass(frozen=True)
class AdapterConfiguration:
    checkpoint_id: str
    trained_end_effector: str
    deployed_end_effector: str
    adapter_version: str


@dataclass(frozen=True)
class AdapterSpec:
    """Expected scalar-channel layout at the two reviewed adapter boundaries."""

    configuration: AdapterConfiguration
    state_dim: int
    state_order: tuple[str, ...]
    action_dim: int
    action_order: tuple[str, ...]
    source_ref: str  # traceable specification of the expected layouts


AdapterCheck = Literal["state_dim", "state_order", "action_dim", "action_order"]


@dataclass(frozen=True)
class AdapterEvidence:
    configuration: AdapterConfiguration
    check: AdapterCheck
    observed: int | tuple[str, ...]
    source_ref: str  # source of the observed layout, distinct from its requirement
    origin: Literal["system", "retrospective_review"]


@dataclass(frozen=True)
class AdapterReview:
    status: Literal["supported", "not_met", "unknown"]
    reason: str
    source_refs: tuple[str, ...]


@dataclass(frozen=True)
class HandoffProfile:
    """Jointly selected skill/standpoint revision and its explicit requirements."""

    profile_id: str
    frame_id: str
    map_version: str
    reference_point: str
    position_tolerance_m: float
    yaw_tolerance_rad: float
    end_effector: str
    posture: str
    load: str
    adapter_spec: AdapterSpec | None = None


@dataclass(frozen=True)
class HandoffScope:
    task_id: str
    navigation_call_id: str
    navigation_goal_id: str
    profile_id: str
    snapshot_id: str


@dataclass(frozen=True)
class FramedPose:
    frame_id: str
    map_version: str
    reference_point: str
    pose: dict[str, float]  # metres and radians in the declared frame


@dataclass(frozen=True)
class HandoffEvidence:
    scope: HandoffScope
    check: str
    value: FramedPose | str | bool
    source_ref: str  # original, resolvable record of the observation
    origin: Literal["system", "human", "retrospective_review"]


@dataclass(frozen=True)
class HandoffReview:
    status: Literal["supported", "not_met", "unknown"]
    reason: str
    assistance: Literal["autonomous", "human_confirmed", "manual_align", "unknown"]
    position_error_m: float | None = None
    yaw_error_rad: float | None = None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def pose_errors(requested, measured):
    """Position in metres and wrapped yaw error in radians for one common frame."""
    goal, actual = validate_final_pose(requested), validate_final_pose(measured)
    distance = hypot(actual["x"] - goal["x"], actual["y"] - goal["y"])
    if not isfinite(distance):
        raise ValueError("unrepresentable position error")
    yaw_error = abs(remainder(remainder(actual["yaw"], tau) - remainder(goal["yaw"], tau), tau))
    return distance, yaw_error


_ADAPTER_CHECKS = ("state_dim", "state_order", "action_dim", "action_order")


def _valid_layout_value(check, value):
    if check in ("state_dim", "action_dim"):
        return type(value) is int and value > 0
    return (type(value) is tuple and bool(value) and all(_text(channel) for channel in value)
            and len(set(value)) == len(value))


def review_adapter(spec: AdapterSpec | None,
                   evidence: Iterable[AdapterEvidence] = ()) -> AdapterReview:
    """Review a fixed-start configuration independently of navigation.

    Order lists enumerate uniquely identified scalar channels at a named boundary.
    The site must resolve each source pointer and bind the actual checkpoint,
    end effectors and adapter revision before supplying an observation.
    """
    if not isinstance(spec, AdapterSpec) or not isinstance(spec.configuration, AdapterConfiguration):
        return AdapterReview("unknown", "missing adapter configuration", ())
    config = spec.configuration
    if not all(_text(part) for part in (config.checkpoint_id, config.trained_end_effector,
                                        config.deployed_end_effector, config.adapter_version, spec.source_ref)):
        return AdapterReview("unknown", "unbound adapter specification", ())

    expected = {check: getattr(spec, check) for check in _ADAPTER_CHECKS}
    if (not all(_valid_layout_value(check, value) for check, value in expected.items())
            or len(spec.state_order) != spec.state_dim or len(spec.action_order) != spec.action_dim):
        return AdapterReview("unknown", "invalid expected adapter layout", (spec.source_ref,))

    observations = {check: set() for check in _ADAPTER_CHECKS}
    refs = {spec.source_ref}
    for row in evidence:
        if (not isinstance(row, AdapterEvidence) or row.configuration != config
                or row.check not in _ADAPTER_CHECKS
                or row.origin not in ("system", "retrospective_review")
                or not _text(row.source_ref) or row.source_ref == spec.source_ref
                or not _valid_layout_value(row.check, row.observed)):
            continue
        observations[row.check].add(row.observed)
        refs.add(row.source_ref)

    sources = tuple(sorted(refs))
    # An uncontradicted mismatch in any required field decides the conjunction.
    # A conflict within one field is unknown for that field alone.
    for check, values in observations.items():
        if len(values) == 1 and expected[check] not in values:
            return AdapterReview("not_met", f"adapter mismatch: {check}", sources)
    for check, values in observations.items():
        if len(values) > 1:
            return AdapterReview("unknown", f"conflicting observed {check}", sources)
        if not values:
            return AdapterReview("unknown", f"missing observed {check}", sources)
    return AdapterReview("supported", "reviewed adapter layouts match", sources)


def review_handoff(profile: HandoffProfile | None, scope: HandoffScope,
                   evidence: Iterable[HandoffEvidence], *,
                   adapter_evidence: Iterable[AdapterEvidence] = ()) -> HandoffReview:
    """Check selected same-snapshot facts, including an explicit alignment history.

    Supply the actual requested goal and measured handoff pose, independently
    observed standstill, navigation control release and receiving acceptance,
    observed equipment/posture/load, and whether any manual alignment occurred.
    Use human for an in-loop operator confirmation and retrospective_review for
    independently reading the record of what actually happened after the run.
    A post-run review must still establish who accepted control at run time.
    The positional errors always describe the handoff pose, including when it
    followed manual alignment. They do not estimate navigation accuracy.
    """
    if not profile or not all(_text(value) for value in (
        scope.task_id, scope.navigation_call_id, scope.navigation_goal_id,
        scope.profile_id, scope.snapshot_id, profile.frame_id, profile.map_version,
        profile.reference_point, profile.end_effector, profile.posture, profile.load,
    )) or scope.profile_id != profile.profile_id:
        return HandoffReview("unknown", "missing or unbound profile/scope", "unknown")
    if profile.adapter_spec is not None:
        spec = profile.adapter_spec
        if (not isinstance(spec, AdapterSpec) or not isinstance(spec.configuration, AdapterConfiguration)
                or spec.configuration.deployed_end_effector != profile.end_effector):
            return HandoffReview("unknown", "adapter bound to different deployed end effector", "unknown")
        adapter = review_adapter(spec, adapter_evidence)
        if adapter.status != "supported":
            return HandoffReview(adapter.status, adapter.reason, "unknown")
    try:
        tolerances = validate_pose_fields({"position": profile.position_tolerance_m,
                                           "yaw": profile.yaw_tolerance_rad})
    except ValueError:
        return HandoffReview("unknown", "invalid tolerances", "unknown")
    if tolerances["position"] < 0 or not 0 <= tolerances["yaw"] <= pi:
        return HandoffReview("unknown", "invalid tolerances", "unknown")

    by_check = {}
    for row in evidence:
        if (row.scope != scope or not _text(row.source_ref)
                or row.origin not in ("system", "human", "retrospective_review") or row.check in by_check):
            return HandoffReview("unknown", "unbound or ambiguous evidence", "unknown")
        by_check[row.check] = row

    aligned = by_check.get("manually_aligned")
    if aligned is None or type(aligned.value) is not bool:
        return HandoffReview("unknown", "manual alignment history missing", "unknown")
    assistance = "autonomous"
    if aligned.value:
        assistance = "manual_align"
    elif any(row.origin == "human" for row in by_check.values()):
        assistance = "human_confirmed"

    profile_frame = (profile.frame_id, profile.map_version, profile.reference_point)
    poses = []
    for name in ("requested_goal", "measured_pose"):
        row = by_check.get(name)
        if row is None or not isinstance(row.value, FramedPose):
            return HandoffReview("unknown", f"missing {name}", assistance)
        value = row.value
        if (value.frame_id, value.map_version, value.reference_point) != profile_frame:
            return HandoffReview("unknown", f"incompatible frame for {name}", assistance)
        try:
            poses.append(validate_final_pose(value.pose))
        except ValueError:
            return HandoffReview("unknown", f"incomplete or invalid {name}", assistance)
    if by_check["requested_goal"].source_ref == by_check["measured_pose"].source_ref:
        return HandoffReview("unknown", "goal lacks separate measured evidence", assistance)
    try:
        distance, yaw_error = pose_errors(*poses)
    except ValueError:
        return HandoffReview("unknown", "unrepresentable position error", assistance)
    if distance > tolerances["position"] or yaw_error > tolerances["yaw"]:
        return HandoffReview("not_met", "handoff pose outside tolerance", assistance, distance, yaw_error)

    expected = {"standstill": True, "control_released": True, "handoff_accepted": True,
                "end_effector": profile.end_effector, "posture": profile.posture, "load": profile.load}
    for name, wanted in expected.items():
        row = by_check.get(name)
        if (row is None or type(row.value) is not type(wanted)
                or isinstance(wanted, str) and not _text(row.value)):
            return HandoffReview("unknown", f"missing or invalid {name}", assistance, distance, yaw_error)
        if row.value != wanted:
            return HandoffReview("not_met", f"unmet {name}", assistance, distance, yaw_error)
    return HandoffReview("supported", "snapshot supports handoff", assistance, distance, yaw_error)
