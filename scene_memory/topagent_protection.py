"""Check native protection declarations against independently reviewed cup identities."""

from .action_evidence import _id
from .v6_log import _matches


def matches_protected_action(actual, expected, *, legacy_protected_id=None):
    """Read old action journals that included the checked protection reference."""
    if isinstance(actual, dict) and "protected_id" in actual:
        if not _id(legacy_protected_id) or actual["protected_id"] != legacy_protected_id:
            return False
        actual = {role: value for role, value in actual.items() if role != "protected_id"}
    return isinstance(actual, dict) and actual.keys() == expected.keys() and _matches(actual, **expected)


def validate_story_protection(report, state):
    """Return a blocking reason or None for a reviewed 04/05 recommendation.

    Call only when the host must decide whether action or progress may proceed.
    A legacy host has no native protection journal and uses the story checks alone.
    """
    if report.get("story") not in ("04", "05") or "protections" not in state:
        return None
    reference = report.get("protection") or {}
    links = reference.get("observations") or {}
    instance = reference.get("instance_id")
    if not _id(instance) or not links:
        return "independent_protected_cup_identity_required"
    observation_id = report.get("observation_id")
    current_id = links.get(observation_id)
    targets = {oid for role, oid in (report.get("bindings") or {}).items() if role.endswith("_id")}
    if report.get("target") == instance or current_id in targets:
        return "protected_cup_conflicts_with_action_target"

    goals = {goal["id"]: goal for goal in state.get("goals") or () if goal.get("protected_ids")}
    accepted = state["protections"]
    if not isinstance(accepted, dict):
        return "host_protected_cup_declaration_conflict"
    if not goals and not accepted:
        return "host_protected_cup_declaration_required"
    if goals.keys() != accepted.keys():
        return "host_protected_cup_declaration_conflict"
    current = next((o["data"]["objects"] for o in reversed(state.get("observations", ()))
                    if o["observation_id"] == observation_id and o.get("subject") == "world"), {})
    for gid, goal in goals.items():
        records = accepted[gid]
        if (not isinstance(records, dict) or goal.get("kind") != "constraint"
                or set(goal["protected_ids"]) != records.keys()):
            return "host_protected_cup_declaration_conflict"
        for oid, source in records.items():
            if oid in targets:
                return "protected_cup_conflicts_with_action_target"
            if not _id(oid) or not _matches(source, label="cup") or links.get(source.get("observation_id")) != oid:
                return "host_protected_cup_identity_conflict"
            if current_id and oid in current and oid != current_id:
                return "host_protected_cup_identity_conflict"
    return None
