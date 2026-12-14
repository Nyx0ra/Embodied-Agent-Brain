"""Replay host-supplied actions between independent 619 observations.

Task policies own the semantic checks. This layer only links the proposed
action, its receipt and the next view. It has no executor or retry loop.
"""
from copy import deepcopy

from .action_evidence import _id, iter_checked_events, settled_receipt

_STOP = {"blocked", "paused", "needs_clarification", "effect_verified"}
_ACTION = ("skill", "item_id", "destination_id")


def _checkpoint_ok(row):
    return (isinstance(row, dict) and row.get("source") == "synthetic_fixture"
            and row.get("synthetic") is True and row.get("real_dispatch_authorized") is False
            and all(_id(row.get(k)) for k in ("task_id", "scene_version", "instruction", "call_id"))
            and ("session_id" not in row or _id(row["session_id"]))
            and type(row.get("seq")) is int and row["seq"] > 0)


def review_chain(checkpoint, events, step):
    """Rebuild a read-only result from the original checkpoint and complete history.

    step receives (checkpoint, mutable state, independent view, pending receipt).
    A partial effect keeps the receipt pending unless step marks it consumed.
    """
    state = {}
    pending = None
    previous = checkpoint
    verdict = dict(status="needs_observation", reason="initial_view_required")

    def finish(status=None, reason=None):
        current = dict(verdict) if status is None else dict(status=status, reason=reason)
        action = current.pop("action", None)
        if current["status"] != "candidate":
            action = None
        request = None
        if current["status"] in ("needs_observation", "waiting"):
            request = dict(task_id=checkpoint["task_id"], scene_version=checkpoint["scene_version"],
                           event="chain_view", related_call_id=(pending or previous)["call_id"],
                           after_seq=previous["seq"], required=current.get("required", []), allows_motion=False)
        return deepcopy(dict(current, state=state, action=action, candidate_id=action["item_id"] if action else None,
                             based_on_call_id=previous["call_id"] if action else None,
                             observation_request=request, pending_call_id=pending["call_id"] if pending else None,
                             verified_subgoal_ids=state.get("verified_subgoal_ids", []),
                             real_dispatch_authorized=False, physical_result_verified=False))

    if not _checkpoint_ok(checkpoint) or not isinstance(events, list):
        return finish("paused", "invalid_checkpoint_or_events")
    if not events:
        return finish()
    checked = iter_checked_events(checkpoint, [], events)
    while True:
        try:
            row = next(checked)
        except StopIteration:
            return finish()
        except ValueError:
            return finish("paused", "invalid_chain_evidence")
        if verdict["status"] in _STOP:
            if verdict["status"] == "effect_verified":
                return finish("paused", "unexpected_event_after_completion")
            return finish()
        if row["related_call_id"] != (pending or previous)["call_id"]:
            return finish("paused", "wrong_predecessor")
        if row["event"] == "action":
            if pending or verdict["status"] != "candidate":
                return finish("blocked", "action_without_candidate")
            if any(row.get(k) != verdict["action"][k] for k in _ACTION):
                return finish("blocked", "unexpected_action")
            pending = row
            if not settled_receipt(row):
                return finish("paused", "check_original_call")
            if row.get("assistance") is not None:
                return finish("paused", "unexpected_assistance")
            if (row.get("protected_stationary") is False
                    or row.get("moved_object_ids", [row["item_id"]]) != [row["item_id"]]):
                return finish("blocked", "unexpected_moved_objects")
            verdict = dict(status="needs_observation", reason="post_action_view_required")
        elif row["event"] == "chain_view":
            if row.get("fresh_after_settle") is not True or row.get("independent_of_executor") is not True:
                return finish("paused", "unverified_chain_view")
            if row.get("protected_stationary") is False:
                return finish("blocked", "protected_object_moved")
            verdict = step(checkpoint, state, row, pending)
            status = verdict["status"]
            if status == "candidate" and not all(_id(verdict["action"].get(k)) for k in _ACTION):
                raise ValueError("invalid action from task policy")
            if status not in _STOP | {"needs_observation", "waiting", "candidate"}:
                raise ValueError("unknown task policy status")
            consumed = verdict.pop("consumed", False)
            if consumed or status in ("candidate", "effect_verified"):
                pending = None
        else:
            return finish("paused", "unknown_chain_event")
        previous = row
