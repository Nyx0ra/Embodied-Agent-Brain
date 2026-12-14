"""Portable, stateless 619 review. Only caller-supplied synthetic evidence is read."""
from copy import deepcopy
import json

from .action_evidence import _id
from .borrowed_cup import review_cup
from .cup_demo import review_demo
from .desk_placement import review_placement
from .desk_reinspection import review_desk
from .guest_setup import review_guest
from .meeting_cleanup import review_cleanup
from .table_transfer import review_transfer

VERSION = "619.offline.v1"
CHAINS = {"guest": review_guest, "transfer": review_transfer, "cleanup": review_cleanup}
REVIEWS = {"desk": review_desk, "cup": review_cup}
EFFECTS = {"desk": review_placement, "cup": review_demo}


def _review(kind, cp, rows):
    if kind in CHAINS:
        return CHAINS[kind](cp, rows)
    # Never use a late untyped observation to justify an earlier action.
    split = next((i for i, row in enumerate(rows) if "event" in row), len(rows))
    if split < len(rows):
        return EFFECTS[kind](cp, rows[:split], rows[split:])
    return REVIEWS[kind](cp, rows)


def review_history(kind, cp, rows):
    """For the host's already scoped, deduplicated journal. Preserve native fields."""
    result = _review(kind, cp, rows)
    status = result["status"]
    action = result.get("action")
    request = result.get("observation_request")
    pending = result.get("pending_call_id")
    if kind == "desk" and status == "candidate":
        action = dict(skill="place", item_id=result["candidate_id"], destination_id=result["zone_id"])
    elif kind == "cup" and status == "retrieval_candidate":
        action = dict(skill="retrieve", item_id=result["candidate_id"], destination_id=cp["desk_id"])
    elif kind == "cup" and status == "pour_candidate":
        action = dict(skill="pour", item_id=result["candidate_id"], destination_id=result["receiver_id"])
    elif kind == "cup" and status == "candidate":
        # A role match after assisted return is not yet a pour proposal.
        request = dict(task_id=cp["task_id"], scene_version=cp["scene_version"], desk_id=cp["desk_id"],
                       event="cup_view", related_call_id=rows[-1]["call_id"], after_seq=rows[-1]["seq"],
                       target_id=result["candidate_id"], receiver_id=result["receiver_id"],
                       protected_object_ids=result["protected_object_ids"], allows_motion=False)
    if kind == "desk" and status in ("paused", "needs_observation"):
        pending = result.get("placement_call_id")
    if kind == "cup" and request and request.get("event") in ("cup_view", "pour_view"):
        if request["event"] == "pour_view" or not result.get("assistance"):
            pending = request["related_call_id"]

    decision = {"waiting": "wait", "blocked": "block", "needs_clarification": "clarify",
                "paused": "pause", "report_location": "report", "effect_verified": "verified"}.get(status)
    if decision is None:
        decision = "propose" if action else "observe"
    if decision == "observe" and not request:
        raise ValueError("missing observation request")
    verified = list(result.get("verified_subgoal_ids", []))
    if kind == "cup":
        if result.get("return_verified"):
            verified.append("retrieve")
        if status == "effect_verified":
            verified.append("empty_cup_demo")
    return deepcopy(dict(result, contract_version=VERSION, kind=kind, task_id=cp["task_id"],
                         session_id=cp.get("session_id"), scene_version=cp["scene_version"],
                         evidence_count=len(rows), decision=decision, action=action,
                         based_on_call_id=rows[-1]["call_id"] if action else None,
                         observation_request=request, pending_call_id=pending,
                         verified_subgoal_ids=verified, assistance=result.get("assistance", result.get("state", {}).get("assistance")),
                         synthetic=True, physical_result_verified=False, real_dispatch_authorized=False))


def review_packet(packet):
    """Evaluate one complete history prefix. Reject invalid envelopes before judging."""
    if (not isinstance(packet, dict) or set(packet) != {"contract_version", "kind", "checkpoint", "rows"}
            or packet["contract_version"] != VERSION):
        raise ValueError("invalid packet or unsupported version")
    kind, cp, rows = packet["kind"], packet["checkpoint"], packet["rows"]
    if not _id(kind) or (kind not in CHAINS and kind not in REVIEWS):
        raise ValueError("unknown task kind")
    scope = ("task_id", "scene_version", "session_id")
    if (not isinstance(cp, dict) or not all(_id(cp.get(k)) for k in (*scope, "instruction"))
            or not isinstance(rows, list)):
        raise ValueError("invalid checkpoint or rows")
    unique, seen = [], set()
    for i, row in enumerate([cp, *rows]):
        if (not isinstance(row, dict) or row.get("source") != "synthetic_fixture"
                or row.get("synthetic") is not True or row.get("real_dispatch_authorized") is not False
                or any(row.get(k) != cp[k] for k in scope)
                or (i and not _id(row.get("call_id")))):
            raise ValueError(f"invalid scope or source at input {i}")
        encoded = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if i and encoded not in seen:
            unique.append(row)
            seen.add(encoded)
    return review_history(kind, cp, unique)
