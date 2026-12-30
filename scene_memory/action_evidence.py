"""Causal ordering and provenance for synthetic 619 action and view records."""
import json


class EvidenceError(ValueError):
    """A known unmet condition when interpreting the input evidence."""


def require_evidence(condition, reason):
    if not condition:
        raise EvidenceError(reason)


def review_fault(error):
    """Locate a review failure without exposing provider payloads or arguments."""
    origin = error.__traceback__
    while origin.tb_next:
        origin = origin.tb_next
    module = origin.tb_frame.f_globals["__name__"]
    return dict(error_type=type(error).__name__, error_source=f"{module}:{origin.tb_lineno}")


def _id(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def settled_receipt(row):
    """An action result with confirmed handoff still needs independent effect evidence."""
    return (isinstance(row, dict) and row.get("status") == "completed"
            and all(row.get(k) is True for k in ("control_released", "stopped", "receiver_accepted")))


def checked_events(checkpoint, observations, events):
    """Check the suffix after a reviewed prefix, preserving arrival order.

    The task reviewer additionally checks the required predecessor and object
    roles. Source sequence numbers refer to synthetic events, never wall time.
    """
    return list(iter_checked_events(checkpoint, observations, events))


def iter_checked_events(checkpoint, observations, events):
    """Yield evidence in order so an invalid tail does not erase verified progress."""
    if (not isinstance(checkpoint, dict) or not isinstance(observations, list)
            or not isinstance(events, list) or not events):
        raise ValueError("missing evidence sequence")
    progress = checkpoint.get("progress", [])
    if not isinstance(progress, list):
        raise ValueError("invalid progress")
    calls, frames, previous = set(), set(), 0
    prior = [checkpoint, *progress, *observations]
    if isinstance(checkpoint.get("facts"), dict):
        prior.append(checkpoint["facts"])
    for row in prior:
        if not isinstance(row, dict):
            raise ValueError("invalid prefix")
        if _id(row.get("call_id")):
            calls.add(row["call_id"])
        for field in ("frame_ref", "white_cup_reference", "evidence_ref"):
            if _id(row.get(field)):
                frames.add(row[field])
        if type(row.get("seq")) is int:
            previous = max(previous, row["seq"])

    seen = {}
    for row in events:
        if (not isinstance(row, dict) or not _id(row.get("event"))
                or not _id(row.get("call_id")) or not _id(row.get("related_call_id"))
                or row.get("synthetic") is not True or row.get("real_dispatch_authorized") is not False
                or row.get("source") != "synthetic_fixture" or row.get("stale", False) is not False
                or any(not _id(row.get(k)) or row[k] != checkpoint.get(k) for k in ("task_id", "scene_version"))
                or row.get("session_id") != checkpoint.get("session_id")):
            raise ValueError("invalid action evidence scope")
        call = row["call_id"]
        try:
            encoded = json.dumps(row, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid evidence data") from error
        if call in seen:
            if encoded != seen[call]:
                raise ValueError("conflicting action evidence")
            continue
        if (call in calls or row["related_call_id"] not in calls
                or type(row.get("seq")) is not int or row["seq"] <= previous):
            raise ValueError("invalid event order or call reference")
        if row["event"].endswith("_view") and "frame_ref" not in row:
            raise ValueError("missing observation frame")
        for field in ("frame_ref", "tilt_frame_ref"):
            if field in row:
                if not _id(row[field]) or row[field] in frames:
                    raise ValueError("invalid or reused frame")
                frames.add(row[field])
        calls.add(call)
        previous = row["seq"]
        seen[call] = encoded
        yield row
