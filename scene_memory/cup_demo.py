"""Review a synthetic return and empty-cup gesture, never liquid transfer.

The same home inventory applies to both borrowing histories. Only the
departure observation selects a role. IDs are local to the supplied scene.
"""

from .action_evidence import iter_checked_events, settled_receipt
from .borrowed_cup import _named, review_cup


def _inventory(checkpoint):
    slots = checkpoint.get("cup_slots")
    bowl = checkpoint.get("bowl_id")
    if (not isinstance(slots, dict) or set(slots) != {"blue", "white"} or not _named(bowl)
            or any(not isinstance(s, dict) or not _named(s.get("id"))
                   or s.get("position") not in ("left", "right") for s in slots.values())):
        return None
    if (slots["blue"]["position"] == slots["white"]["position"]
            or len({bowl, slots["blue"]["id"], slots["white"]["id"]}) != 3):
        return None
    return {**{s["id"]: (f"{color} cup", s["position"]) for color, s in slots.items()},
            bowl: ("pink bowl", "center")}


def _check_home(row, inventory, target, bowl):
    """Return (view verdict, cups home). The receiver may still need moving."""
    if row.get("independent_of_executor") is not True or row.get("fresh_after_settle") is not True:
        return "unverified_view", False
    fields = ("stable", "hands_clear", "protected_stationary")
    if any(row.get(k) is False for k in fields):
        return "home_evidence_conflict", False
    objects = row.get("observed")
    if not isinstance(objects, list):
        return "incomplete_view", False
    seen = {}
    complete = row.get("cup_area_visibility") == "full" and all(row.get(k) is True for k in fields)
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("occluded", False) is not False or not _named(obj.get("id")):
            complete = False
            continue
        item = obj["id"]
        if item in seen or item not in inventory:
            return "home_evidence_conflict", False
        seen[item] = obj
        label, position = inventory[item]
        if obj.get("label") not in (None, label) or (item != bowl and obj.get("position") not in (None, position)):
            return "home_evidence_conflict", False
        if item != bowl and (obj.get("label") is None or obj.get("position") is None):
            complete = False
    if not complete or not (inventory.keys() - {bowl}) <= seen.keys():
        return "incomplete_view", False
    if seen[target].get("empty") is False:
        return "nonempty_cup", True
    if seen[target].get("empty") is not True:
        return "empty_cup_unconfirmed", True
    receiver = seen.get(bowl, {})
    if not receiver.get("label") or not _named(receiver.get("position")):
        return "receiver_unconfirmed", True
    if row["event"] == "pour_view":
        if receiver["position"] != "center" or row.get("upright") is False:
            return "home_evidence_conflict", True
        return ("confirmed" if row.get("upright") is True else "upright_unconfirmed"), True
    if receiver["position"] != "center":
        return "bowl_not_centered", True
    if row.get("pour_space_clear") is False:
        return "insufficient_pour_space", True
    return ("confirmed" if row.get("pour_space_clear") is True else "pour_space_unconfirmed"), True


def review_demo(checkpoint: dict, observations: list[dict], events: list[dict]) -> dict:
    """Review retrieve → cup_view → pour → pour_view, or skip retrieve after manual return.

    Every retry view references its original action. A pour must reference
    the latest complete precheck. No receipt by itself proves an effect.
    """
    base = review_cup(checkpoint, observations)
    result = dict(base, return_verified=False, real_dispatch_authorized=False,
                  physical_result_verified=False, physical_identity="unknown")
    if base["status"] not in ("candidate", "retrieval_candidate"):
        if base["status"] == "needs_observation" and events:
            result.update(status="blocked", reason="action_without_candidate", observation_request=None)
        return result
    target = result.pop("candidate_id")
    result.pop("location", None)
    result.update(candidate_id=None, observation_request=None)

    def finish(status, reason, **fields):
        return {**result, "status": status, "reason": reason, **fields}

    inventory = _inventory(checkpoint)
    if not inventory or target != checkpoint["cup_slots"][base["target_color"]]["id"]:
        return finish("blocked", "invalid_home_inventory")
    protected = checkpoint["cup_slots"][base["protected_color"]]["id"]
    bowl = checkpoint["bowl_id"]
    manual = base["assistance"] == "manual_return"
    if manual and (base["receiver_id"] != bowl or base["protected_object_ids"] != [protected]):
        return finish("blocked", "manual_return_identity_conflict")
    result["protected_object_ids"] = [protected]
    ordered = iter_checked_events(checkpoint, observations, events)
    home = checkpoint["desk_id"]
    anchor = observations[-1]["call_id"]
    phase = "cup_view" if manual else "retrieve"
    ready = None
    pour = None
    tilt = None
    reason = "home_observation_required"
    while True:
        try:
            row = next(ordered)
        except StopIteration:
            break
        except ValueError:
            return finish("blocked", "invalid_action_history")
        event = row["event"]
        if (row.get("desk_id") != home or row.get("assistance", base["assistance"]) != base["assistance"]
                or row["related_call_id"] != (ready if event == "pour" else anchor)):
            return finish("blocked", "invalid_demo_link")
        if event != phase and not (phase == "cup_view" and event == "pour" and ready):
            return finish("blocked", "unexpected_demo_event")
        if event in ("retrieve", "pour"):
            # Even a timeout does not imply the cup stayed at its last position.
            result.pop("location", None)
            if row.get("item_id") != target:
                return finish("blocked", "wrong_cup")
            if not settled_receipt(row):
                return finish("paused", "check_original_call", pending_call_id=row["call_id"])
            if row.get("protected_stationary") is False or row.get("moved_object_ids", [target]) != [target]:
                return finish("blocked", "unexpected_moved_objects")
            if event == "retrieve":
                checks = ("grasped_before_walk", "held_in_transit", "settled_before_release", "released")
                if row.get("from_desk_id") != base["location"] or not all(row.get(k) is True for k in checks):
                    return finish("blocked", "unverified_retrieval")
                phase = "cup_view"
            else:
                if row.get("receiver_id") != bowl:
                    return finish("blocked", "wrong_receiver")
                pour = row
                phase = "pour_view"
                reason = "pour_evidence_required"
            anchor = row["call_id"]
            result["evidence"].append({"event": event, "seq": row["seq"], "call_id": anchor})
            continue

        reason, cups_home = _check_home(row, inventory, target, bowl)
        if reason != "unverified_view":
            result["evidence"].append({k: row[k] for k in ("event", "seq", "call_id", "frame_ref")})
        if cups_home:
            result.update(location=home)
            if event == "cup_view":
                result.update(return_verified=not manual)
        if reason in ("home_evidence_conflict", "nonempty_cup", "insufficient_pour_space"):
            return finish("blocked", reason)
        if event == "cup_view":
            ready = row["call_id"] if reason == "confirmed" else None
            if ready:
                result.update(receiver_id=bowl)
            continue

        # A later clear terminal view may resolve occlusion but cannot establish
        # a past tilt from a static upright cup. Retain explicit motion evidence.
        if reason != "unverified_view" and row.get("tilt_frame_ref"):
            seq = row.get("tilt_seq")
            if (type(seq) is not int or not pour["seq"] < seq < row["seq"]
                    or row.get("tilted_item_id") != target or row.get("tilt_toward_id") != bowl):
                return finish("blocked", "invalid_tilt_evidence")
            tilt = row["tilt_frame_ref"]
            result["tilt_frame_ref"] = tilt
        if reason == "confirmed" and not tilt:
            reason = "missing_tilt_evidence"

    if phase == "cup_view" and ready:
        return finish("pour_candidate", "empty_cup_and_bowl_ready", candidate_id=target)
    if phase == "pour_view" and reason == "confirmed" and tilt:
        return finish("effect_verified", "empty_cup_gesture_verified", demonstrated_item_id=target)
    request = dict(task_id=checkpoint["task_id"], scene_version=checkpoint["scene_version"],
                   desk_id=home, event=phase, related_call_id=anchor, after_seq=row["seq"],
                   allows_motion=False, target_id=target, protected_object_ids=[protected], receiver_id=bowl)
    return finish("needs_observation", reason, observation_request=request)
