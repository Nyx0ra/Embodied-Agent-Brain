"""Resolve task 04 roles. The review_cup event protocol is synthetic only.

The caller selects the borrowed-cup task and supplies the departure record
from its own task memory. The instruction is never evidence of a cup's state.
An object ID denotes a candidate in this replay, not proof of physical identity.
"""

_REF = ("task_id", "scene_version", "desk_id", "subgoal_id", "call_id", "source", "seq")


def _named(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def _record(row):
    return (isinstance(row, dict) and all(_named(row.get(key)) for key in _REF[:-1])
            and type(row.get("seq")) is int and row["seq"] > 0
            and row["source"] == "synthetic_fixture" and row.get("synthetic") is True
            and all(_named(row[k]) for k in ("frame_ref", "session_id") if k in row)
            and row.get("stale", False) is False
            and row.get("real_dispatch_authorized") is False)


def departure_roles(original, visible, visibility):
    """Infer target and protected colours only from a covered departure inventory."""
    if (original not in (["blue", "white"], ["white", "blue"])
            or visibility != "full"
            or not isinstance(visible, list) or len(visible) != 1 or visible[0] not in original):
        return None, None
    return next(color for color in original if color != visible[0]), visible[0]


def _roles(checkpoint):
    return departure_roles(checkpoint.get("original_cups"), checkpoint.get("visible_cups"),
                           checkpoint.get("cup_area_visibility"))


def _objects(row):
    """Only a complete inventory with distinct IDs supports negative evidence."""
    objects = row.get("observed")
    if row.get("cup_area_visibility") != "full" or not isinstance(objects, list):
        return None
    ids = set()
    by_label = {}
    for obj in objects:
        if (not isinstance(obj, dict) or not _named(obj.get("id")) or obj["id"] in ids
                or not _named(obj.get("label")) or obj.get("occluded", False) is not False):
            return None
        ids.add(obj["id"])
        by_label[obj["label"]] = obj
    return by_label


def review_cup(checkpoint: dict, observations: list[dict]) -> dict:
    """Replay departure, optional long/small desk search, and manual return.

    Without search_desks only the original desk can be reviewed. A report at
    the long desk is terminal. The small desk can supply a retrieval candidate,
    but retrieval itself is outside this interface.
    """
    evidence = []
    result = dict(candidate_id=None, target_color=None, protected_color=None,
                  protected_object_ids=[], receiver_id=None, assistance=None,
                  physical_identity="unknown", real_dispatch_authorized=False,
                  evidence=evidence)

    def finish(status, reason, **fields):
        return dict(result, status=status, reason=reason, observation_request=None, **fields)

    def request(desk, reason):
        fields = ["distinct_ids", "cup_labels", "cup_area_visibility", "empty"]
        if desk == home:
            fields.append("pink_bowl_position")
        return dict(result, status="needs_observation", reason=reason,
                    observation_request=dict(task_id=checkpoint["task_id"], scene_version=checkpoint["scene_version"],
                                             subgoal_id="g2" if desk == home else "search",
                                             related_call_id=checkpoint["call_id"], desk_id=desk,
                                             required=fields, after_seq=evidence[-1]["seq"], allows_motion=False))

    if (not _record(checkpoint) or checkpoint["subgoal_id"] != "g1"
            or not _named(checkpoint.get("instruction")) or not isinstance(observations, list)):
        return finish("blocked", "invalid_departure_or_history")
    home = checkpoint["desk_id"]
    search = checkpoint.get("search_desks", {})
    if not isinstance(search, dict) or (search and (
            set(search) != {"long", "small"} or not all(_named(d) for d in search.values())
            or len({home, *search.values()}) != 3)):
        return finish("blocked", "invalid_search_desks")
    target, protected = _roles(checkpoint)
    result.update(target_color=target, protected_color=protected)
    refs = (*_REF, "frame_ref", "session_id")
    evidence.append({key: checkpoint[key] for key in refs if key in checkpoint})
    calls = {checkpoint["call_id"]}
    frames = {checkpoint.get("frame_ref")}
    desk = search.get("long", home)
    target_label, protected_label = f"{target} cup", f"{protected} cup"
    bound = {}
    seen_labels = {}
    by_label = None

    for index, row in enumerate(observations):
        if (not _record(row) or row["seq"] <= evidence[-1]["seq"] or row["call_id"] in calls
                or ("frame_ref" in row and row["frame_ref"] in frames)
                or any(row.get(k) != checkpoint.get(k) for k in ("task_id", "scene_version", "session_id"))
                or row["desk_id"] != desk
                or row.get("related_call_id", checkpoint["call_id"]) != checkpoint["call_id"]):
            return finish("blocked", "observation_scope_mismatch")
        if desk == home:
            if row["subgoal_id"] != "g2" or row.get("assistance") != "manual_return":
                return finish("blocked", "unverified_return")
            result["assistance"] = "manual_return"
        elif row["subgoal_id"] != "search" or row.get("assistance") is not None:
            return finish("blocked", "invalid_search")
        calls.add(row["call_id"])
        frames.add(row.get("frame_ref"))
        evidence.append({key: row[key] for key in refs if key in row})
        by_label = _objects(row)
        if by_label is None:
            continue
        if len(by_label) != len(row["observed"]):
            return finish("needs_clarification", "ambiguous_objects")
        if not target:
            if desk != home:
                return finish("needs_clarification", "departure_inconclusive")
            continue
        if not set(by_label) <= {target_label, protected_label, "pink bowl"}:
            return finish("needs_clarification", "unresolved_objects")
        for label, obj in by_label.items():
            if seen_labels.setdefault(obj["id"], label) != label:
                return finish("needs_clarification", "object_identity_conflict")
        if desk != home:
            if protected_label in by_label:
                return finish("needs_clarification", "protected_color_away_from_home")
            match = by_label.get(target_label)
            by_label = None
            if match is None:
                if desk == search["small"]:
                    return finish("needs_clarification", "not_found_on_search_desks")
                desk = search["small"]
                continue
            if desk == search["long"]:
                return finish("report_location", "pause_at_long_desk", location=desk,
                              reported_object_id=match["id"])
            if bound.setdefault(target_label, match["id"]) != match["id"]:
                return finish("needs_clarification", "object_identity_conflict")
            if match.get("empty") is not True:
                if index == len(observations) - 1:
                    return request(desk, "empty_cup_unconfirmed")
                continue
            desk = home
            if index == len(observations) - 1:
                return finish("retrieval_candidate", "found_at_small_desk",
                              candidate_id=match["id"], location=row["desk_id"])
            continue
        for label, obj in by_label.items():
            if bound.setdefault(label, obj["id"]) != obj["id"]:
                return finish("needs_clarification", "object_identity_conflict")
        if protected_label in by_label:
            result["protected_object_ids"] = [by_label[protected_label]["id"]]

    if by_label is not None and by_label.get("pink bowl", {}).get("position") == "center":
        result["receiver_id"] = by_label["pink bowl"]["id"]
    if not target:
        return finish("needs_clarification", "departure_inconclusive")
    if by_label is None:
        return request(desk, "full_observation_required")
    if target_label not in by_label or protected_label not in by_label or not result["receiver_id"]:
        return request(home, "incomplete_role_evidence")
    if by_label[target_label].get("empty") is not True:
        return request(home, "empty_cup_unconfirmed")
    return finish("candidate", "unique_match_after_manual_return", candidate_id=by_label[target_label]["id"])
