"""Join the three independent post-box records to a desk observation.

Only verified event intervals on the same clock, for the same controller
handoff and desk, can establish temporal order. The old box receipt, camera
image and pre-action control_accepted are never used as substitutes.
"""
from .action_evidence import _id
from .desk_placement import _number, _vector


_EVENTS = ("receiver_accepted", "returned_to_desk", "settled_at_desk")


def bind_return(packet, view, records, *, desk_id):
    """Adapt independent, externally verified reports. Do not manufacture missing events.

    Each report has its own source_ref, interval_s and explicit boolean value.
    view.settle is the same stop reference consumed by measure_desk. Frames
    bound to a different stop cannot be paired with these event records.
    """
    missing, conflicts, facts = [], [], {}

    def result():
        status = "conflict" if conflicts else "unknown" if missing else "ready"
        return dict(status=status, facts={} if conflicts else facts, missing=missing, conflicts=conflicts)

    try:
        req = packet["request"]
        if (req["kind"] != "observe" or req["subgoal_id"] != "stage"
                or req["execution_authorized"] is not False or not _id(desk_id)
                or not set((*_EVENTS, "box_call_id")).issubset(req["fields"])
                or type(req["scene_version"]) is not int or req["scene_version"] <= 0
                or not all(_id(k) for k in (packet["run_id"], req["task_id"], req["call_id"],
                                            req["after_call"], view["frame_ref"], view["clock_id"]))
                or view["run_id"] != packet["run_id"]
                or any(type(view[k]) is not type(req[k]) or view[k] != req[k]
                       for k in ("task_id", "call_id", "scene_version", "after_call"))):
            raise ValueError
        scope = dict(run_id=packet["run_id"], task_id=req["task_id"], box_call_id=req["after_call"],
                     clock_id=view["clock_id"])
        if not isinstance(records, dict) or set(records) - set(_EVENTS):
            raise ValueError
        seen = set()
        upper = None
        for key in _EVENTS:
            event = records.get(key)
            if event is None:
                missing.append(key)
                continue
            if (event["kind"] != key or event["desk_id"] != desk_id
                    or any(event[k] != v for k, v in scope.items())
                    or not _id(event["source_ref"]) or event["source_ref"] in seen):
                conflicts.append(key + "_binding")
                continue
            seen.add(event["source_ref"])
            if event.get("verified") is not True or event.get("value") is None:
                missing.append(key)
                continue
            interval = event.get("interval_s")
            if interval is None:
                missing.append(key + "_time")
                continue
            if (type(event["value"]) is not bool or not _vector(interval, 2)
                    or not 0 <= interval[0] <= interval[1]):
                raise ValueError
            if upper is not None and upper >= interval[0]:
                (conflicts if lower > interval[1] else missing).append(key + "_order")
            lower, upper = interval
            facts[key] = event["value"]
        if facts.get("settled_at_desk") is True:
            stop = view.get("settle")
            if not stop:
                missing.append("settle_reference")
            elif (any(stop[k] != v for k, v in scope.items()) or not _number(stop["upper_s"])
                  or stop["upper_s"] != upper or stop["verified"] is not True
                  or stop["source_ref"] != records["settled_at_desk"]["source_ref"]):
                conflicts.append("settle_reference")
            for name in ("depth_s", "rgb_s"):
                if not _vector(view.get(name), 2) or view[name][0] > view[name][1]:
                    missing.append(name)
                elif view[name][0] <= upper:
                    conflicts.append("observation_before_stop")
        if missing:
            # Avoid a partial positive chain. Still expose scoped negatives for pause.
            facts = {k: v for k, v in facts.items() if v is False}
        if facts:
            facts["box_call_id"] = req["after_call"]
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        conflicts.append("invalid_return_record")
    return result()
