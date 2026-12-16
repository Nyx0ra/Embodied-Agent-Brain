"""Task 05 owner-side observation intake for the synthetic V6 exchange."""
from .action_evidence import _id
from .desk_placement import _measures, _number, _vector
from .v6_host_provider import _pending, _send, accept_desk_view
from .v6_log import digest
from .v6_stage_guard import _action_input


def _simple(port, packet, view, config):
    req = packet["request"]
    facts = view.get("observed")
    if (not isinstance(facts, dict) or not _id(view.get("source_ref"))
            or view.get("method") != "independent_observation" or view.get("verified") is not True
            or facts.keys() - set(req["fields"]) or "control_accepted" in facts):
        raise ValueError("expected direct, scoped shelf or box observations")
    facts = dict(facts)
    shelf = req["kind"] == "observe" and req["subgoal_id"] == "shelf"
    if not shelf and config is not None:
        raise ValueError("initial reference only belongs to the shelf observation")
    if shelf:
        policy = port.run.state["guard_config"]["placement_policy"]
        if policy:
            white = policy["white_start"]
            if (white["frame_ref"] != view["frame_id"] or
                    facts.get("original_id", white["id"]) != white["id"]):
                raise ValueError("mismatched initial measurement")
        elif config is None and facts.get("white_bound") is True:
            # Do not credit an unmeasured reference or dispatch the first preview.
            facts.pop("white_bound")
    if "control" in view:
        control = view["control"]
        if ("control_accepted" not in req["fields"] or not isinstance(control, dict)
                or not _id(control.get("source_ref")) or control["source_ref"] == view["source_ref"]
                or any(control.get(k) != view[k] for k in ("run_id", "task_id", "call_id", "frame_id"))
                or any(not _id(view.get(k)) or control.get(k) != view[k] for k in ("box_id", "mat_id"))):
            raise ValueError("unlinked control confirmation")
        if control.get("verified") is True:
            facts["control_accepted"] = control.get("accepted")
    return _send(port, packet, view, view["frame_id"], facts, initial_reference=config)


def _arrays(view):
    """Decode JSON grids without rounding, wrapping or treating integers as masks."""
    import numpy as np

    def grid(value, dtype):
        if not isinstance(value, list):
            return value  # measure_desk checks native arrays, dimensions and calibration
        boolean = dtype == np.bool_
        limit = None if boolean else np.iinfo(dtype).max
        for row in value:
            if not isinstance(row, list) or any(
                    (type(v) is not bool if boolean else type(v) is not int or not 0 <= v <= limit)
                    for v in row):
                raise ValueError("invalid JSON pixel value")
        return np.asarray(value, dtype=dtype)

    result = dict(view)
    for key, dtype in (("depth_mm", np.uint16), ("source", np.uint8), ("excluded", np.bool_)):
        if key in view:
            result[key] = grid(view[key], dtype)
    if isinstance(view.get("instances"), list):
        result["instances"] = [dict(c, anchor_mask=grid(c.get("anchor_mask"), np.bool_))
                               for c in view["instances"]]
    return result


def _movement(view, before, req, white_id):
    record = view.get("motion")
    if record is None:
        return {}
    if (not isinstance(record, dict) or not _id(record.get("source_ref"))
            or record.get("action_id") != req["after_call"] or record.get("before") != before["frame_ref"]
            or record.get("after") != view["frame_ref"]
            or any(record.get(k) != view[k] for k in ("run_id", "task_id", "clock_id"))):
        raise ValueError("unlinked placement movement")
    if record.get("verified") is not True or record.get("independent_of_executor") is not True:
        return {}
    moved = record.get("moved_ids")
    interval = record.get("interval_s")
    if (not isinstance(moved, list) or not all(map(_id, moved)) or len(moved) != len(set(moved))
            or not _vector(interval, 2) or not 0 <= interval[0] <= interval[1]):
        raise ValueError("invalid placement movement")
    end = max(view["rgb_s"][1], view["depth_s"][1])
    if interval[1] < before["start_s"] or interval[0] > end:
        raise ValueError("movement outside placement interval")
    if white_id in moved:
        return dict(protected_stationary=False)
    if (record.get("continuous") is not True or interval[0] > before["start_s"] or interval[1] < end):
        return {}
    return dict(moved_object_ids=moved, independent_of_executor=True, protected_stationary=True)


def _placed(port, packet, view, config):
    from .v6_desk_geometry import measure_desk

    state, req = port.run.state, packet["request"]
    settings = state["guard_config"]
    policy, before = settings["placement_policy"], settings.get("desk_before")
    frame, _ = _action_input(state, "stage", "stage_blue", req["after_call"])
    if (not before or frame != before["frame_ref"] or not policy or set(config) != {"calibration", "desk_id"}
            or view.get("desk_id") != config["desk_id"] or config["desk_id"] != before["desk_id"]
            or view.get("clock_id") != before["clock_id"] or view.get("depth_ref") == before["depth_ref"]
            or digest(config["calibration"]) != before["calibration"]):
        raise ValueError("missing or inconsistent placement anchor")
    proof = view.get("independent", {})
    if (not isinstance(proof, dict) or proof.keys() - {"cable_in_zone", "stable", "gripper_clear"}
            or any(type(v) is not bool for v in proof.values()) or not _id(view.get("source_ref"))
            or view.get("verified") is not True or view.get("method") != "independent_observation"):
        raise ValueError("unexpected placement evidence")
    result = measure_desk(packet, view, config["calibration"], policy, placed=True)
    if result["conflicts"]:
        raise ValueError("invalid placement geometry: " + ", ".join(result["conflicts"]))
    facts = result["facts"]
    if "cable_in_zone" in proof:
        facts["cable_in_zone"] = proof["cable_in_zone"]
    stop = view.get("settle") or {}
    if _number(stop.get("upper_s")) and stop["upper_s"] <= before["end_s"]:
        raise ValueError("placement stop predates input")
    if all(_vector(view.get(k), 2) for k in ("rgb_s", "depth_s")):
        facts.update(_movement(view, before, req, policy["white_start"]["id"]))
    if "cups" in facts:
        blue, white = facts["cups"]
        blue.update({k: proof[k] for k in ("stable", "gripper_clear") if k in proof})
        checks = _measures(policy, facts, blue["id"], white["id"])
        orientation = checks["grasp_orientation"]
        facts.update(blue_centered=checks["footprint_in_zone"], grip_space=checks["grasp_clearance"],
                     orientation_ok=True if orientation == "not_applicable" else orientation)
        if facts.get("protected_stationary") is True and all(
                checks[k] is True for k in ("white_position", "white_orientation")):
            facts["white_unchanged"] = True
    receipt = _send(port, packet, view, view["frame_ref"], facts)
    return dict(receipt, missing=result["missing"])


def accept_stage_view(port, view, *, config=None):
    """Use shelf calibration, control proof or desk evidence only at its own step."""
    pending = port.run.state["pending"]
    stage = pending and pending["subgoal_id"] == "stage"
    packet = _pending(port, "05", view, "frame_ref" if stage else "frame_id")
    if not stage:
        return _simple(port, packet, view, config)
    if not isinstance(config, dict):
        raise ValueError("missing desk configuration")
    view = _arrays(view)
    if packet["request"]["kind"] == "verify_effect":
        return _placed(port, packet, view, config)
    if set(config) != {"calibration", "records", "desk_id"}:
        raise ValueError("expected calibration, desk and return records")
    receipt = accept_desk_view(port, view, **config)
    if "cups" in receipt["supplied"]:
        port.run.state["guard_config"]["desk_before"] = dict(
            desk_id=config["desk_id"], calibration=digest(config["calibration"]),
            clock_id=view["clock_id"], depth_ref=view["depth_ref"], frame_ref=view["frame_ref"],
            start_s=min(view["depth_s"][0], view["rgb_s"][0]), end_s=max(view["depth_s"][1], view["rgb_s"][1]))
    return receipt
