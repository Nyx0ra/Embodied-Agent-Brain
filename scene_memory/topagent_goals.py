"""Compare proposed changes in 619 intent with whole-body skill contracts.

One result per original request, even for an updated group count. This is a
compatibility report. It never constructs a plan, approves a binding or sends
an action. The keys of overrides are "<task_number>.<subgoal_id>".
"""
from collections import Counter
from copy import deepcopy

from .action_evidence import _id
from .topagent_memory import review_group
from .topagent_preflight import role_queries
from .topagent_skills import BOX, DOCUMENTED, SHELF, TASKS
from .v6_log import _matches, _require


# Only action families with a whole-body analogue have an entry. The trained
# action is indivisible: e.g. joint packing cannot implement a single slot move.
_ANALOGUES = {
    "shelve_bowl": ("shelve_bowl", SHELF),
    "move_box": ("carry_box", BOX),
    "place_seat": ("push_chair", TASKS["chair"]),
    "discard_white_carton": ("discard_right", TASKS["discard"]),
}


def _contract(skill, target, params):
    """Return an intent mismatch, independent of observation or model availability."""
    if skill == "move_box":
        if target != "loaded_box" or params != {"destination": "floor"}:
            return "requires_loaded_open_box_to_ordinary_floor"
    elif skill == "place_seat":
        if target != "available_chair" or params != {"region": "table", "facing": None}:
            return "requires_table_destination_without_orientation_constraint"
    elif skill == "shelve_bowl":
        if target != "bowl" or set(params) != {"layer"} or not _matches(params, layer=2):
            return "requires_bowl_and_second_shelf"
    elif skill == "discard_white_carton":
        if target != "white_carton" or params not in ({}, {"side": "right"}):
            return "requires_white_carton_and_right_pedal_bin"


def _candidate(skill, target, params, tool, catalog, whole_body):
    analogue = _ANALOGUES.get(skill)
    if not analogue:
        if tool:
            return "incompatible", "no_matching_whole_body_action"
        return "external_skill_required", "needs_external_skill_and_effect_check"
    if tool != analogue[0]:
        return "incompatible", "tool_changes_action"
    mismatch = _contract(skill, target, params)
    if mismatch:
        return "incompatible", mismatch
    task = analogue[1]
    step = DOCUMENTED[task]
    entry = catalog.get(task, {})
    if (not _matches(entry, documented_step=step, release_step=step, configured=True)
            or entry.get("instruction_matches", task != SHELF) is not True):
        return "catalog_mismatch", "release_unconfirmed"
    if whole_body is not None:
        spec = whole_body.get(tool)
        if (not isinstance(spec, (list, tuple)) or len(spec) < 2
                or spec[0] != task or type(spec[1]) is not int or spec[1] != step):
            return "catalog_mismatch", "host_mapping_unconfirmed"
    return "whole_body_candidate", "needs_current_bindings_and_workstation_checks"


def _queries(skill, target, params):
    if skill in ("put_bowl", "close_drawer"):
        expected = "bowl" if skill == "put_bowl" else "drawer"
        _require(target == expected and not params, "Unsupported drawer action")
    if skill in ("move_slot", "store_old_cup", "retrieve_cup", "tilt_empty", "stage_blue"):
        fields = {"move_slot": {"src", "dst"}, "store_old_cup": set(), "retrieve_cup": {"source"},
                  "tilt_empty": {"protected"}, "stage_blue": {"protected"}}
        _require(set(params) == fields[skill], "Unsupported cup action parameters")
    if skill == "move_box" and target == "loaded_box":
        return {"box": dict(target_label="box", attributes=dict(has_items=True, open_end=True))}
    if skill == "place_seat" and params.get("region") == "table":
        return {"seat": dict(target_label="chair", attributes=dict(pushable=True)),
                "destination": dict(target_label="table", attributes={})}
    if skill in ("tilt_empty", "stage_blue"):
        _require(_id(params.get("protected")) and target != params["protected"],
                 "Target and protected cup must differ")
    if skill in ("move_slot", "store_old_cup"):
        _require(len(target.split(".")) == 2 and all(map(_id, target.split("."))),
                 "Expected station.colour target")
    if skill == "move_slot":
        _require(all(type(params.get(k)) is int and params[k] >= 0 for k in ("src", "dst"))
                 and params["src"] != params["dst"], "Expected distinct source and destination slots")
    if skill == "retrieve_cup":
        _require(_id(params.get("source")), "Missing retrieval station")
    return role_queries(dict(skill=skill, target=target, parameters=params))


def review_goals(skills, *, overrides=None, source=None, whole_body=None):
    """Check skills.json without changing historical selections or default intent.

    An override may name a proposed tool and change target or parameters.
    Per-call patches under by_call are scoped to that exact historical goal.
    For 01.water use group={nouns, count, destination} instead. A station
    inventory is optional and only contributes a capacity check for that group.
    """
    overrides = {} if overrides is None else deepcopy(overrides)
    rows = skills["rows"]
    keys = [r["task_number"] + "." + r["subgoal_id"] for r in rows]
    _require(all(_id(r.get("call_id")) for r in rows) and len({r["call_id"] for r in rows}) == len(rows),
             "Expected distinct historical calls")
    _require(isinstance(overrides, dict) and set(overrides) <= set(keys), "Unknown goal override")
    changes = {}
    fields = {"target", "parameters", "tool", "group"}
    for key, patch in overrides.items():
        _require(isinstance(patch, dict) and set(patch) <= fields | {"by_call"}
                 and isinstance(patch.get("parameters", {}), dict), "Unsupported goal change")
        by_call = patch.pop("by_call", {})
        known = {row["call_id"] for k, row in zip(keys, rows) if k == key}
        _require(isinstance(by_call, dict) and set(by_call) <= known, "Unknown call for this goal")
        for cid, part in by_call.items():
            _require(isinstance(part, dict) and set(part) <= fields - {"group"}
                     and isinstance(part.get("parameters", {}), dict), "Invalid per-call change")
            combined = {**patch, **part}
            if "parameters" in part:
                combined["parameters"] = {**patch.get("parameters", {}), **part["parameters"]}
            changes[cid] = combined
    results = []
    for key, row in zip(keys, rows):
        _require(row.get("execution_authorized") is False, "Expected offline skill previews")
        change = changes.get(row["call_id"], overrides.get(key, {}))
        skill = row["skill"]
        target = change.get("target", row["target"])
        params = deepcopy({**row["parameters"], **change.get("parameters", {})})
        tool = change.get("tool", _ANALOGUES.get(skill, (None,))[0])
        _require(_id(target) and ("tool" not in change or _id(tool)), "Invalid goal or tool")
        status, reason = _candidate(skill, target, params, tool, skills["catalog"], whole_body)
        result = dict(key=key, call_id=row["call_id"], skill=skill, tool=tool,
                      status=status, reason=reason, execution_authorized=False)
        if skill == "place_water":
            _require(set(change) <= {"group", "tool"}, "Use a group for the item placement goal")
            group = change.get("group", dict(nouns=["water bottle"], count=keys.count(key),
                                              destination=params["region"]))
            _require(isinstance(group, dict) and set(group) == {"nouns", "count", "destination"},
                     "Expected nouns, count and destination")
            # Validate the goal even when no inventory is available.
            check = review_group(source if source is not None else {"objects": {}}, **group)
            result.update(group=group, capacity=check if source is not None else None)
        else:
            _require("group" not in change, "Group unsupported for this action")
            result.update(target=target, parameters=params)
            if status != "incompatible":
                result["queries"] = _queries(skill, target, params)
        results.append(result)
    cups = {r["target"] for r in results if r["key"].startswith("04.")
            and r["skill"] in ("retrieve_cup", "tilt_empty")}
    _require(len(cups) <= 1, "Retrieved and demonstrated cup must match")
    return dict(rows=results, counts=dict(Counter(r["status"] for r in results)),
                host_catalog_checked=whole_body is not None, execution_authorized=False,
                physical_result_verified=False, sent=False)
