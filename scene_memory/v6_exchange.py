"""Run-scoped JSON boundary for the five offline 619 TaskRun plans.

Only the public request and its per-call reply schema go to the provider.
The checkpoint stays with the owner of the session.
"""
from copy import deepcopy
import json
import math
import re
from uuid import uuid4

from .action_evidence import _id
from .desk_placement import _configured, _number
from .v6_joint import EvidenceTaskRun, REVISION, provider_request
from .v6_log import digest, MISSING_WATER_REGION, OLD_TABLE_BUSY
from .v6_placement_config import build_placement_config


PROTOCOL = "619-v6-offline/1"
_SCHEMA = "https://json-schema.org/draft/2020-12/schema"
_ID = {"type": "string", "pattern": r"^\S(?:[\s\S]*\S)?$"}
_BOOL = {"type": "boolean"}
_COUNT = {"type": "integer", "minimum": 0}
_NUMBER = {"type": "number"}
_SIZE = {"type": "number", "minimum": 0}
_COLOR = {"enum": ["blue", "white"]}


def _nullable(spec):
    return {"anyOf": [spec, {"type": "null"}]}


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _array(items, length=None):
    result = {"type": "array", "items": items}
    if length is not None:
        result.update(minItems=length, maxItems=length)
    return result


def _fields():
    types = {}

    def register(names, spec):
        for name in names.split():
            types[name] = spec

    register("""aisle_clear center_clear faces_screen free_chair last_blocks_water water_available
        water_space_free seat_stable water_stable demo_ready distinct_tables reach_clear same_viewpoint
        demo_unchanged independent_of_executor old_in_use sign_in_ready storage_free
        all_other_unchanged bowl_retained box_bound box_empty box_on_mat contents_visible
        control_accepted desk_clear drawer_open mat_fits mat_free pedal_outside_landing
        returned_and_settled workspace_clear zone_visible box_off_table held_with_both_hands inside_mat
        pedal_clear released stable stable_before_release withdrawn bin_available carton_unique
        large_box_distinct pedal_reachable stance_stable turn_clear carton_in_bin carton_intact
        large_box_kept lid_closed pedal_released bowl_bound bowl_inside bowl_stable drawer_space
        hands_clear drawer_closed audience_ready bowl_ready cup_empty other_unchanged correct_cup
        returned tilted carry_allowed returned_same_cup shelf_free right_shelf white_bound blue_bound cable_in_zone
        fresh_after_settle full_zone_visible receiver_accepted returned_to_desk settled_at_desk
        white_unchanged blue_centered grip_space orientation_ok protected_stationary""", _BOOL)
    register("""water_region water_placed_region viewpoint_id demo_unchanged_since bin_id box_id
        equipment_reference mat_id previously_occluded_by zone_id carton_id empty_cup_id
        protected_cup_id used_cup_id original_id box_call_id current_id frame_id center""", _ID)
    register("seated waters", _COUNT)
    register("moved_cup stored_cup used_cup", _COLOR)
    register("old_cups home_cups long_cups small_cups", _array(_COLOR))
    register("demo_slots reference_slots", _array({"enum": ["white", "blue", None, "blocked"]}, 3))
    register("demo_ids long_ids home_ids small_ids", _object({c: _nullable(_ID) for c in _COLOR["enum"]}))
    register("equipment_ids phases moved_object_ids", _array(_ID))
    register("equipment_unchanged", {"type": "object", "propertyNames": _ID,
                                    "additionalProperties": _nullable(_BOOL)})
    register("unit", {"const": "m"})
    register("angle_unit", {"const": "rad"})
    register("clearance_m clearance_error_m", _SIZE)
    cup = dict(id=_ID, color=_COLOR, frame_id=_ID, unit=types["unit"], angle_unit=types["angle_unit"],
               xy_m=_array(_NUMBER, 2), yaw_rad=_NUMBER, xy_error_m=_SIZE, yaw_error_rad=_SIZE,
               clearance_m=_SIZE, clearance_error_m=_SIZE, confirmed=_BOOL, occluded=_BOOL,
               moved_during_action=_BOOL, stable=_BOOL, gripper_clear=_BOOL)
    register("cups", _array(_object({k: _nullable(v) for k, v in cup.items()})))
    return {key: _nullable(value) for key, value in types.items()}


_FACTS = _fields()


def _envelope(run_id, payload):
    return deepcopy({"$schema": _SCHEMA, **_object(
        dict(protocol={"const": PROTOCOL}, run_id={"const": run_id}, reply=payload),
        ("protocol", "run_id", "reply"))})


def _reply_schema(run_id, pending):
    fields = {k: {"const": pending[k]} for k in ("task_id", "subgoal_id", "call_id", "scene_version")}
    required = list(fields)
    if pending["kind"] == "skill_preview":
        # No default success, even when only the status was supplied.
        fields.update(status={"enum": ["completed", "failed", "unknown", None]},
                      returned=_nullable(_BOOL), stopped=_nullable(_BOOL))
    else:
        requested = provider_request(pending)["fields"]
        fields.update(after_call={"const": pending["after_call"]}, session={"const": "synthetic"},
                      frame_id=_ID, frame_seq=_COUNT, usable=_BOOL,
                      facts=_object({k: _FACTS[k] for k in requested}))
        required = list(fields)
    return _envelope(run_id, _object(fields, required))


def _check(spec, value, path="message"):
    """Check the subset emitted here, with exact JSON scalar types and finite numbers."""
    if "anyOf" in spec:  # nullable fields
        if value is not None:
            _check(spec["anyOf"][0], value, path)
        return
    if "const" in spec or "enum" in spec:
        allowed = spec["enum"] if "enum" in spec else [spec["const"]]
        if not any(type(value) is type(v) and value == v for v in allowed):
            raise ValueError(path + ": unexpected value")
        return
    kind = spec["type"]
    if kind == "object" and type(value) is dict:
        props = spec.get("properties", {})
        for key in spec.get("required", ()):
            if key not in value:
                raise ValueError(path + "." + key + ": missing")
        for key, item in value.items():
            if not _id(key):
                raise ValueError(path + ": invalid key")
            item_spec = props.get(key, spec["additionalProperties"])
            if item_spec is False:
                raise ValueError(path + "." + key + ": unsolicited field")
            _check(item_spec, item, path + "." + key)
        return
    if kind == "array" and type(value) is list:
        if "minItems" in spec and len(value) != spec["minItems"]:
            raise ValueError(path + ": wrong length")
        for i, item in enumerate(value):
            _check(spec["items"], item, f"{path}[{i}]")
        return
    if kind == "boolean" and type(value) is bool:
        return
    if kind == "string" and isinstance(value, str) and re.fullmatch(spec["pattern"], value):
        return
    if kind in ("integer", "number") and (type(value) is int or (kind == "number" and type(value) is float)):
        if _number(value) and value >= spec.get("minimum", -math.inf):
            return
    raise ValueError(path + ": expected " + kind)


def loads(text):
    """Parse wire JSON before duplicate names or nonfinite numbers can be lost."""
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate JSON key")
        return data

    data = json.loads(text, object_pairs_hook=unique)
    digest(data)
    return data


class V6Exchange:
    """One owner per run. No provider calls, credentials or execution privileges."""

    def __init__(self, run, *, run_id=None):
        self.run_id = uuid4().hex if run_id is None else run_id
        if not _id(self.run_id) or not isinstance(run, EvidenceTaskRun):
            raise ValueError("expected a guarded run and a nonempty run_id")
        if not _id(run.plan.get("task_id")) or run.plan["task_id"] != run.state["task_id"]:
            raise ValueError("invalid task identity")
        people = run.plan["contract"].get("people")
        if run.task == "01" and (type(people) is not int or people != 3):
            raise ValueError("expected the 619 three-person task")
        config = run.state["guard_config"]["placement_policy"]
        if config is not None:
            white = config.get("white_start") if isinstance(config, dict) else None
            if (run.task != "05" or not isinstance(white, dict) or not _id(white.get("id"))
                    or not _id(white.get("frame_ref")) or not _configured(config, white["frame_ref"], white["id"])):
                raise ValueError("invalid task 05 placement configuration")
        self.run = run

    def _control(self):
        s = self.run.state
        terminal = s["terminal"]
        if not terminal or terminal["kind"] != "paused":
            return None
        fields = {k: {"const": s[k]} for k in ("task_id", "frame_id", "after_call")}
        if self.run.task == "01" and terminal["reason"] == MISSING_WATER_REGION:
            fields.update(kind={"const": "clarify_water"}, region=_ID)
        elif self.run.task == "02" and terminal["reason"] == OLD_TABLE_BUSY:
            if s["log"][-3].get("request", {}).get("attempt") != 1:
                return None
            fields.update(kind={"const": "recheck_old_table"})
        else:
            return None
        return _envelope(self.run_id, _object(fields, fields))

    def next(self):
        decision = self.run.next()
        pending = self.run.state["pending"]
        if pending:
            request = provider_request(decision)
            schema = _reply_schema(self.run_id, pending)
        else:
            request = decision
            schema = self._control()
        return dict(protocol=PROTOCOL, run_id=self.run_id, request=request, reply_schema=schema)

    def accept(self, message, *, initial_reference=None):
        """Optionally bind a separately supplied white measurement to this shelf view."""
        pending = self.run.state["pending"]
        schema = _reply_schema(self.run_id, pending) if pending else self._control()
        if schema is None:
            raise ValueError("no pending request or resumable pause")
        _check(schema, message)
        reply = dict(message["reply"])
        config = None
        if initial_reference is not None:
            state = self.run.state
            if (self.run.task != "05" or not pending or pending["kind"] != "observe"
                    or pending["subgoal_id"] != "shelf" or state["guard_config"]["placement_policy"] is not None
                    or any(reply["facts"].get(key) is not True for key in ("bowl_bound", "shelf_free"))
                    or reply["frame_id"] in state["seen"] or reply["frame_seq"] <= state["frame_seq"]
                    or not isinstance(initial_reference, dict)
                    or set(initial_reference) != {"white", "calibration", "target"}):
                raise ValueError("expected a fresh unbound 05 shelf view and separate reference inputs")
            config = build_placement_config(dict(reply, run_id=self.run_id), **initial_reference)
            if config["status"] != "ready":
                raise ValueError("initial reference " + config["status"] + ": "
                                 + ", ".join(config["conflicts"] + config["missing"]))
        if pending:
            self.run.accept(reply)
            if config is not None:
                state["guard_config"].update(placement_policy=config["placement_policy"],
                                             placement_diagnostics=config["diagnostics"])
        elif reply.pop("kind") == "clarify_water":
            self.run.clarify_water(**reply)
        else:
            self.run.recheck_old_table(**reply)

    def checkpoint(self):
        content = dict(protocol=PROTOCOL, run_id=self.run_id, revision=REVISION, snapshot=self.run.snapshot())
        return dict(content, sha256=digest(content))

    @classmethod
    def resume(cls, plan, checkpoint, *, run_id, latest_sha256):
        content = dict(checkpoint)
        if (content.pop("sha256", None) != latest_sha256 or digest(content) != latest_sha256
                or content.get("run_id") != run_id or content.get("revision") != REVISION
                or content.get("protocol") != PROTOCOL):
            raise ValueError("foreign, changed or outdated checkpoint")
        return cls(EvidenceTaskRun.resume(plan, content["snapshot"]), run_id=run_id)
