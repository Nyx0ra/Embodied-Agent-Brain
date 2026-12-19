"""Read-only Brain queries for TopAgent's external ToolRegistry.

An observation is one inventory, never an accumulated world. The host supplies
correlation, the observer owns acquisition and freshness. No action transport.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import Fact, SceneMemory
from .preplan_clarification import _observation_targets


@dataclass(frozen=True)
class _Object:
    object_id: str
    label: str
    evidence_refs: tuple[str, ...]
    bbox_center: tuple = ()
    bbox_extent: tuple = ()


@dataclass(frozen=True)
class _Inventory:
    observation_id: str
    map_version: str
    objects: tuple[_Object, ...]
    source_kind: str
    region_id: str
    schema_version: str = "topagent.inventory.v1"
    identity_scope: str = "observation"
    coordinate_frame: str = "unspecified"
    length_unit: str = "m"

    def model_dump(self, *, mode, exclude):
        return {k: v for k, v in vars(self).items() if k not in exclude}


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing observation identity or attribute")
    return value


def _value(value):
    if type(value) is bool:
        return str(value).lower()
    if type(value) is int:
        return str(value)
    return _text(value)


def _memory(obs, ctx, fields):
    data = obs["data"]
    version = ctx.scene_version
    if (type(version) is not int or version < 0 or type(obs["scene_version"]) is not int
            or obs["scene_version"] != version or data.get("synthetic") is not False
            or data.get("simulated") or type(data["scene_version"]) is not int
            or data["scene_version"] != version or data["run_id"] != ctx.run_id
            or data["task_id"] != ctx.task_id or data["observation_call_id"] != obs["after_call"]
            or data["after_call_id"] != obs["target_call_id"]):
        raise ValueError("Foreign, synthetic or stale observation")
    ref = _text(obs["observation_id"])
    evidence = (ref, _text(data["evidence_ref"]))
    source = _text(data["source_kind"])
    if source in {"synthetic", "simulated", "manual_reference"}:
        raise ValueError("Not an external inventory")
    objects, facts = [], []
    for oid, item in data["objects"].items():
        label = _text(item.get("noun", item.get("label")))
        if (item.get("id", oid) != oid or item.get("object_id", oid) != oid
                or item.get("label", label) != label or item.get("synthetic")
                or item.get("simulated") or item.get("source_kind") in
                {"synthetic", "simulated", "manual_reference"}):
            raise ValueError("Invalid object identity or evidence")
        objects.append(_Object(_text(oid), label, evidence))
        # Detector output with no child detections is not proof of emptiness.
        if "contents" in item:
            children = item["contents"]
            if not isinstance(children, list) or (
                    "has_items" in item and item["has_items"] is not bool(children)):
                raise ValueError("Contradictory contents")
        if ((item.get("has_items") is False and any(
                other.get("inside") == oid for other in data["objects"].values()))
                or (item.get("free") is True and any(
                    other.get("on") == oid for other in data["objects"].values()))):
            raise ValueError("Occupancy contradicts an observed relation")
        for key, spec in fields.items():
            value = item.get(key)
            if value is None:
                continue
            if type(value) is not {"string": str, "boolean": bool, "integer": int}[spec["type"]]:
                raise ValueError("Wrong attribute type")
            facts.append(Fact(str(len(facts)), oid, key, _value(value), evidence))
    snapshot = _Inventory(ref, f"{ctx.run_id}:{version}", tuple(objects), source,
                          _text(data["source_id"]))
    return SceneMemory(snapshot, (), tuple(facts))


def query_inventory(args, ctx, fields):
    """Return a decision scoped to the latest inventory. Unknowns are never bound."""
    obs = next((o for o in reversed(ctx.observations)
                if o["subject"] == "world" or "objects" in o["data"]), None)
    if not obs:
        raise ValueError("Observe before querying")
    memory = _memory(obs, ctx, fields)
    snapshot = memory.snapshot
    task = dict(target_label=args["target_label"],
                attributes={k: _value(v) for k, v in args.get("attributes", {}).items()})
    choice = ctx.clarification
    excluded = set(ctx.exclusions)
    if choice:
        if (choice["observation_id"] != snapshot.observation_id or choice["query"] != args
                or choice["run_id"] != ctx.run_id or choice["task_id"] != ctx.task_id
                or choice["scene_version"] != ctx.scene_version):
            raise ValueError("Stale clarification")
        excluded.update(choice.get("excluded", ()))
        if "target_id" in choice:
            target = choice["target_id"]
            if target not in choice["candidate_ids"] or memory.objects[target].label != task["target_label"]:
                raise ValueError("Foreign choice")
            task["target_id"] = target
    result = memory.query_context(task, snapshot.region_id, 2_000_000)
    selected = result.selected_object_id
    status = result.status
    if status == "ready" and (selected in excluded or
                              (choice and selected not in choice["candidate_ids"])):
        status = "excluded_by_issuer"
    ready = (status == "ready" and not result.needs_followup
             and result.candidate_ids == (selected,) and selected in memory.objects)
    targets = _observation_targets(memory, task, result)
    if targets:
        followup = "inspect_attributes"
    elif status in ("target_missing", "attribute_mismatch"):
        followup = "search_again"
    elif status == "ambiguous":
        followup = "clarify_choice"
    else:
        followup = None if ready else "review"
    return dict(status=status, candidate_ids=list(result.candidate_ids),
                selected_object_id=selected if ready else None, needs_followup=not ready,
                observation_id=snapshot.observation_id, scene_version=ctx.scene_version,
                evidence_ref=obs["data"]["evidence_ref"], source_kind=snapshot.source_kind,
                source_id=snapshot.region_id, execution_authorized=False, followup=followup,
                targets=[asdict(t) for t in targets], query=args)


def binding_specs():
    """Register both specs alongside the host's observation and action providers."""
    from agent_v1.object_binding import PARAMETERS
    from agent_v1.tools import SkillSpec, validate

    def handler(args, ctx):
        validate(args, PARAMETERS)
        data = query_inventory(args, ctx, PARAMETERS["properties"]["attributes"]["properties"])
        preview = ctx.skill == "inspect_binding"
        if preview:
            data["selected_object_id"] = None
        if ctx.emit:
            ctx.emit("brain_query", **data)
        return dict(status="ok" if preview or not data["needs_followup"] else "rejected", data=data)

    # TopAgent treats ordinary missing evidence on bind_object as a global pause.
    # Discovery keeps the missing goal local and never grants an action binding.
    return tuple(SkillSpec(name, description, PARAMETERS, handler, role="query",
                           meta={"provider": "external", "discovery": True})
                 for name, description in (
                     ("inspect_binding", "Check candidates first. On missing evidence observe again "
                      "or defer just this goal. This query does not bind."),
                     ("bind_object", "Recheck on the latest observation after inspect_binding "
                      "returns ready or requires issuer choice. Never supply an ID.")))
