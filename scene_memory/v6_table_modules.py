"""Bind the task 02 module inputs to the owner's table registry and clock."""
from .desk_placement import _number, _vector
from .v6_log import _require, digest
from .v6_table_input import _registry


def configure(profile):
    """The two table inventories and their interval evidence use one clock."""
    tables = profile.get("tables")
    _registry(tables)
    _require(tables["clock_id"] == profile.get("clock_id"), "table registry clock differs from owner clock")


def bind_item(settings, profile, scope, arguments):
    """Bind the journal's item to the instance on the preview's table."""
    tables = profile["tables"]
    _require(settings.get("table_input", {}).get("registry") == digest(tables),
             "missing accepted table registry for native action")
    role = {("layout", "move_slot"): "demo", ("clear", "store_old_cup"): "long"}.get(
        (scope["subgoal_id"], scope["skill"]))
    prefix, _, color = scope["target"].partition(".")
    _require(role is not None and prefix == ("brown" if role == "demo" else "long")
             and color in tables[role]["cup_ids"] and isinstance(arguments, dict)
             and arguments.get("item_id") == tables[role]["cup_ids"][color],
             "native cup action does not match the registered preview instance")


def prepare(port, incoming, profile):
    """Supply the fixed registry and validate the endpoint for continuous coverage."""
    tables = profile["tables"]
    view = incoming.get("view")
    _require("config" not in incoming and isinstance(view, dict) and "tables" not in view,
             "expected a table observation with the owner's fixed registry")
    _require(view.get("method") == "independent_observation" and view.get("verified") is True,
             "expected independently verified table observation")
    settings = port.run.state["guard_config"]
    reserved = set(settings.get("module_tool_refs", ())) | set(settings.get("sensor_refs", ()))
    reserved.update(r["source_ref"] for e in settings.get("execution_feedback", {}).values()
                    for r in e["records"])
    interval, time = view.get("interval_s"), view.get("time_s")
    _require(view.get("clock_id") == tables["clock_id"] == profile["clock_id"]
             and _vector(interval, 2) and _number(time) and 0 <= interval[0] <= interval[1] == time,
             "table view timestamp must equal the registered-clock observation endpoint")
    for key in ("motion", "continuity"):
        coverage = view.get(key)
        if coverage is None:
            continue
        _require(isinstance(coverage, dict) and coverage.get("clock_id") == tables["clock_id"],
                 "table coverage requires the registered clock")
        spans = coverage.get("spans")
        _require(isinstance(spans, list) and all(isinstance(span, dict)
                 and span.get("clock_id", tables["clock_id"]) == tables["clock_id"] for span in spans),
                 "table coverage span uses a foreign clock")
        _require(all(span.get("source_ref") not in reserved for span in spans),
                 "table coverage reuses a snapshot or execution record")
        settings.setdefault("table_span_refs", []).extend(span["source_ref"] for span in spans)
    incoming["config"] = tables
