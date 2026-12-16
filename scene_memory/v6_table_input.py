"""Map independently scoped table observations to the offline task 02 host.

The observation owner registers four physical cup IDs, table identities and
one comparison direction. A span is an independently verified observation
of the *entire* interval, including temporary movement and restoration.
Two matching endpoint inventories never constitute such a span.
"""
from .action_evidence import _id
from .desk_placement import _number, _vector
from .v6_host_provider import _pending, _send
from .v6_log import digest


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _registry(tables):
    _require(isinstance(tables, dict) and all(_id(tables.get(k)) for k in
             ("map_version", "viewpoint_id", "clock_id")), "invalid table registry")
    colors = {}
    for role in ("long", "demo"):
        table = tables.get(role)
        _require(isinstance(table, dict) and _id(table.get("id")), "missing table identity")
        ids = table.get("cup_ids")
        _require(isinstance(ids, dict) and ids.keys() == {"blue", "white"}
                 and all(map(_id, ids.values())), "invalid cup registry")
        colors.update({uid: color for color, uid in ids.items()})
    _require(len(colors) == 4 and tables["long"]["id"] != tables["demo"]["id"], "shared table or cup")
    return colors


def _inventory(view, role, tables):
    record = view.get(role)
    if record is None:
        return None
    _require(isinstance(record, dict) and record.get("frame_ref") == view["frame_id"]
             and record.get("table_id") == tables[role]["id"]
             and record.get("viewpoint_id") == tables["viewpoint_id"]
             and _id(record.get("source_ref")), "foreign table or viewpoint")
    if record.get("complete") is not True or record.get("verified") is not True:
        return None
    slots = record.get("slots")
    _require(isinstance(slots, list) and len(slots) == 3, "invalid table slots")
    order, ids = [], {}
    for cup in slots:
        if cup is None or cup == "blocked":
            order.append(cup)
            continue
        _require(isinstance(cup, dict), "invalid cup")
        if (cup.get("verified") is not True or cup.get("identity_method") not in
                ("physical_marker", "independent_review") or not _id(cup.get("identity_ref"))):
            return None
        color = cup.get("color")
        _require(color in ("blue", "white") and color not in ids
                 and cup.get("id") == tables[role]["cup_ids"][color], "unregistered or misplaced cup")
        ids[color] = cup["id"]
        order.append(color)
    return order, ids


def _movement(view, origin, colors, *, effect):
    """Return moved IDs and coverage. A witnessed change survives gaps elsewhere."""
    record = view.get("motion" if effect else "continuity")
    if record is None or not origin:
        return [], False
    _require(isinstance(record, dict) and all(k in record and record[k] == view[k] for k in
             ("run_id", "task_id", "call_id", "after_call", "clock_id", "frame_id"))
             and record.get("from_call") == origin["call_id"]
             and record.get("from_frame") == origin["frame_id"], "foreign coverage record")
    spans = record.get("spans")
    _require(isinstance(spans, list), "invalid coverage spans")
    seen, moved, end, complete = set(), [], origin["time_s"], True
    for span in spans:
        _require(isinstance(span, dict) and _id(span.get("source_ref"))
                 and span["source_ref"] not in seen and _vector(span.get("interval_s"), 2),
                 "invalid coverage source")
        seen.add(span["source_ref"])
        left, right = span["interval_s"]
        _require(end <= left < right <= view["time_s"], "overlapping or out-of-order intervals")
        complete &= left == end
        end = right
        if (span.get("continuous") is not True or span.get("independent_of_executor") is not True
                or span.get("verified") is not True):
            complete = False
            continue
        items = span.get("moved_ids")
        _require(isinstance(items, list) and all(_id(i) and i in colors for i in items),
                 "invalid movement identity")
        moved.extend(i for i in items if i not in moved)
    return moved, complete and end == view["time_s"]


def accept_table_view(port, view, *, tables):
    """Consume a scoped synthetic view. A missing interval yields no positive history.

    Slot order is in the registered viewing direction. None means observed
    empty only on an explicitly complete inventory. For each effect supply
    motion from the preview's input frame. For each clear-phase observation
    supply continuity from the layout-ready observation, not the busy frame.
    """
    packet = _pending(port, "02", view, "frame_id")
    req = packet["request"]
    config = port.run.state["guard_config"]
    colors = _registry(tables)
    registry = digest(tables)
    history = config.get("table_input", {})
    _require(history.get("registry", registry) == registry and view.get("map_version") == tables["map_version"]
             and view.get("clock_id") == tables["clock_id"] and _number(view.get("time_s"))
             and view["time_s"] >= 0 and view["time_s"] > history.get("last_s", -1),
             "changed registry or invalid timestamp")
    effect = req["kind"] == "verify_effect"
    layout = req["subgoal_id"] == "layout"
    facts = {}
    old = _inventory(view, "long", tables)
    demo = _inventory(view, "demo", tables)
    if old is not None:
        facts.update(reference_slots=old[0], long_ids=old[1], old_cups=list(old[1]))
        _require(layout or "blocked" not in old[0], "blocked old table")
    if demo is not None:
        facts.update(demo_slots=demo[0], demo_ids=demo[1])
    if old is not None and demo is not None:
        facts.update(viewpoint_id=tables["viewpoint_id"], distinct_tables=True, same_viewpoint=True)
    flags = view.get("conditions")
    if flags is not None:
        _require(isinstance(flags, dict) and flags.get("frame_ref") == view["frame_id"]
                 and _id(flags.get("source_ref")), "unbound table conditions")
        if flags.get("verified") is True:
            values = flags.get("values")
            _require(isinstance(values, dict) and values.keys() <= {
                "reach_clear", "demo_ready", "old_in_use", "storage_free", "sign_in_ready"}
                and all(type(v) is bool for v in values.values()), "unexpected table conditions")
            facts.update(values)
    here = {k: view[k] for k in ("call_id", "frame_id", "time_s")}
    if effect:
        origin = history.get("before")
        if origin:
            action = port.run.state["effect"]
            _require(action and action["call_id"] == req["after_call"], "unexpected effect")
            preview = next(e for e in reversed(port.run.state["log"]) if e["event"] == "request"
                           and e["request"]["call_id"] == action["call_id"])
            _require(preview["input_frame"] == origin["frame_id"], "unlinked action input")
        moved, complete = _movement(view, origin, colors, effect=True)
        if complete or moved:
            # Gaps forbid credit, but cannot erase an observed wrong cup.
            facts.update(moved_object_ids=moved, independent_of_executor=complete)
            if len(moved) == 1:
                facts["moved_cup" if layout else "stored_cup"] = colors[moved[0]]
    elif not layout:
        ready = history.get("ready")
        moved, complete = _movement(view, ready, colors, effect=False)
        changed = bool(set(moved).intersection(tables["demo"]["cup_ids"].values()))
        if changed or complete:
            facts.update(demo_unchanged=not changed, demo_unchanged_since=ready["call_id"])
        if complete:
            facts["independent_of_executor"] = True

    selected = {k: v for k, v in facts.items() if k in req["fields"]}
    receipt = _send(port, packet, view, view["frame_id"], selected)
    history = dict(history, registry=registry, last_s=view["time_s"])
    if not effect:
        history["before"] = here
        if layout and selected.get("demo_ready") is True and old and demo and old[0] == demo[0]:
            history["ready"] = here
    config["table_input"] = history
    return receipt
