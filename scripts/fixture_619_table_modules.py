"""Source-scoped offline fixture for the task 02 swap, wait and storage chain."""
from scene_memory.v6_log import GOALS, OLD_TABLE_BUSY, digest
from scripts.fixture_619_modules import _action


_PAIR = ("blue", None, "white")
_DEMO = (("white", None, "blue"), (None, "white", "blue"), ("blue", "white", None), _PAIR)
_LONG = (_PAIR, (None, None, "white"), (None, None, None))


def profile():
    clock = "example_clock"
    tables = dict(map_version="fixture", clock_id=clock, viewpoint_id="screen-facing",
                  long=dict(id="long", cup_ids=dict(blue="L-B", white="L-W")),
                  demo=dict(id="brown", cup_ids=dict(blue="D-B", white="D-W")))
    return dict(session_id="fixture", robot_id="offline", clock_id=clock, tables=tables,
                tools={skill: "test." + skill for skills in GOALS["02"].values() for skill in skills})


def _number(call):
    return int(call.rsplit(".", 1)[1])


def _frame(seq):
    return f"fixture-02-frame-{seq:03d}"


def _interval(seq):
    time = 100 * seq
    return [time, time + .1]


def _inventory(role, table, direction, frame, slots):
    return dict(table_id=table["id"], frame_ref=frame, source_ref=f"{role}-{frame}", viewpoint_id=direction,
                complete=True, verified=True, slots=[
                    None if color is None else dict(color=color, id=table["cup_ids"][color], verified=True,
                                                    identity_method="physical_marker", identity_ref=f"{role}-{color}")
                    for color in slots])


def _coverage(view, seq, moved):
    record = {key: view[key] for key in ("run_id", "task_id", "call_id", "after_call", "clock_id", "frame_id")}
    span = dict(source_ref="coverage-" + view["frame_id"], interval_s=[_interval(seq)[1], view["time_s"]],
                continuous=True, independent_of_executor=True, verified=True, moved_ids=moved)
    return dict(record, from_call=f"{view['task_id']}.{seq:03d}", from_frame=_frame(seq), spans=[span])


def _view(state, tables):
    packet = state["packet"]
    req = packet["request"]
    seq = _number(req["call_id"])
    frame, interval = _frame(seq), _interval(seq)
    scope = {k: req[k] for k in ("task_id", "call_id", "after_call", "subgoal_id", "scene_version")}
    view = dict(scope, run_id=packet["run_id"], frame_id=frame, frame_seq=seq, session="synthetic", usable=True,
                method="independent_observation", verified=True, source_ref="table-view-" + frame,
                clock_id=tables["clock_id"], map_version=tables["map_version"], interval_s=interval, time_s=interval[1])
    effect = req["kind"] == "verify_effect"
    clearing = req["subgoal_id"] == "clear"
    verified = state["verified"]
    simulated = len(verified) + int(effect)
    old, demo = _LONG[max(0, simulated - 3)], _DEMO[min(3, simulated)]
    ready = _number(verified[2]) + 3 if clearing else None
    busy = clearing and seq == ready + 1
    flags = dict(reach_clear=True, demo_ready=demo == _PAIR, old_in_use=busy, storage_free=True,
                 sign_in_ready=not any(old))
    view["conditions"] = dict(frame_ref=frame, source_ref="conditions-" + frame, verified=True, values=flags)
    for role, slots in (("long", old), ("demo", demo)):
        view[role] = _inventory(role, tables[role], tables["viewpoint_id"], frame, slots)
    if effect:
        role = "long" if clearing else "demo"
        color = ("white", "blue", "white", "blue", "white")[simulated - 1]
        before = _number(req["after_call"]) - 1
        view["motion"] = _coverage(view, before, [tables[role]["cup_ids"][color]])
    elif clearing:
        prior_moves = [tables["long"]["cup_ids"][c] for c in ("blue", "white")[:simulated-3]]
        view["continuity"] = _coverage(view, ready, prior_moves)
    return view


def sample(state):
    """Construct the next scoped input for the fixed task 02 rehearsal."""
    packet = state["packet"]
    req = packet["request"]
    owner = profile()
    if req["kind"] == "skill_preview":
        inputs = _action(state, owner)
        role = "demo" if req["skill"] == "move_slot" else "long"
        color = req["target"].split(".", 1)[1]
        journal = inputs["tool_events"]
        arguments = journal["started"]["payload"]["arguments"]
        arguments["item_id"] = owner["tables"][role]["cup_ids"][color]
        journal["binding"]["arguments_sha256"] = digest(arguments)
        return inputs
    if req["kind"] == "paused" and req["reason"] == OLD_TABLE_BUSY:
        schema = packet["reply_schema"]["properties"]["reply"]["properties"]
        reply = {key: schema[key]["const"] for key in ("kind", "task_id", "after_call", "frame_id")}
        return dict(reply=dict(protocol=packet["protocol"], run_id=packet["run_id"], reply=reply))
    if req["kind"] not in ("observe", "verify_effect"):
        raise ValueError("unexpected task 02 fixture request: " + req["kind"])
    return dict(view=_view(state, owner["tables"]))
