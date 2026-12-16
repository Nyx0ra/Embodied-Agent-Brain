"""Bind task 05's independent carrying and landing observations to its original action."""

from .action_evidence import _id
from .v6_alignment import _convert_interval
from .v6_cleanup_input import _LANDING, _order
from .v6_desk import _EFFECTS
from .v6_feedback import _required, _review
from .v6_host_provider import _pending
from .v6_log import _matches, _require, digest
from .v6_navigation import _STATION
from .v6_stage_guard import _action_input


_HOLD = "continuous_two_hand_hold"
_PHASES = (*_LANDING, _HOLD)


def requires(pending):
    """Select the landing observation within task 05."""
    return _matches(pending, kind="verify_effect", subgoal_id="box")


def _action(port, pending, profile, view):
    from .v6_modules import _confirmed

    state = port.run.state
    settings = state["guard_config"]
    call = pending["after_call"]
    before, facts = _action_input(state, "box", "move_box", call)
    binding = settings.get("box_input")
    _require(_id(before) and all(facts.get(k) is True for k in ("box_bound", "contents_visible", "box_empty", "mat_free",
                                                              "control_accepted"))
             and all(_id(view.get(k)) for k in ("box_id", "mat_id"))
             and view["box_id"] != view["mat_id"]
             and _matches(binding, frame_id=before, box_id=view["box_id"], mat_id=view["mat_id"]),
             "landing does not match the box, mat and pre-action frame")
    native = [name for name, bound in settings.get("native_calls", {}).items() if bound == call]
    _require(len(native) == 1 and _id(native[0]), "missing unique original box tool call")
    entry = settings.get("execution_feedback", {}).get(call)
    required = _required("move_box")
    _require(isinstance(entry, dict) and entry.get("clock_id") == profile["clock_id"]
             and entry.get("navigation") == profile["mat"] and _review(entry, required)["status"] == "completed",
             "missing completed original box execution and handoff")
    feedback = {kind: _confirmed(entry, kind) for kind in required}
    scope = dict(run_id=port.run_id, task_id=pending["task_id"], call_id=call,
                 subgoal_id="box", skill="move_box", target="empty_box")
    arrival = feedback["arrived"]
    trace = settings.get("mat_trace")
    _require(all(_matches(r, **scope) for r in feedback.values())
             and _matches(arrival, **{k: profile["mat"][k] for k in _STATION})
             and _matches(trace, source_ref=arrival["source_ref"], station_id=arrival["station_id"])
             and _id(trace.get("navigation_call_id")), "unlinked original mat navigation")
    return before, native[0], feedback


def _records(process, binding, profile, used):
    _require(isinstance(process, dict) and process.keys() == {"events"}
             and isinstance(process["events"], list), "missing independent box process events")
    records = {}
    for item in process["events"]:
        _require(isinstance(item, dict), "malformed box process record")
        phase, ref = item.get("kind"), item.get("source_ref")
        _require(isinstance(phase, str) and phase in _PHASES and phase not in records
                 and _id(ref) and ref not in used
                 and _matches(item, **binding, method="independent_observation", verified=True),
                 "duplicate, foreign or unverified box process record")
        time_scope = dict(source_clock_id=item.get("clock_id"), clock_id=profile["clock_id"],
                          alignment=profile.get("alignment"), source_ref=ref)
        span = _convert_interval(item.get("interval_s"), **time_scope)
        records[phase] = dict(source_ref=ref, clock_id=item["clock_id"],
                              raw_interval_s=list(item["interval_s"]), interval_s=span)
        if phase == _HOLD:
            records[phase]["guaranteed_interval_s"] = _convert_interval(item["interval_s"], **time_scope, inner=True)
        used.add(ref)
    missing = [phase for phase in _PHASES if phase not in records]
    _require(not missing, "missing independent box process: " + ", ".join(missing))
    return records


def prepare(port, pending, view, process, profile):
    """Validate one landing packet without mutating the view, attachments or host state.

    Independent phases follow the 03 landing contract. The continuous hold
    covers lift through mat contact, while the stable interval ends before
    release. Arrival, release, skill terminal, both stops and handoff retain
    their separately measured action records.
    """
    _require(requires(pending) and pending == port.run.state["pending"], "unexpected box process")
    _pending(port, "05", view, "frame_id")
    before, native, feedback = _action(port, pending, profile, view)
    settings = port.run.state["guard_config"]
    facts = view.get("observed")
    fields = _EFFECTS["box"]
    _require(_matches(view, method="independent_observation", verified=True) and _id(view.get("source_ref"))
             and isinstance(facts, dict) and facts.keys() <= set(fields)
             and all(type(v) is bool for v in facts.values())
             and (facts.keys() == set(fields) or any(v is False for v in facts.values())),
             "missing independent final box and mat observation")
    image_ref = view["source_ref"]
    used = {ref for key in ("sensor_refs", "module_tool_refs", "return_refs") for ref in settings.get(key, ())}
    used.update(row["source_ref"] for entry in settings["execution_feedback"].values() for row in entry["records"])
    used.update(ref for item in settings.get("process_evidence", {}).values() for ref in item["source_refs"])
    _require(image_ref not in used, "box landing image reuses prior evidence")
    used.add(image_ref)
    exposure = _convert_interval(view.get("interval_s"), source_clock_id=view.get("clock_id"),
                                 clock_id=profile["clock_id"], alignment=profile.get("alignment"), source_ref=image_ref)
    expected = dict(run_id=port.run_id, task_id=pending["task_id"], action_id=pending["after_call"],
                    native_call_id=native, box_id=view["box_id"], mat_id=view["mat_id"], before=before,
                    after=view["frame_id"])
    records = _records(process, expected, profile, used)
    times = {kind: row["interval_s"] for kind, row in records.items()}
    action = {kind: row["interval_s"] for kind, row in feedback.items()}
    hold = records[_HOLD]["guaranteed_interval_s"]
    _require(_order(times, _LANDING) is True, "box landing phases reversed or overlapping")
    _require(settings["observed_until"] < action["control_accepted"][0]
             and action["control_accepted"][1] < times[_HOLD][0]
             and action["grasp"][1] < times["lift"][0] <= times["lift"][1] < action["arrived"][0]
             and action["arrived"][1] < times["contact"][0]
             and hold[0] <= times["lift"][0] and times["contact"][1] <= hold[1]
             and times[_HOLD][1] < times["release"][0],
             "box lift, two-hand coverage or mat contact is outside the supported carry window")
    _require(times["stable"][1] < action["release"][0] <= times["release"][0]
             and times["release"][1] <= action["release"][1] < times["withdraw"][0]
             and times["withdraw"][1] < action["skill_result"][0]
             and action["receiver_accepted"][1] < exposure[0],
             "box stability, release, withdrawal or final image is outside the matched execution window")
    diagnostics = dict(call_id=expected["action_id"], native_call_id=native,
                       observation_call_id=pending["call_id"], box_id=view["box_id"], mat_id=view["mat_id"],
                       before_frame_ref=before, frame_ref=view["frame_id"], observation_source_ref=image_ref,
                       clock_id=profile["clock_id"], exposure_s=exposure, end_s=exposure[1],
                       source_refs=[records[phase]["source_ref"] for phase in _PHASES], events=records,
                       feedback_refs={kind: row["source_ref"] for kind, row in feedback.items()},
                       raw_sha256=digest(process))
    return dict(view, observed=dict(facts)), diagnostics
