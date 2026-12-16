"""Bind independent 04 process observations to the accepted V6 action and frames."""
from .action_evidence import _id
from .v6_alignment import _convert_interval
from .v6_log import _matches, _require
from .v6_retrieve_guard import _journal


_SKILLS = {"retrieve": "retrieve_cup", "demo": "tilt_empty"}
_SCOPE = ("task_id", "subgoal_id", "scene_version")
_EFFECTS = {
    "retrieve_cup": ("returned_same_cup", "other_unchanged"),
    "tilt_empty": ("correct_cup", "tilted", "returned", "other_unchanged"),
}


def requires(pending):
    return (pending.get("kind") == "verify_effect" and pending.get("subgoal_id") in _SKILLS
            and "used_cup_id" in pending.get("fields", ()))


def _execution(port, state, settings, pending, profile):
    from .v6_modules import _confirmed

    skill = _SKILLS[pending["subgoal_id"]]
    after = pending["after_call"]
    requests, views, passed = _journal(state)
    action = requests[after]
    request = action["request"]
    _require(_matches(request, kind="skill_preview", skill=skill, call_id=after,
                      task_id=pending["task_id"], subgoal_id=pending["subgoal_id"],
                      scene_version=pending["scene_version"] - 1, execution_authorized=False),
             "cup process does not correspond to the accepted execution preview")
    natives = [native for native, call in settings["native_calls"].items() if call == after]
    entry = settings["execution_feedback"][after]
    _require(len(natives) == 1 and entry["clock_id"] == profile["clock_id"],
             "cup process requires the original native call and clock")
    kinds = ["control_accepted", "grasp", "release", "skill_result", "receiver_accepted"]
    if skill == "retrieve_cup":
        kinds.append("arrived")
    rows = {kind: _confirmed(entry, kind) for kind in kinds}
    scope = dict(run_id=port.run_id, call_id=after, skill=skill, target=request["target"],
                 task_id=request["task_id"], scene_version=request["scene_version"],
                 subgoal_id=request["subgoal_id"])
    _require(all(_matches(row, **scope) for row in rows.values())
             and rows["skill_result"]["source_ref"] in settings.get("module_tool_refs", ()),
             "cup process execution rows are foreign or lack their native terminal record")
    return action, views, passed, natives[0], rows


def _anchors(settings, profile, action, views, passed):
    request = action["request"]
    retrieve = request["skill"] == "retrieve_cup"
    binding = settings["cup_binding"]
    frames = binding["frames"]
    source = action["input_frame"]
    _require(frames and source == frames[-1] and binding["can_continue"] is True
             and binding["phase"] == ("small" if retrieve else "demo")
             and binding["scene_version"] == request["scene_version"], "missing current cup input binding")
    registry = profile["tables"]["cup_ids"]
    color, other = request["target"], binding["protected"]
    target, protected = registry[color], registry[other]
    _require(target != protected, "cup process target and protected instance overlap")
    baseline = frames[0]
    if not retrieve:
        baseline = next(row["frame_id"] for req, row in reversed(views)
                        if req["subgoal_id"] == "retrieve" and req["kind"] == "verify_effect"
                        and (req["after_call"], req["call_id"], row["frame_id"]) in passed)
    source_facts = next(row["observed"] for _, row in views if row["frame_id"] == source)
    home_facts = next(row["observed"] for _, row in views if row["frame_id"] == baseline)
    target_key = "small_ids" if retrieve else "home_ids"
    _require(source_facts[target_key][color] == target and source_facts["cup_empty"] is True
             and home_facts["home_ids"][other] == protected
             and (retrieve or (source_facts["bowl_ready"] is True and source_facts["home_ids"][other] == protected
                              and home_facts["home_ids"][color] == target)),
             "cup process identities lack accepted observations")
    return source, baseline, target, protected


def _reserve(settings, view, process):
    refs = {r["source_ref"] for entry in settings["execution_feedback"].values() for r in entry["records"]}
    view_refs = {view[k] for k in ("source_ref", "frame_id", "depth_ref", "camera_ref", "registration_ref") if k in view}
    for key in ("action_identity", "contents"):
        if key in view:
            view_refs.add(view[key]["source_ref"])
    for cup in view["cups"]:
        view_refs.update(cup[k] for k in ("identity_ref", "anchor_ref") if k in cup)
    for key in ("module_tool_refs", "sensor_refs"):
        refs.update(settings.get(key, ()))
    frames = set(settings["cup_binding"]["frames"]) | {view["frame_id"]}
    for old in settings.get("process_evidence", {}).values():
        _require(not view_refs.intersection(old.get("source_refs", ()))
                 and not view_refs.intersection(old.get("frame_refs", ())),
                 "cup effect view reuses independent process evidence")
        refs.update(old.get("source_refs", ()))
        frames.update(old.get("frame_refs", ()))
    refs.update(view_refs)
    for row in process:
        ref = row["source_ref"]
        _require(_id(ref) and ref not in refs and ref not in frames,
                 "cup process reuses observation or execution provenance")
        refs.add(ref)
    return frames | refs


def _interval(row, profile, *, inner=False):
    return _convert_interval(row["interval_s"], source_clock_id=row["clock_id"],
                             clock_id=profile["clock_id"], alignment=profile.get("alignment"),
                             source_ref=row["source_ref"], inner=inner)


def _events(skill, home, small, bowl):
    if skill == "retrieve_cup":
        return (
            ("grasped", "grasp", "arrived", dict(table_id=small, support="gripper", grip="stable")),
            ("in_transit", "grasp", "release", dict(support="gripper", base_motion="walking", continuous=True)),
            ("settled", "arrived", "release", dict(table_id=home, support="gripper", base_motion="stationary")),
            ("released", "release", "skill_result", dict(table_id=home, support="table", grip="clear", stable=True)),
        )
    return (
        ("grasped", "grasp", "release", dict(table_id=home, support="gripper", grip="stable", axis="upright")),
        ("tilted", "grasp", "release", dict(table_id=home, support="gripper", axis="toward_receiver",
                                           receiver_id=bowl)),
        ("upright", "grasp", "release", dict(table_id=home, support="gripper", axis="upright")),
        ("released", "release", "skill_result", dict(table_id=home, support="table", grip="clear",
                                                    stable=True, axis="upright")),
    )


def _observations(events, expected, rows, reserved, profile, scope, source):
    previous, spans = float("-inf"), []
    for event, (kind, after, before, measurement) in zip(events, expected, strict=True):
        frame = event["frame_ref"]
        _require(_id(frame) and frame not in reserved and _matches(event, **scope, kind=kind, identity_verified=True)
                 and _matches(event.get("observed"), **measurement),
                 "unverified, reused or conflicting cup process evidence: " + kind)
        if kind == "grasped":
            _require(event.get("input_frame_ref") == source, "grasp lacks its accepted before frame")
        span = _interval(event, profile)
        lower = max(previous, rows[after]["interval_s"][1])
        _require(lower < span[0] <= span[1] < rows[before]["interval_s"][0],
                 "cup process evidence is reversed, overlapping or outside the action: " + kind)
        if kind == "in_transit":
            arrived = rows["arrived"]["interval_s"]
            guaranteed = _interval(event, profile, inner=True)
            _require(guaranteed[0] < arrived[0] <= arrived[1] <= guaranteed[1],
                     "cup holding interval does not cover the measured arrival")
        previous = span[1]
        reserved.add(frame)
        spans.append(dict(kind=kind, source_ref=event["source_ref"], frame_ref=frame, interval_s=span,
                          source_clock_id=event["clock_id"], source_interval_s=list(event["interval_s"]),
                          observed=measurement))
    return spans


def prepare(port, pending, view, process, profile):
    """Derive observed effect fields without modifying the inputs or the checkpoint.

    Process carries independent, source-addressed observation records in their
    original clock. Event frames describe gripper, support and object state.
    Protection is a separate continuous observation, anchored to the accepted
    home reference and the current terminal frame. Sources are distinct from
    router/feedback records. Neither a completed tool nor a final image alone
    provides these observations. No physical result is certified by this adapter.
    """
    try:
        state = port.run.state
        settings = state["guard_config"]
        after, frame = pending["after_call"], view["frame_id"]
        binding_scope = {k: pending[k] for k in _SCOPE}
        _require(port.run.task == "04" and pending == state["pending"] and requires(pending)
                 and _matches(view, **binding_scope, run_id=port.run_id, call_id=pending["call_id"],
                              after_call=after, verified=True, usable=True, method="independent_observation")
                 and _id(frame) and _id(view["source_ref"]), "missing or foreign cup effect observation")
        action, views, passed, native, rows = _execution(port, state, settings, pending, profile)
        source, baseline, item, protected = _anchors(settings, profile, action, views, passed)
        source_time, baseline_time = (settings["cup_frame_intervals"][ref] for ref in (source, baseline))
        skill = action["request"]["skill"]
        items = [cup["id"] for cup in view["cups"]]
        tables = profile["tables"]
        home, small = (tables[role]["table_id"] for role in ("home", "small"))
        _require(len(items) == 2 and set(items) == {item, protected} and view["table_id"] == home,
                 "cup effect frame lacks the bound target and protected instances on the home table")
        scope = dict(binding_scope, run_id=port.run_id, call_id=after, native_call_id=native,
                     terminal_source_ref=rows["skill_result"]["source_ref"],
                     verified=True, independent_of_executor=True)
        _require(_matches(process, **scope, frame_ref=frame) and isinstance(process["events"], list),
                 "missing or unlinked independent cup process envelope")
        events, protection = process["events"], process["protection"]
        records = [*events, protection]
        bowl_id = None
        if skill == "tilt_empty":
            bowl = process["receiver"]
            bowl_id = bowl["item_id"]
            _require(_id(bowl_id) and bowl_id not in {item, protected}
                     and _matches(bowl, **scope, frame_ref=source, table_id=home, kind="pink_bowl",
                                  identity_verified=True, visible=True), "unverified tilt receiver on the accepted input frame")
            bowl_time = _interval(bowl, profile)
            _require(bowl_time == source_time, "tilt receiver time differs from the accepted input exposure")
            records.append(bowl)
        expected = _events(skill, home, small, bowl_id)
        _require(len(events) == len(expected), "incomplete or extra cup process events")
        reserved = _reserve(settings, view, records)
        spans = _observations(events, expected, rows, reserved, profile, dict(scope, item_id=item), source)
        terminal = _interval(view, profile)
        _require(terminal[0] > rows["receiver_accepted"]["interval_s"][1],
                 "terminal cup observation predates accepted control handoff")
        _require(_matches(protection, **scope, item_id=protected, table_id=home, from_frame_ref=baseline,
                          to_frame_ref=frame, continuous=True, visible=True, motion_detected=False,
                          identity_verified=True), "protected cup was moved or lacks independent continuous observation")
        covered = _interval(protection, profile, inner=True)
        _require(covered[0] <= baseline_time[0] and terminal[1] <= covered[1],
                 "protected cup coverage does not span the accepted baseline and terminal frame")
        if "action_identity" in view:
            _require(_matches(view["action_identity"], call_id=after, id=item, verified=True),
                     "effect record attributes the action to a different cup")
        facts = view.get("independent", {})
        _require(isinstance(facts, dict) and facts.keys() <= set(_EFFECTS[skill])
                 and all(value is True for value in facts.values()), "effect view conflicts with the cup process")
        prepared = dict(view, independent=dict.fromkeys(_EFFECTS[skill], True),
                        action_identity=dict(call_id=after, id=item, verified=True,
                                             source_ref=events[0]["source_ref"]))
        diagnostic = dict(skill=skill, action_id=after, native_call_id=native, item_id=item,
                          protected_item_id=protected, receiver_id=bowl_id, source_frame_ref=source,
                          protected_from_frame_ref=baseline, terminal_frame_ref=frame, events=spans,
                          terminal_source_ref=scope["terminal_source_ref"],
                          protected_source_ref=protection["source_ref"],
                          protected_interval_s=covered, source_refs=[r["source_ref"] for r in records],
                          frame_refs=[event["frame_ref"] for event in events], clock_id=profile["clock_id"])
        return prepared, diagnostic
    except (AttributeError, IndexError, KeyError, OverflowError, StopIteration, TypeError) as exc:
        raise ValueError("missing or malformed independent cup process evidence") from exc
