"""Independent checks on the 619 task 05 V6 replay evidence."""

_PREREQUISITES = {
    "shelf": ("bowl_bound", "shelf_free"),
    "box": ("box_bound", "box_empty", "mat_free", "control_accepted"),
    "stage": ("blue_bound", "white_bound", "white_unchanged"),
}
_EFFECTS = {
    "shelf": ("right_shelf", "stable", "withdrawn"),
    "box": ("box_off_table", "released", "withdrawn", "stable", "inside_mat"),
    "stage": ("blue_centered", "orientation_ok", "grip_space", "white_unchanged"),
}
_EFFECT_DETAILS = {
    "shelf": "同次归架后观察报告了正确层位、稳定和撤手。",
    "box": "同次搬箱后观察报告了离桌、松手、撤手、稳定和落垫范围。",
    "stage": "同次摆杯后观察报告了蓝杯居中、朝向合适、抓取空间及原白杯状态。",
}
_ACTIONS = {
    "shelf": ("shelve_bowl", "bowl", {"layer": 2}),
    "box": ("move_box", "empty_box", {"destination": "mat"}),
    "stage": ("stage_blue", "blue", {"protected": "white"}),
}
_PRIOR = {"shelf": None, "box": "shelf", "stage": "box"}
_BOX_KEYS = {"center", "blue_bound", "white_bound", "workspace_clear"}


def _named(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _version(value):
    return type(value) is int and value >= 0


def _matches_action(request, goal):
    skill, target, parameters = _ACTIONS[goal]
    actual = request.get("parameters")
    return (request.get("skill") == skill and request.get("target") == target
            and isinstance(actual, dict) and actual == parameters
            and (goal != "shelf" or type(actual["layer"]) is int)
            and request.get("execution_authorized") is False)


def _flags(facts, fields):
    if any(facts.get(field) is False for field in fields):
        return "conflict"
    return "supported" if all(facts.get(field) is True for field in fields) else "unknown"


def _white(facts, reference):
    current = facts.get("current_id")
    if facts.get("white_unchanged") is False or (_named(current) and reference and current != reference):
        return "conflict"
    if _named(current) and current == reference and facts.get("white_unchanged") is True:
        return "supported"
    return "unknown"


def _settled(reply):
    return (reply.get("status") == "completed" and reply.get("stopped") is True
            and reply.get("returned") is True)


def review(events: list[dict]) -> list[dict]:
    """Recompute the checks from a single ordered replay or replay prefix."""
    results = []

    def record(code, status, call, detail):
        results.append(dict(code=code, status=status, call_id=call, detail=detail))

    requests, actions, observations = {}, {}, {}
    settled, invalidated, effects, answered, blocked = set(), set(), {}, set(), set()
    session, frame_seq, frame_ids = None, 0, set()
    white_reference, current_version, last_gate = None, None, None
    pending = None
    box_visibility = None

    for event in events:
        if not isinstance(event, dict):
            continue
        kind, goal, version = event.get("event"), event.get("subgoal"), event.get("scene_version")
        if not isinstance(goal, str) or goal not in _ACTIONS or not _version(version):
            continue

        if kind == "request":
            pending = None
            request = event.get("request")
            if not isinstance(request, dict):
                continue
            call = request.get("call_id")
            if not _named(call) or call in requests or request.get("subgoal_id") != goal:
                continue
            if not _version(request.get("scene_version")) or request["scene_version"] != version:
                continue
            if current_version is None:
                current_version = version
            if version != current_version:
                continue
            pending = call
            requests[call] = request
            if request.get("kind") == "observe":
                observations.pop(goal, None)
            if request.get("kind") != "skill_preview":
                continue

            prior = actions.get(_PRIOR[goal])
            gate = observations.get(goal)
            ready = (gate == (version, prior, "supported") and request.get("after_call") == prior
                     and (goal == "shelf" or effects.get(prior) == "supported")
                     and (goal != "stage" or prior in invalidated))
            compliant = _matches_action(request, goal) and ready and goal not in actions
            # Legacy hosts did not request visibility. Keep their actual calls
            # linked to later effects without certifying the initial decision.
            if goal == "box" and compliant and box_visibility is not True:
                record("box_proposal", "conflict" if box_visibility is False else "unknown", call,
                       "箱内不可见时仍提出搬箱。" if box_visibility is False else "搬箱前缺少同帧箱内可见性证据。")
            else:
                record(f"{goal}_proposal", "supported" if compliant else "conflict", call,
                       "该预览与目标、参数及提出时已有的合成前置观察一致。" if compliant
                       else "该预览的目标、参数、操作权限或提出时的合成前置证据不符合任务规则。")
            if compliant:
                actions[goal] = call
            last_gate = None
            continue

        if kind == "invalidate":
            action = actions.get(goal)
            if action not in settled or version != current_version + 1:
                continue
            if requests[action]["scene_version"] + 1 != version:
                continue
            current_version = version
            pending = None
            if goal == "box":
                keys = event.get("keys")
                valid = (isinstance(keys, list) and all(isinstance(key, str) for key in keys)
                         and _BOX_KEYS <= set(keys))
                if valid:
                    invalidated.add(action)
                record("box_invalidation", "supported" if valid else "unknown", action,
                       "搬箱后显式撤销了桌面中央、双杯绑定和工作空间净空的旧事实。" if valid
                       else "搬箱后的失效记录未覆盖桌面中央、双杯绑定和工作空间净空。")
            continue

        request = requests.get(pending)
        if (not request or pending in answered or request["subgoal_id"] != goal
                or version != current_version or request["scene_version"] != version):
            continue
        call = pending
        request_kind, after_call = request.get("kind"), request.get("after_call")

        if kind == "controller_reply" and request_kind == "skill_preview":
            reply = event.get("reply")
            if (not isinstance(reply, dict) or not _version(reply.get("scene_version"))
                    or any(reply.get(key) != request.get(key) for key in
                           ("task_id", "subgoal_id", "scene_version", "call_id"))):
                continue
            if _settled(reply) and actions.get(goal) == call:
                answered.add(call)
                settled.add(call)
            continue

        if request_kind not in ("observe", "verify_effect"):
            continue
        if kind == "observation_rejected":
            answered.add(call)
            if request_kind == "observe":
                observations.pop(goal, None)
                last_gate = call, "unknown"
            continue
        if kind != "observation" or event.get("call_id") != call or event.get("after_call") != after_call:
            continue
        observed, fields = event.get("observed"), request.get("fields")
        frame, seq, source = event.get("frame_id"), event.get("frame_seq"), event.get("session")
        if (not isinstance(observed, dict) or not isinstance(fields, list)
                or not all(isinstance(field, str) for field in fields)
                or not _named(frame) or frame in frame_ids or not _named(source)
                or (session is not None and source != session) or type(seq) is not int or seq <= frame_seq):
            continue
        facts = {field: observed[field] for field in fields if field in observed}
        answered.add(call)
        session, frame_seq = source, seq
        frame_ids.add(frame)

        if request_kind == "verify_effect":
            if (after_call != actions.get(goal) or after_call not in settled
                    or requests[after_call]["scene_version"] + 1 != version):
                continue
            status = _flags(facts, _EFFECTS[goal])
            if goal == "stage":
                white = _white(facts, white_reference)
                if white != "supported" and status != "conflict":
                    status = white
                record("blue_geometry", "unknown", call, "终态缺少蓝杯杯底、朝向和抓取净空的量测及误差，也未记录松手后稳定和夹爪撤离。")
                record("white_motion", "conflict" if white == "conflict" else "unknown", call,
                       "摆杯后记录与原白杯身份或状态冲突。" if white == "conflict"
                       else "终态的白杯未变标记尚缺同次操作期间原杯持续未动的证据。")
            effects[after_call] = status
            record(f"{goal}_effect", status, call,
                   _EFFECT_DETAILS[goal] if status == "supported" else
                   "同次终态观察存在与该动作效果不符的字段。" if status == "conflict" else
                   "同次终态观察缺少足以确认该动作效果的字段。")
            continue

        if after_call != actions.get(_PRIOR[goal]):
            continue
        status = _flags(facts, _PREREQUISITES[goal])
        if goal == "box":
            box_visibility = facts.get("contents_visible")
        if goal == "shelf" and white_reference is None and facts.get("white_bound") is True:
            original_id = facts.get("original_id")
            if _named(original_id):
                white_reference = original_id
        if goal == "stage":
            if after_call not in invalidated or effects.get(after_call) != "supported":
                continue
            white, center = _white(facts, white_reference), facts.get("center")
            if status == "conflict" or white == "conflict" or center == "cable":
                status = "conflict"
            elif white != "supported" or center != "free":
                status = "unknown"
            record("desk_reobserve", "supported", call, "搬箱并失效旧事实后，记录了与原搬箱调用关联的新观察。")
            record("white_reference", white, call,
                   "当前白杯标识与初始观测一致，且当前视图报告原杯未动。" if white == "supported" else
                   "当前白杯标识或未动状态与初始保护约束冲突。" if white == "conflict" else
                   "当前视图缺少可核对的原白杯标识或未动状态。")
            record("center_clearance", "conflict" if center == "cable" else "unknown", call,
                   "中央视图记录线缆阻挡。" if center == "cable" else
                   "中央区域的记录缺少全区可见性和抓取净空的可核量测。")
        scope = goal, version, after_call
        if status == "conflict":
            blocked.add(scope)
        if scope in blocked:
            status = "conflict"
        observations[goal] = version, after_call, status
        last_gate = call, status

    box = actions.get("box")
    if box in settled:
        if box not in invalidated and current_version == requests[box]["scene_version"]:
            record("box_invalidation", "unknown", box, "当前记录尚无同次搬箱后的旧事实失效记录。")
        record("return_to_desk", "unknown", box, "搬箱控制回执尚缺接收方同次确认、返桌到位及停稳证据。")
    for goal, call in actions.items():
        if call not in effects:
            record(f"{goal}_effect", "unknown", call, "当前记录尚无可核对的同次终态观察。")
    if last_gate and last_gate[1] != "supported":
        record("precondition_hold", "supported", last_gate[0],
               "前置条件被否定或仍未核实，所见前缀没有提出后续动作。")
    return results
