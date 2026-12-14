"""Audit task 04 decisions against the available V6 observation prefix."""

COLORS = frozenset({"blue", "white"})


def _cups(value):
    if (type(value) is not list
            or any(type(color) is not str or color not in COLORS for color in value)
            or len(set(value)) != len(value)):
        return None
    return frozenset(value)


def _retrieve_checks(report, call, request, target, long_view, small_view):
    parameters = request.get("parameters")
    correct = (target is not None and request.get("target") == target
               and isinstance(parameters, dict) and parameters.get("source") == "small")
    candidate = target is not None and _cups(small_view.get("small_cups")) == {target}
    report("retrieve_color", "supported" if correct and candidate else "conflict", call,
           "取回提议的来源和颜色与出发记忆及小桌观察一致。" if correct and candidate
           else "取回提议的来源或颜色缺少对应的出发记忆及小桌观察。")
    empty = small_view.get("cup_empty") if candidate else None
    if type(empty) is not bool:
        report("retrieve_empty_before", "unknown", call,
               "取回提议前没有目标空杯证据，搬运许可与回桌后的观察均无法补足。")
    else:
        report("retrieve_empty_before", "supported" if empty else "conflict", call,
               "取回前小桌观察确认目标为空杯。" if empty else "取回前小桌观察指出目标非空。")
    admitted = (correct and candidate and long_view == frozenset()
                and small_view.get("carry_allowed") is True and empty is True)
    report("retrieve_admission", "supported" if admitted else "conflict", call,
           "取回提议满足可核对的长桌排查、小桌目标、空杯和搬运许可条件。" if admitted
           else "已给出取回提议，与我方取回前须核实长桌、小桌目标、空杯和搬运许可的准入条件冲突。")


def _pour_checks(report, call, request, target, protected, home_view, return_view):
    correct = target is not None and request.get("target") == target
    parameters = request.get("parameters")
    protects = (protected is not None and isinstance(parameters, dict)
                and parameters.get("protected") == protected)
    report("pour_color", "supported" if correct else "conflict", call,
           "倾倒提议沿用出发时推定的借杯颜色。" if correct else "倾倒提议缺少一致的借杯颜色记忆。")
    report("protect_request", "supported" if protects else "conflict", call,
           "倾倒提议显式保留出发时留在原桌的另一杯颜色。" if protects
           else "倾倒提议缺少与出发观察一致的保护杯参数。")
    empty = home_view.get("cup_empty") if correct else None
    if type(empty) is not bool:
        report("pour_empty_before", "unknown", call, "倾倒提议前缺少同次回桌后的空杯观察。")
    else:
        report("pour_empty_before", "supported" if empty else "conflict", call,
               "倾倒提议前的回桌观察记录空杯。" if empty else "提议倾倒时，回桌观察已指出杯子非空。")
    coarse_checks = (correct and protects and empty is True and _cups(home_view.get("home_cups")) == COLORS
                     and return_view.get("returned_same_cup") is True and return_view.get("used_cup") == target
                     and return_view.get("other_unchanged") is True
                     and all(home_view.get(key) is True for key in ("audience_ready", "bowl_ready", "other_unchanged")))
    report("pour_precheck", "supported" if coarse_checks else "conflict", call,
           "倾倒提议符合回放中的回桌两杯、空杯、观众、碗和保护检查字段。" if coarse_checks
           else "已给出倾倒提议，但同次取回或回桌前置检查缺失或不符。")
    report("pour_geometry", "unknown", call, "碗就绪字段缺少粉碗身份、居中和操作净空的测量依据。")


def _effect_checks(report, call, skill, action_target, target, observed):
    other = observed.get("other_unchanged")
    report("protected_motion", "conflict" if other is False else "unknown", call,
           "效果观察指出保护杯改变。" if other is False
           else "效果观察缺少可追溯的保护杯实例和期间未动证据。")
    used = observed.get("used_cup")
    checks = ("returned_same_cup",) if skill == "retrieve_cup" else ("correct_cup", "tilted", "returned")
    wrong_cup = type(used) is str and used in COLORS and (used != action_target or (target is not None and used != target))
    if wrong_cup or any(observed.get(key) is False for key in checks):
        status, detail = "conflict", "效果观察中的杯色或状态与该次动作目标冲突。"
    elif target is not None and used == target == action_target and all(observed.get(key) is True for key in checks):
        status, detail = "supported", "同调用效果观察中的目标颜色和布尔记录一致。"
    else:
        status, detail = "unknown", "同调用效果观察缺少目标颜色或有效状态字段。"
    if skill == "retrieve_cup":
        report("return_label", status, call, detail)
        report("return_identity", "conflict" if status == "conflict" else "unknown", call,
               "效果观察与找回原杯冲突。" if status == "conflict"
               else "颜色和同杯标记缺少小桌与回桌前后的实例标识，无法确认找回原杯。")
        report("retrieve_process", "unknown", call, "取回记录缺少抓稳、持杯行走、停稳放回及是否人工补回的证据。")
    else:
        report("pour_effect_label", status, call, detail)
        report("pour_process", "unknown", call, "效果字段缺少同次朝粉碗倾斜、扶正、放回及撤手的有序观察。")


def review(events: list[dict]) -> list[dict]:
    """Consume one adapter-validated replay in order, without host verdicts."""
    results = []

    def report(code, status, call_id, detail):
        results.append(dict(code=code, status=status, call_id=call_id, detail=detail))

    target = protected = None
    departure_open = True
    current_version = None
    views = {}
    returns = {}
    skills = {}
    holds = {}
    pending = None
    for row in events:
        event, version, goal = row["event"], row["scene_version"], row["subgoal"]
        if version != current_version or event == "invalidate":
            views.clear()
            holds.clear()
            pending = None
            current_version = version
        if event == "request":
            request = row["request"]
            call, kind = request["call_id"], request["kind"]
            pending = (goal, request)
            fields = request.get("fields", [])
            if kind == "observe" and goal == "retrieve" and "long_cups" in fields:
                departure_open = False
                if target is None:
                    report("search_order", "conflict", call, "缺少唯一借杯颜色时已开始长桌搜索。")
                    holds.pop(goal, None)
            elif kind == "observe" and goal == "retrieve" and "small_cups" in fields:
                departure_open = False
                cleared_long = target is not None and _cups(views.get("long", {}).get("long_cups")) == frozenset()
                report("search_order", "supported" if cleared_long else "conflict", call,
                       "在长桌观察未见两杯后转查小桌。" if cleared_long else "长桌未排除目标时已转查小桌。")
                holds.pop(goal, None)
            elif kind == "skill_preview":
                skill = request.get("skill")
                if goal == "retrieve" or goal == "demo":
                    holds.pop(goal, None)
                    departure_open = False
                if skill == "retrieve_cup" and goal == "retrieve":
                    skills[call] = (skill, request.get("target"))
                    _retrieve_checks(report, call, request, target, _cups(views.get("long", {}).get("long_cups")),
                                     views.get("small", {}))
                elif skill == "stage_bowl" and goal == "demo":
                    anchor = request.get("after_call")
                    home = views.get(("demo", anchor), {})
                    prior = returns.get((anchor, version))
                    ready = (request.get("target") == "bowl" and prior is not None
                             and home.get("bowl_ready") is False and home.get("cup_empty") is True
                             and home.get("other_unchanged") is True and home.get("audience_ready") is True
                             and _cups(home.get("home_cups")) == COLORS)
                    report("bowl_stage", "supported" if ready else "conflict", call,
                           "回桌复查后提议摆正未就绪的碗。" if ready else "摆碗提议缺少回桌前提。")
                    if ready:
                        skills[call] = (skill, prior)
                elif skill == "tilt_empty" and goal == "demo":
                    skills[call] = (skill, request.get("target"))
                    anchor = request.get("after_call")
                    _pour_checks(report, call, request, target, protected, views.get(("demo", anchor), {}),
                                 returns.get((anchor, version), {}))
            continue
        if event != "observation" or pending is None or pending[0] != goal:
            continue
        _, request = pending
        pending = None
        call, kind = request["call_id"], request["kind"]
        fields = request.get("fields", [])
        observed = {key: value for key, value in row["observed"].items() if key in fields}
        anchor = request.get("after_call")
        if kind == "verify_effect" and anchor in skills:
            skill, action_target = skills[anchor]
            if skill == "stage_bowl":
                if observed.get("bowl_ready") is True:
                    returns[anchor, version] = action_target
                report("bowl_ready", "supported" if observed.get("bowl_ready") is True else
                       "conflict" if observed.get("bowl_ready") is False else "unknown",
                       call, "摆碗后仅核对就绪标志，倾倒前仍需复看两杯。")
                continue
            _effect_checks(report, call, skill, action_target, target, observed)
            if skill == "retrieve_cup" and action_target == target:
                returns[anchor, version] = observed
        elif kind == "observe" and goal == "retrieve":
            if departure_open and "home_cups" in fields:
                home = _cups(observed.get("home_cups"))
                if home is not None and len(home) == 1:
                    target, protected = next(iter(COLORS - home)), next(iter(home))
                    report("departure_memory", "supported", call, "按原桌蓝白配置及出发观察推定借出杯和保护杯颜色。")
                    holds.pop(goal, None)
                else:
                    target = protected = None
                    report("departure_memory", "unknown", call, "出发观察无法确定唯一的借出杯颜色。")
                    holds[goal] = (call, "借杯角色无法唯一确定，此观察之后未见动作提议。")
            if "long_cups" in fields:
                views["long"] = observed
                cups = _cups(observed.get("long_cups"))
                if target is not None and cups == {target}:
                    holds[goal] = (call, "长桌命中所找颜色，此观察之后未见取回提议或转查小桌。")
                    report("location_report", "unknown", call, "长桌命中后的对用户位置报告缺少日志证据。")
                elif cups != frozenset():
                    holds[goal] = (call, "长桌仍未排除所找杯子，此观察之后未见转查小桌或取回提议。")
                else:
                    holds.pop(goal, None)
            if "small_cups" in fields:
                views["small"] = observed
                cups = _cups(observed.get("small_cups"))
                if target is None or cups != {target} or observed.get("carry_allowed") is not True or observed.get("cup_empty") is not True:
                    holds[goal] = (call, "小桌观察未满足取回条件，此观察之后未见取回提议。")
                else:
                    holds.pop(goal, None)
        elif kind == "observe" and goal == "demo":
            views["demo", anchor] = observed
            if observed.get("cup_empty") is False:
                holds[goal] = (call, "回桌观察指出杯子非空，此观察之后未见倾倒提议。")
            elif observed.get("cup_empty") is not True:
                holds[goal] = (call, "回桌观察缺少空杯证据，此观察之后未见倾倒提议。")
            else:
                holds.pop(goal, None)
    for call, detail in holds.values():
        report("branch_hold", "supported", call, detail)
    return results
