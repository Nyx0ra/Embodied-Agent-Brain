"""Independent, read-only checks for 619 V6 state.log prefixes for tasks 01–03."""

from .meeting_cleanup import _PEDAL_PHASES

_COLORS = ("blue", "white")


def _name(value):
    return type(value) is str and bool(value) and value == value.strip()


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _flags(data, *fields, negative=()):
    checks = [_equal(data, field, True) for field in fields]
    checks += [_equal(data, field, False) for field in negative]
    return _all(*checks)


def _equal(data, field, expected):
    actual = data.get(field)
    return actual == expected if expected is not None and type(actual) is type(expected) else None


def _all(*checks):
    if False in checks:
        return False
    return all(check is True for check in checks) or None


class _Trace:
    def __init__(self):
        self.items = []
        self.views = {}
        self.requests = {}
        self.actions = {}
        self.stops = {}
        self.verdicts = {}
        self.reference = None
        self.demo = None
        self.counts = {}

    def add(self, code, call_id, check, yes, no, missing):
        status, detail = {True: ("supported", yes), False: ("conflict", no),
                          None: ("unknown", missing)}[check]
        self.items.append(dict(code=code, status=status, call_id=call_id, detail=detail))

    def checked(self, code, call_id, check, subject):
        self.add(code, call_id, check, f"结构化记录支持{subject}。",
                 f"结构化记录与{subject}冲突。", f"缺少可核对的{subject}证据。")

    def stop(self, skill, call_id, code, reason, *, check=True):
        if check is True:
            self.stops[skill] = (code, call_id, reason)

    def view(self, scope, version):
        observed_version, observed = self.views.get(scope, (None, {}))
        return observed if observed_version == version else {}


def _guest_view(trace, _scope, call, data, action):
    seats, waters = _count(data.get("seated")), _count(data.get("waters"))
    if action:
        request, _, base = action
        seating = request.get("skill") == "place_seat"
        field = "seated" if seating else "waters"
        before = _count(base.get(field))
        effect = _all(_equal(data, field, before + 1 if before is not None else None),
                      _flags(data, "center_clear", "aisle_clear"))
        if seating:
            result = _all(effect, _flags(data, "seat_stable", "faces_screen"))
            trace.checked("seat_effect", call, result,
                          "新增一个稳定朝屏幕的座位且保留通道和桌心")
        else:
            region = _parameters(request).get("region")
            result = _all(effect, _flags(data, "water_stable"),
                          _equal(data, "water_placed_region", region if _name(region) else None))
            trace.checked("water_effect", call, result, "新增一瓶稳定且位于已绑定区域的水")
            trace.checked("water_protection", call, _flags(data, "upright", "protected_unchanged"),
                          "瓶体直立和保护物未动")
        if result is True:
            trace.counts[field] = seats if seating else waters
        return

    for field, count in (("seated", seats), ("waters", waters)):
        if count is not None:
            baseline = trace.counts.setdefault(field, count)
            if count != baseline:
                trace.checked("seats_continuity" if field == "seated" else "water_continuity", call, False,
                              "该次计数保留此前已证实的进度")
    if seats is not None and seats >= 3:
        trace.checked("seats_already_set", call, _all(seats == 3,
                      _flags(data, "faces_screen", "aisle_clear", "center_clear")),
                      "已有三座的计数、朝向、桌心和通路")
        trace.stop("place_seat", call, "preserve_seats", "已有三个座位")
        trace.checked("seat_identity", call, None, "逐座身份与既有座位保持")
    elif seats == 2 and waters is not None and waters < 3:
        trace.stop("place_seat", call, "water_before_last_seat", "最后一椅会堵住取水路线且水尚未齐",
                   check=data.get("last_blocks_water"))
    if data.get("aisle_clear") is False or data.get("center_clear") is False:
        for skill in ("place_seat", "place_water"):
            trace.stop(skill, call, "guest_path_stop", "通路或桌心受阻")
    if waters is not None and waters < 3:
        state = _flags(data, "water_space_free", "water_available")
        if state is False:
            trace.stop("place_water", call, "water_space_stop", "没有可用瓶或摆水空间")
        if not _name(data.get("water_region")):
            trace.checked("water_region", call, None, "已绑定的摆水区域")
            if seats is not None and seats >= 3:
                trace.stop("place_water", call, "water_region_stop", "摆水区尚未绑定")


def _parameters(request):
    value = request.get("parameters")
    return value if type(value) is dict else {}


def _guest_action(trace, request, data):
    call, skill = request["call_id"], request.get("skill")
    seats, waters = _count(data.get("seated")), _count(data.get("waters"))
    path = _flags(data, "center_clear", "aisle_clear")
    parameters = _parameters(request)
    if skill == "place_seat":
        route = True
        if seats == 2 and (waters is None or waters < 3):
            route = _flags(data, negative=("last_blocks_water",))
            if route is False and waters is None:
                route = None
        trace.checked("seat_preconditions", call, _all(path, _flags(data, "free_chair"), route,
                      seats < 3 if seats is not None else None,
                      _equal(request, "target", "available_chair"), _equal(parameters, "facing", "screen"),
                      _equal(parameters, "region", "in_front_of_white_sofa")),
                      "补足空椅的前提与去向")
        trace.checked("seat_order", call, None, "由内到外的具体椅位、身份和空椅颜色")
    elif skill == "place_water":
        region = data.get("water_region")
        region_match = _equal(parameters, "region", region) if _name(region) else None
        timing = None
        if seats is not None:
            timing = True if seats >= 3 else _flags(data, "last_blocks_water") if seats == 2 else False
        trace.checked("water_preconditions", call, _all(path, region_match, _flags(data, "water_available",
                      "water_space_free"), waters < 3 if waters is not None else None,
                      _equal(request, "target", "bottled_water"), timing), "摆水时机、区域、净空、通路及可用水瓶")


def _cups(value, *, slots=False):
    if type(value) is not list:
        return None
    if slots:
        if len(value) != 3 or any(item not in (*_COLORS, None, "blocked") for item in value):
            return None
        return value if all(value.count(color) == 1 for color in _COLORS) else None
    if any(item not in _COLORS for item in value) or len(set(value)) != len(value):
        return None
    return value


def _transfer_view(trace, scope, call, data, action):
    demo = _cups(data.get("demo_slots"), slots=True)
    if action:
        request, expected, _ = action
        target = request.get("target")
        color = target.rpartition(".")[2] if _name(target) else None
        if request.get("skill") == "move_slot":
            result = _all(demo == expected if demo is not None and expected is not None else None,
                          _equal(data, "moved_cup", color))
            trace.checked("swap_effect", call, result, "同次的目标杯和棕桌精确槽位变化")
            trace.demo = demo if result is True else None
        elif request.get("skill") == "store_old_cup":
            old = _cups(data.get("old_cups"))
            trace.checked("store_effect", call,
                          _all(set(old) == set(expected) if old is not None and expected is not None else None,
                               _equal(data, "stored_cup", color), _flags(data, "demo_ready")),
                          "仅指定长桌杯被移出且演示仍就绪")
        return

    if scope == "layout":
        reference = _cups(data.get("reference_slots"), slots=True)
        gate = _flags(data, "distinct_tables", "same_viewpoint", "reach_clear")
        trace.stop("move_slot", call, "table_binding_stop", "两桌身份、视角或可达性存在明确问题",
                   check=gate is False)
        if reference is not None and reference[1] is not None:
            reference = None
        if reference is not None and trace.reference is not None and trace.reference != reference:
            trace.stop("move_slot", call, "reference_changed", "最新观察的长桌顺序与出发记忆冲突")
        elif trace.reference is None and gate is True and reference is not None:
            trace.reference = reference.copy()
        if (gate is True and reference is not None and reference == trace.reference and demo is not None
                and demo[1] is None and trace.demo is None and not trace.verdicts.get("swap_started")):
            trace.demo = demo.copy()
        if demo is not None and "blocked" in demo:
            trace.stop("move_slot", call, "buffer_wait", "中央暂放位有人或物占用")
        elif gate is True and demo is not None and demo == trace.reference:
            current = demo == trace.demo if trace.demo is not None else None
            trace.checked("matching_cups", call, current, "棕桌蓝白左右顺序与长桌记忆和已核进度一致")
            trace.stop("move_slot", call, "skip_matching_swap", "棕桌已经与长桌原顺序一致")
            if "demo_ready" in data:
                trace.verdicts["demo_ready"] = _all(current, _flags(data, "demo_ready"))
        trace.stop("store_old_cup", call, "demo_wait", "演示还未就绪",
                   check=data.get("demo_ready") is False)
    elif scope == "clear":
        trace.stop("store_old_cup", call, "demo_wait", "演示还未就绪",
                   check=data.get("demo_ready") is False)
        trace.stop("store_old_cup", call, "long_table_wait", "长桌仍有人使用",
                   check=data.get("old_in_use"))
        trace.stop("store_old_cup", call, "storage_wait", "收纳位尚未清空",
                   check=data.get("storage_free") is False)
        if data.get("sign_in_ready") is True:
            trace.checked("signup_layout", call, _all(_equal(data, "old_cups", []), _flags(data, "demo_ready"),
                          demo == trace.reference if demo is not None and trace.reference is not None else None),
                          "长桌无杯可签到且棕桌最终顺序匹配")
            trace.checked("cross_table_continuity", call, None, "两桌实例身份与期间未变的独立引用")


def _swap_step(reference, demo):
    if reference is None or demo is None:
        return None
    left, _, right = reference
    return {
        (right, None, left): (0, 1),
        (None, right, left): (2, 0),
        (left, right, None): (1, 2),
    }.get(tuple(demo))


def _transfer_action(trace, request, data):
    call, skill = request["call_id"], request.get("skill")
    demo = _cups(data.get("demo_slots"), slots=True)
    if skill == "move_slot":
        trace.verdicts["swap_started"] = True
        reference = _cups(data.get("reference_slots"), slots=True)
        step = _swap_step(trace.reference, demo)
        parameters = _parameters(request)
        src, dst = parameters.get("src"), parameters.get("dst")
        slots_valid = type(src) is int and type(dst) is int and 0 <= src <= 2 and 0 <= dst <= 2
        layout_known = trace.reference is not None and demo is not None
        sequence = (src, dst) == step if layout_known and slots_valid else None
        transition = True
        if step is not None:
            transition = trace.demo == demo if trace.demo is not None else None
        gate = _all(_flags(data, "distinct_tables", "same_viewpoint", "reach_clear"),
                    reference == trace.reference if reference is not None and trace.reference is not None else None,
                    transition)
        target = f"brown.{demo[src]}" if demo is not None and slots_valid and demo[src] in _COLORS else None
        permitted = _all(gate, sequence, _equal(request, "target", target))
        trace.checked("swap_step", call, permitted, "根据实际左右杯序执行棕桌指定槽位的暂放换位")
        if permitted is True:
            result = demo.copy()
            result[src], result[dst] = None, demo[src]
            return result
    elif skill == "store_old_cup":
        cups = _cups(data.get("old_cups"))
        target = request.get("target")
        color = target.rpartition(".")[2] if _name(target) else None
        order = demo == trace.reference if demo is not None and trace.reference is not None else None
        trace.checked("store_preconditions", call, _all(order, trace.verdicts.get("demo_ready"),
                      _flags(data, "demo_ready", "storage_free",
                      negative=("old_in_use",)), color in cups if cups is not None and _name(target) else None,
                      target in ("long.blue", "long.white") if _name(target) else None),
                      "棕桌就绪、长桌空闲且仅收纳长桌上仍在位的杯")
        if cups is not None and color in cups:
            return [cup for cup in cups if cup != color]
    return None


def _cleanup_view(trace, scope, call, data, action):
    if action:
        request, _, _ = action
        skill = request.get("skill")
        checks = {
            "open_drawer": ("drawer_open", ("drawer_open",), "抽屉打开"),
            "put_bowl": ("bowl_inside", ("bowl_inside",), "碗入屉"),
            "close_drawer": ("drawer_closed", ("bowl_inside", "drawer_closed"), "抽屉关闭且碗仍在屉内"),
            "discard_white_carton": ("discard_end", ("carton_in_bin", "lid_closed", "large_box_kept"),
                                     "纸盒入桶、桶盖关闭且大箱留存"),
            "move_box": ("box_on_mat", ("box_off_table", "released", "withdrawn", "stable", "inside_mat",
                                      "pedal_clear"), "箱离桌后在垫内释放、撤手且稳定并避开踏板"),
        }
        if skill not in checks:
            return
        code, fields, detail = checks[skill]
        result = _flags(data, *fields)
        trace.checked(code, call, result, detail)
        trace.verdicts[code] = result
        if skill == "discard_white_carton":
            phases = _equal(data, "phases", _PEDAL_PHASES)
            process = _all(phases, _flags(data, "carton_intact", "pedal_released", "stance_stable"))
            trace.checked("pedal_order", call, process, "压踏开盖后释放纸盒、抬脚关盖及站稳的完整时序")
            trace.verdicts["pedal_order"] = process
            trace.stop("move_box", call, "discard_stop", "纸盒入桶、关盖或保留大箱的终态未满足",
                       check=result is False)
        elif skill == "move_box":
            trace.checked("box_handling", call, _flags(data, "held_with_both_hands", "stable_before_release"),
                          "双手持箱且停稳后才放手")
            trace.checked("desk_return", call, None, "独立回桌停稳、重看遮挡区和逐项设备对照")
        return

    if scope == "drawer":
        if data.get("drawer_open") is True:
            trace.stop("open_drawer", call, "drawer_already_open", "抽屉已经打开")
        if data.get("bowl_inside") is True:
            trace.stop("put_bowl", call, "bowl_already_inside", "碗已经在屉内")
    elif scope == "discard":
        trace.stop("discard_white_carton", call, "carton_or_bin_stop", "纸盒身份、大箱区分或垃圾桶前提不满足",
                   check=_flags(data, "carton_unique", "bin_available", "large_box_distinct") is False)
    elif scope == "box":
        trace.stop("move_box", call, "loaded_box_stop", "大箱非空，保留已完成的前序步骤",
                   check=data.get("box_empty") is False)
        trace.stop("move_box", call, "mat_or_control_stop", "落垫占用或控制权未获接纳",
                   check=_flags(data, "mat_free", "control_accepted") is False)


def _cleanup_action(trace, request, data):
    call, skill = request["call_id"], request.get("skill")
    if skill == "open_drawer":
        check = _all(_equal(request, "target", "drawer"), _flags(data, negative=("drawer_open",)))
        trace.checked("drawer_open_preconditions", call, check, "仅对已确认关闭的抽屉提议打开")
    elif skill == "put_bowl":
        check = _all(_equal(request, "target", "bowl"), _flags(data, "drawer_open", "drawer_space",
                     "bowl_bound", negative=("bowl_inside",)))
        trace.checked("bowl_preconditions", call, check, "抽屉已开且有空间并绑定待收碗")
    elif skill == "close_drawer":
        trace.checked("drawer_close_preconditions", call,
                      _all(_equal(request, "target", "drawer"), _flags(data, "drawer_open", "bowl_inside")),
                      "碗已入屉且抽屉仍开")
        trace.checked("bowl_stable_hands_clear", call, _flags(data, "bowl_stable", "hands_clear"),
                      "关抽屉前碗已放稳且双手已撤出")
    elif skill == "discard_white_carton":
        trace.checked("discard_preconditions", call, _all(_equal(request, "target", "white_carton"),
                      _flags(data, "carton_unique", "bin_available", "large_box_distinct"),
                      trace.verdicts.get("drawer_closed")), "前序关屉后区分纸盒、大箱和可用垃圾桶")
    elif skill == "move_box":
        parameters = _parameters(request)
        trace.checked("box_preconditions", call, _all(_equal(request, "target", "empty_box"),
                      _equal(parameters, "destination", "mat"), trace.verdicts.get("discard_end"),
                      _flags(data, "box_bound", "box_empty", "contents_visible", "mat_free", "control_accepted")),
                      "纸盒处置后仅把已绑定的空大箱提议搬到空垫")
        trace.checked("box_after_pedal", call, trace.verdicts.get("pedal_order"),
                      "搬箱前已核清脚踏投放和站稳时序")
        trace.checked("box_landing_clearance", call, _flags(data, "contents_visible", "mat_fits",
                      "pedal_outside_landing"), "空箱内容可见且落垫尺寸合适并避开踏板")


_REVIEWERS = {"01": (_guest_view, _guest_action), "02": (_transfer_view, _transfer_action),
              "03": (_cleanup_view, _cleanup_action)}
_SCOPES = {"place_seat": "seats", "place_water": "seats", "move_slot": "layout", "store_old_cup": "clear",
           "open_drawer": "drawer", "put_bowl": "drawer", "close_drawer": "drawer",
           "discard_white_carton": "discard", "move_box": "box"}
_TASK_SKILLS = {"01": ("place_seat", "place_water"), "02": ("move_slot", "store_old_cup"),
                "03": ("open_drawer", "put_bowl", "close_drawer", "discard_white_carton", "move_box")}


def review(task, events) -> list[dict]:
    """Assess task semantics on sanitized rows in order, using no host verdicts."""
    inspect_view, inspect_action = _REVIEWERS[task]
    trace = _Trace()
    seen_observations = set()
    version = None
    for event in events:
        kind, event_version = event.get("event"), event.get("scene_version")
        scope = event.get("subgoal")
        if type(event_version) is not int or event_version < 0 or not _name(scope):
            continue
        if version is None or (kind == "invalidate" and event_version > version):
            version = event_version
        if event_version != version:
            continue
        if kind == "invalidate":
            trace.stops.clear()
        if kind == "request":
            request = event.get("request")
            if type(request) is not dict or not _name(request.get("call_id")):
                continue
            call, skill = request["call_id"], request.get("skill")
            if call in trace.requests:
                continue
            trace.requests[call] = (scope, version, request)
            if request.get("kind") != "skill_preview" or skill not in _TASK_SKILLS[task]:
                continue
            if skill in trace.stops:
                code, _, reason = trace.stops.pop(skill)
                trace.add(code, call, False, "", f"{reason}，却给出该动作提议。", "")
            data = trace.view(_SCOPES.get(skill), version)
            expected = inspect_action(trace, request, data)
            trace.actions[call] = (request, expected, data)
        elif kind == "observation":
            call, data = event.get("call_id"), event.get("observed")
            if not _name(call) or type(data) is not dict or call in seen_observations:
                continue
            requested_scope, requested_version, request = trace.requests.get(call, (None, None, {}))
            if (scope, version) != (requested_scope, requested_version):
                continue
            seen_observations.add(call)
            fields = request.get("fields")
            if type(fields) is not list or not all(_name(field) for field in fields):
                continue
            data = {field: data[field] for field in fields if field in data}
            if request.get("kind") == "observe":
                trace.views[scope] = (version, data)
                for skill in tuple(trace.stops):
                    if _SCOPES[skill] == scope:
                        del trace.stops[skill]
                inspect_view(trace, scope, call, data, None)
            elif request.get("kind") == "verify_effect":
                related = request.get("after_call")
                if _name(related) and related in trace.actions:
                    action_scope, action_version, _ = trace.requests[related]
                    if scope == action_scope and version == action_version + 1:
                        inspect_view(trace, scope, call, data, trace.actions[related])
    reported = set()
    for code, call, reason in trace.stops.values():
        if (code, call) not in reported:
            trace.add(code, call, True, f"{reason}，此后可见日志未给出该动作提议。", "", "")
            reported.add((code, call))
    return trace.items
