"""Minimum original inputs for the five 619 chains and the active saved request."""

from copy import deepcopy

from .v6_feedback import _required
from .v6_field_check import _FEEDBACK, _MODULE, _PROFILE_KEYS, check_field
from .v6_log import GOALS, MISSING_WATER_REGION, OLD_TABLE_BUSY
from .v6_observation import source_groups


_TASKS = {
    "01": ("摆椅与备水", {"seats": "布置座位", "water": "逐瓶备水"}),
    "02": ("换桌与收杯", {"layout": "复用原顺序", "clear": "等待后收长桌杯"}),
    "03": ("会后清桌", {"drawer": "碗入屉", "discard": "脚踏投纸盒", "box": "搬箱及回桌"}),
    "04": ("借杯找回与倾倒演示", {"retrieve": "查桌与取回", "demo": "倾斜并放回"}),
    "05": ("搬箱及蓝杯摆位", {"shelf": "放碗归架与白杯基准", "box": "搬箱落垫", "stage": "回桌补看与蓝杯摆位"}),
}
_PHASE = {"observe": "观察", "verify_effect": "效果复核", "query_call": "动作回件", "paused": "暂停"}


def _item(code, phase, module, input_, binding, *, when=None, fields=(), missing=None):
    if missing is None:
        missing = ("保留未知，等原请求的缺件或符合要求的新画面。" if phase != "verify_effect" else
                   "保留原动作与已确认进度，按同调用补独立效果证据。")
    return dict(code=code, phase=phase, module=_MODULE[module], minimum_original=input_, binding=binding,
                required=when is None, condition=when, fields=list(fields), if_missing=missing)


_SHARED = (
    _item("session", "setup", "host", "原始用户指令、运行号、任务与场景版本、当前请求和检查点摘要。本任务的现场对象/站位及技能登记。",
          "运行号、任务号、子目标、调用号、场景版本。记录本次设备、会话、地图版本和时钟来源。",
          missing="身份或版本对不上时保留原件，查明来源后继续同一会话。"),
    _item("observation", "observe", "observation", "当步无遮挡的原始画面或过程片段，保留帧号、递增帧序、曝光时间及来源。独立判定才填写当步字段。",
          "本次请求号与 after_call、对象/区域 ID、帧号、时钟。效果帧在该动作的停稳交接后。"),
    _item("execution", "query_call", "execution", "原执行器开始与结束日志、初始参数及原终态。按当前技能保留抓持或释放、StopMove、BalanceStand 和双向控制交接。",
          "原 V6 调用与原生工具调用、来源标识、执行上下文及各事件的原时间。",
          when="实际动作有调用或原调用待查", missing="超时或交接未明时仅查询原调用，保留未知与原错误。"),
    _item("navigation", "query_call", "navigation", "预登记站位目标与容差，提供原导航请求、受理回执、唯一终态和实测最终位姿。跨时钟或跨坐标系时附已核对的对齐记录。",
          "导航调用与原 V6 技能、原目标/终态、地图版本、坐标系、时间。位置米，角度弧度。",
          when="当前动作要求到达或独立回桌", missing="原目标、最终位姿或来源无法匹配时到达待核。"),
)
_REGISTERED_RGBD = _item("registered_rgbd", "observe", "geometry",
                         "提交同次彩色图、原深度图、相机参数。桌面标定由运行方预先登记，沿用该版本。",
                         "原观察或效果调用、实例区域、彩深各自曝光时间及配准和桌面系。",
                         when="04 桌面或 05 摆杯请求带 rgbd 且不带 view-config")


# Only scene-specific additions to the shared capture contract. Field selectors
# choose the applicable view when one subgoal reads multiple places or phases.
_STEPS = {
    ("01", "seats"): (
        _item("chairs_and_path", "observe", "observation", "拍白沙发、屏幕、实际三席计数、候选空椅及从入口和取水点到棕桌的通路。登记椅、瓶、槽位并检查桌心。",
              "同一现场时点、椅与预定椅位、屏幕方向、入口及补水路径。逐瓶确认可取与内容。"),
        _item("chair_effect", "verify_effect", "observation", "每次放椅后拍撤手、稳定、朝向、桌心及通道。",
              "本次椅 ID、落位和原摆椅调用。同一席位只计一次。"),
        _item("water_region", "paused", "permission", "保存对摆水区域的明确答复和运行方区域登记。答复后新帧复看目标区域及净空。",
              "暂停时的运行、任务、原调用及画面号。", when="宿主暂停询问摆水区",
              missing="回答含糊或区域无绑定时保留暂停。"),
    ),
    ("01", "water"): (
        _item("bottle_effect", "verify_effect", "observation", "每瓶放手后拍直立、选区、桌心和入口，保留各瓶可辨身份。",
              "当前水瓶、已澄清区域及原摆水调用。不同瓶分别计数。"),
    ),
    ("02", "layout"): (
        _item("table_pair", "observe", "identity", "取同一演示方向的两桌照片，拍清各自蓝杯、白杯和三个槽位，记录中央格和取放净空。",
              "两张独立桌、四杯 ID、同一视角、每杯所属槽位与注册坐标系。"),
        _item("slot_effect", "verify_effect", "history", "每次换槽留独立前后框和移动片段，核对实际移动对象、源槽、目标槽和两桌其余杯。",
              "源槽和目标槽、四杯身份、原换位调用与前后帧。"),
    ),
    ("02", "clear"): (
        _item("wait_origin", "observe", "history", "保留棕桌就绪时的参照画面及其后的独立连续记录，等候时复看长桌占用、旧杯、收纳位与签到区。",
              "演示桌就绪的起始帧、连续片段、长桌释放新帧及两桌杯 ID。",
              missing="长桌在用继续等待。运动区间缺段则演示桌未变待核。"),
        _item("store_effect", "verify_effect", "observation", "拍指定旧杯已收、长桌能签到，并保留演示桌杯未动的连续证据。",
              "旧杯和收纳位置、原收杯调用及演示桌独立实例。"),
    ),
    ("03", "drawer"): (
        _item("drawer_input", "observe", "observation", "拍清任务碗、抽屉开度和内部可用空间。关屉前确认碗已入屉并摆稳、手部净空。",
              "碗与抽屉 ID。区分原已开、另一次真实开屉与人工开屉，保留实际来源。"),
        _item("drawer_effect", "verify_effect", "observation", "开屉核对净空，放碗核对入屉摆稳和撤手，关屉核对闭合与碗留存过程，按实际请求取对应证据。",
              "当前开、放或关的单次调用、抽屉及相同碗。"),
    ),
    ("03", "discard"): (
        _item("carton_and_bin", "observe", "identity", "拍清白纸盒、垃圾桶、需保留的大箱，以及脚踏可达、站姿与转身净空。",
              "纸盒、桶、大箱各自的 ID 和本次脚踏站位。"),
        _item("pedal_sequence", "verify_effect", "observation", "保留同一时钟的脚踏、开盖、投放、撤手、松踏与闭盖过程和最终画面，确认原纸盒入桶且大箱保留。",
              "原投放调用与纸盒、桶、大箱，保存各阶段可核对的时间段。"),
    ),
    ("03", "box"): (
        _item("box_before", "observe", "observation", "同帧核实箱内可见且为空，遮挡则补看，有物即停。核对地垫尺寸、净空与踏板位置，保存设备和遮挡区参照。",
              "箱、地垫、脚踏和各设备 ID，画面中的遮挡区与同次控制接收依据。", fields=("box_empty", "mat_free")),
        _item("two_hand_mat", "verify_effect", "observation", "保留双手支撑全过程、离桌、接垫、放稳后释放和撤手，并拍箱体完整落垫及踏板净空。",
              "原搬箱调用、箱和地垫、过程时间及独立终态画面。"),
        _item("cleanup_return", "observe", "navigation", "保留回桌原导航终态、实测桌前位姿和停稳回件，再拍原遮挡区域及设备。",
              "原搬箱调用、回桌独立导航调用、StopMove/BalanceStand、遮挡区及前后设备 ID。",
              when="落垫效果已核且当前请求回桌观察", fields=("equipment_reference", "returned_and_settled")),
    ),
    ("04", "retrieve"): (
        _item("home_cup", "observe", "identity", "拍原桌完整杯位，记录留桌杯的注册身份。使用登记的蓝白两杯区分缺少的杯。",
              "同一原桌和杯实例、保护杯 ID、出发画面。", fields=("home_cups", "home_ids")),
        _item("long_table", "observe", "observation", "拍清长桌完整可见区域，保留借出杯查见或明确查空的画面。",
              "注册长桌与所找杯实例。", when="请求查长桌", fields=("long_cups",)),
        _item("small_table", "observe", "permission", "拍小桌目标杯与可见杯内，确认空杯与搬运许可。",
              "被借杯实例与原桌身份、长桌独立查空、小桌及允许搬运的记录。", when="长桌确实查空且请求查小桌", fields=("small_cups", "small_ids")),
        _item("return_cup", "verify_effect", "identity", "保存取杯、持杯移动、到原桌放回与撤手，核对取回杯和留桌杯。",
              "同一个借出实例与原桌保护杯、原取回动作和独立效果帧。"),
    ),
    ("04", "demo"): (
        _item("demo_inputs", "observe", "observation", "拍原桌两杯、目标杯内和中央的碗，记录演示条件与受保护杯。",
              "取回的空杯、留桌杯、碗及当前画面。"),
        _item("bowl_stage_effect", "verify_effect", "observation", "若实际先摆碗，用撤手后新帧确认碗到位，再按下一请求复看双杯。",
              "原摆碗调用、碗和预定位置。", when="当前动作是摆碗", fields=("bowl_ready",)),
        _item("tilt_effect", "verify_effect", "observation", "保留正确空杯对碗倾斜的过程、扶正、放回与撤手画面，核对保护杯未动。",
              "同一空杯和碗、原倾倒调用及保护杯的独立过程。", fields=("tilted", "returned", "correct_cup")),
    ),
    ("05", "shelf"): (
        _item("first_white", "observe", "geometry", "最迟在首个放碗动作前保留白杯初始画面、测量及误差，另登记真实桌面坐标、目标区与净空/姿态容差。",
              "白杯 ID、动作前原帧及桌面系、米和弧度、标定版本。后拍帧无法补作动作前基准。"),
        _item("shelf_before", "observe", "observation", "拍清任务碗和目标层架，核对放入空间。",
              "碗、指定层和当前原图。"),
        _item("shelf_effect", "verify_effect", "observation", "从能分清层位和撤手的位置保留终态片段，确认碗放稳。",
              "碗、指定层、原上架调用与撤手后的画面。"),
    ),
    ("05", "box"): (
        _item("box_ready", "observe", "observation", "同帧核实箱内可见且为空，遮挡则补看，有物即停。核对地垫可用及该箱的控制接收。",
              "实际箱和地垫、首个搬箱前画面、同次控制记录。"),
        _item("box_down", "verify_effect", "observation", "保留箱离桌、完整落垫、放稳后松手与撤离画面。",
              "原搬箱调用、箱和地垫，以及独立效果取景。"),
    ),
    ("05", "stage"): (
        _item("return_trip", "observe", "navigation", "提供回桌原导航终态、实测桌前位姿、控制接回及 StopMove/BalanceStand。",
              "原搬箱调用、独立回桌导航调用和对应时钟。已经入账的搬箱交接保留原绑定。"),
        _item("desk_rgbd", "observe", "geometry", "停稳后采原始 RGB、深度和相机参数，覆盖双杯、桌心、原遮挡区与网线，测量位置和抓取净空。",
              "同次回桌和停稳、两路各自曝光时间、彩深配准、相机到桌面的变换、杯 ID 及误差。"),
        _item("blue_effect", "verify_effect", "geometry", "用独立新 RGB-D 和连续过程核对蓝杯中央落位、姿态、净空、稳定撤手及白杯期间未动。",
              "原摆蓝杯调用、同一桌面系与双杯、白杯初始帧和过程起止、标定与公差。"),
    ),
}


_BRANCHES = {
    "01": ["按已摆好的座位数补齐三席。末椅会堵住补水路线时先备水。",
           "净空冲突时暂停。水区不明时保留原暂停，澄清后先看新帧再摆水。"],
    "02": ["两桌不同且同序时跳过换位。反序需已证实中央槽位可暂放。",
           "演示桌可用且长桌释放才收旧杯。演示杯挪走又放回也要保留冲突。"],
    "03": ["抽屉打开来源如实记。纸盒与大箱不能混绑，脚踏与投放要有顺序依据。",
           "大箱非空、地垫不合适或脚踏被落点挡住时停搬箱分支，保留此前进度。落垫后另查回桌与设备。"],
    "04": ["先按原桌确定缺少身份。长桌命中时记录位置并停在该分支，明确查空后再查小桌。",
           "非空或无搬运许可时暂停。碗未就绪时走摆碗分支，再复看空杯和保护杯。"],
    "05": ["缺初始白杯基准时先补动作前证据。搬箱终态或交接不清时查原调用。",
           "线缆、明确占用或白杯移动时暂停。缺整区可见性或量测误差跨阈值时保留未知，按请求补看。",
           "只在已登记杯轴对称且明确无朝向要求时省略蓝杯朝向测量。"],
}


def _actions(task, goal):
    return [dict(skill=skill, required_feedback=_required(skill),
                 condition="该技能已由原宿主请求且进入同次记录后才需采集。")
            for skill in GOALS[task][goal]]


def _chain(task):
    label, goals = _TASKS[task]
    steps = [dict(subgoal_id=goal, name=name, captures=list(_STEPS[task, goal]), actions=_actions(task, goal))
             for goal, name in goals.items()]
    return dict(task=task, name=label, setup_keys=list(_PROFILE_KEYS[task]), steps=steps, branches=_BRANCHES[task])


def _session_plan(folder, expect):
    audited = check_field(folder, expect=expect)
    current = audited["current"]
    task = audited["task"]
    plan = dict(scope="saved_request", status=audited["status"], task=task, run_id=audited["run_id"],
                head=audited["head"], current=current, captures=[], field_groups={}, carried_fields=[], notes=[])
    if current is None or audited["status"] == "blocked":
        plan["notes"] = [row["next"] for row in audited["findings"] if row["status"] == "blocked"]
        return plan
    scope = current["scope"]
    kind = current["kind"]
    goal = scope.get("subgoal_id")
    if current["return_missing"]:
        plan["captures"].append(_item("return_trip", kind, "navigation",
            "按顺序提交 " + " → ".join(current["return_missing"]) + "，停稳后再采图。",
            "原搬箱调用、回桌导航调用、来源和时钟。已保存的记录无需重提。", fields=current["return_missing"]))
        return plan
    if kind in ("observe", "verify_effect"):
        requested = current["fields"]
        carried = [field for row in audited["findings"] if row["status"] == "interface_accepted" for field in row["fields"]]
        plan["carried_fields"] = carried
        plan["field_groups"] = {_MODULE[k]: v for k, v in source_groups([f for f in requested if f not in carried]).items()}
        for item in _STEPS[task, goal]:
            if item["code"] == "return_trip" and current["return_accepted"]:
                continue
            if item["phase"] == kind and (not item["fields"] or set(item["fields"]).intersection(requested)):
                if item["code"] == "first_white" and audited["evidence"]["calibration"]["placement_reference_registered"]:
                    plan["notes"].append("会话已有白杯基准。核对其真实来源及首帧、实例与桌面系绑定，保留原测量。")
                else:
                    plan["captures"].append(dict(item, required=True))
        if current["return_accepted"]:
            plan["captures"].append(_item("white_history", kind, "observation",
                "提交覆盖首帧至回桌彩深曝光结束的白杯独立观察记录。",
                "关联原搬箱、桌面、白杯 ID、首次基准及当前画面。"))
        if "process" in current["attachments"]:
            plan["captures"].append(_item("process", kind, "observation",
                "保留双手搬运、放稳再松手与撤手的独立记录。" if task == "05" else
                "保留取回或倾斜、放回与另一杯保护的独立记录。",
                "同次动作、原生调用、实例、前后画面、独立时钟和过程来源。"))
        if "visual" in current["attachments"]:
            plan["captures"].append(_item("visual", kind, "identity",
                "提交同帧原始检测候选和独立实例确认，保留未确认候选。",
                "原图摘要、候选框摘要与序号、实例 ID、独立来源及本次运行、任务、调用。"))
        if "rgbd" in current["attachments"]:
            if "view-config" in current["attachments"]:
                plan["notes"].append("随原始彩深与相机参数提交本次请求所需的 view-config。")
            elif task == "04":
                plan["captures"].append(dict(_REGISTERED_RGBD, phase=kind, required=True))
            else:
                plan["notes"].append("沿用运行方预登记的桌面标定，随本次回件提供原始彩深及相机参数。")
    elif kind == "query_call" and current["feedback"] is not None:
        for field in current["feedback"]["missing"]:
            module, label, minimum = _FEEDBACK[field]
            plan["captures"].append(_item(field, "query_call", module, f"{label}。{minimum}",
                                          "原 V6 调用、原生调用、目标实例、时钟及来源标识。",
                                          fields=(field,), missing="继续查原调用，保持未决。"))
    elif kind == "paused":
        reason = current["reason"]
        if reason == MISSING_WATER_REGION:
            plan["captures"].extend(dict(row, required=True) for row in _STEPS["01", "seats"] if row["phase"] == "paused")
        elif reason == OLD_TABLE_BUSY:
            plan["notes"].append("保持等待。确认长桌释放后再按原暂停进入新观察，并沿用演示桌就绪参照。")
        else:
            plan["notes"].append("保持暂停，先核对本次冲突或原回件。")
    if kind != "simulation_complete":
        plan["notes"].extend(row["next"] for row in audited["findings"] if row["code"] == "module_profile")
    return plan


def capture_plan(folder=None, *, expect=None, task=None):
    """Return chain-wide cards or original inputs scoped to one saved request."""
    if folder is not None and task is not None:
        raise ValueError("choose a task or a saved run")
    if folder is None and expect is not None:
        raise ValueError("expect requires a saved run")
    if task is not None and task not in GOALS:
        raise ValueError("unknown 619 task")
    report = dict(schema="619-capture-plan/1", scope="five_chain_plan", shared=[*_SHARED, _REGISTERED_RGBD],
                  evidence_basis=["scene_memory/v6_observation.py", "scene_memory/v6_field_check.py",
                                  "scene_memory/v6_feedback.py", "scripts/rehearse_619_runtime.py"],
                  execution_authorized=False, physical_result_verified=False)
    if folder is not None:
        report.update(_session_plan(folder, expect))
        report["shared"] = [_SHARED[0]]
    else:
        report["chains"] = [_chain(key) for key in ((task,) if task is not None else GOALS)]
    return deepcopy(report)


def _table(lines, captures):
    if not captures:
        return
    lines += ["|阶段 / 责任模块|最低原始输入|同次关联|必需条件和缺件处理|", "|---|---|---|---|"]
    for item in captures:
        label = "必需" if item["required"] else "条件必需"
        when = ("。" + item["condition"]) if item["condition"] and not item["required"] else ""
        mode = _PHASE.get(item["phase"], "开场登记")
        lines.append(f"|{mode} · {item['module']}|{item['minimum_original']}|{item['binding']}|"
                     f"{label}{when}。{item['if_missing']}|")
    lines.append("")


def review(report):
    """Render the collection cards as compact Chinese Markdown."""
    lines = ["# 619 最小采证清单", "", "按当前请求留存原件与同次关联。以下是离线联调准备，现场来源、执行和物理结果待核。", ""]
    if report["scope"] == "saved_request":
        state = report["current"]
        if state is None:
            lines += ["## 当前会话", ""]
        else:
            scoped = state["scope"]
            lines += [f"## {report['task']} · 第 {state['step']} 步 · {_PHASE.get(state['kind'], state['kind'])}", "",
                      f"运行 `{report['run_id']}` · 调用 `{scoped.get('call_id', '—')}` · 摘要 `{report['head']}`", ""]
            anchor = state.get("clarification_anchor") or {}
            if anchor:
                lines.extend([f"暂停原画面 `{anchor['frame_id']}` · 前序动作 `{anchor['after_call']}`", ""])
            if scoped.get("after_call"):
                lines.extend([f"前序动作 `{scoped['after_call']}`", ""])
            if state.get("minimum_frame_seq") is not None:
                lines.extend([f"新帧序号至少为 `{state['minimum_frame_seq']}`。", ""])
            if state.get("reason"):
                lines.extend([f"当前原因 `{state['reason']}`。", ""])
        _table(lines, report["captures"])
        for module, fields in report["field_groups"].items():
            lines.append(f"- {module}　{'、'.join(fields)}")
        if report["carried_fields"]:
            lines.append("- 从同次已保存记录读取　" + "、".join(report["carried_fields"]))
        lines.extend(f"- {note}" for note in report["notes"])
        return "\n".join(lines).rstrip() + "\n"
    lines += ["## 各链共用", ""]
    _table(lines, report["shared"])
    for chain in report["chains"]:
        lines += [f"## {chain['task']} {chain['name']}", ""]
        for step in chain["steps"]:
            lines += [f"### {step['name']}", ""]
            _table(lines, step["captures"])
            for action in step["actions"]:
                captions = "、".join(_FEEDBACK[field][1] for field in action["required_feedback"])
                lines.append(f"- `{action['skill']}` 出现实际调用时需保留 {captions}。")
            lines.append("")
        lines.extend(f"- {branch}" for branch in chain["branches"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
