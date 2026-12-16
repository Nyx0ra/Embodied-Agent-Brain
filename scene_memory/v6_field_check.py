"""Read-only field evidence inventory for the active step of a 619 run."""

import sqlite3

from . import v6_runtime as runtime
from .v6_import import import_log
from .v6_log import MISSING_WATER_REGION, OLD_TABLE_BUSY


_PROFILE_KEYS = {
    "01": ("layout", "regions"),
    "02": ("tables",),
    "03": ("desk", "mat", "desk_id", "objects"),
    "04": ("home", "tables"),
    "05": ("desk", "mat", "desk_id"),
}
_ACTIVE_PROFILE_KEYS = {
    ("01", "seats"): ("layout",), ("01", "water"): ("layout", "regions"),
    ("02", "layout"): ("tables",), ("02", "clear"): ("tables",),
    ("03", "drawer"): ("objects",), ("03", "discard"): ("objects",),
    ("03", "box"): ("objects", "mat", "desk", "desk_id"),
    ("04", "retrieve"): ("tables",), ("04", "demo"): ("tables",),
    ("05", "shelf"): (), ("05", "box"): ("mat",), ("05", "stage"): ("desk", "desk_id"),
}
_MODULE = {
    "observation": "现场感知与独立观察", "identity": "大脑场景与对象绑定",
    "geometry": "空间几何与相机标定", "execution": "技能执行与控制交接",
    "navigation": "导航与定位", "permission": "现场操作负责人",
    "history": "大脑任务记忆与独立核验", "host": "实际宿主与 Planning",
}
_STEP_CHECK = {
    ("01", "seats"): "核对椅和水瓶实例、入口通道与桌心，以及最后一椅是否阻断补水。",
    ("01", "water"): "用原澄清对应的水区，逐瓶核对不同实例、放稳和桌心通道。",
    ("02", "layout"): "用同一观察方向核对参照桌、演示桌与四只杯的独立身份和槽位。",
    ("02", "clear"): "拍清长桌占用，保留演示桌从就绪起未改变的独立过程记录。",
    ("03", "drawer"): "核对原碗、抽屉开度、入屉位置和撤手后的稳定状态。",
    ("03", "discard"): "同次绑定纸盒、垃圾桶和大箱，核对脚踏、开盖、投放、松踏与闭盖。",
    ("03", "box"): "核对原箱离桌、完整落垫和回桌停稳后可见的设备与遮挡区。",
    ("04", "retrieve"): "分清原桌、长桌和小桌，核对借出、留桌和取回的杯子身份及杯内状态。",
    ("04", "demo"): "核对指定空杯对碗倾斜、放回及保护杯未移动。",
    ("05", "shelf"): "核对任务碗、层架、撤手与稳定状态，保留白杯动作前基准。",
    ("05", "box"): "将箱、垫和控制回件绑定到同一次搬箱调用。",
    ("05", "stage"): "在回桌停稳后检查原遮挡区、线缆、双杯、桌心位置、朝向和抓取净空。",
}
_FEEDBACK = {
    "control_accepted": ("execution", "控制接收", "提交该调用接收控制的原始回件和时间区间。"),
    "grasp": ("execution", "抓持", "提交目标实例与该调用绑定的抓持回件。"),
    "arrived": ("navigation", "到站", "提供原导航目标、唯一匹配的终态和实测最终位姿，核对站位、地图版本及时间。"),
    "release": ("execution", "释放", "提交同次释放回件，独立效果帧另行核对物体终态。"),
    "skill_result": ("host", "技能终态", "提供原调用的执行器开始和结束记录、终态及绑定。超时仍按原调用查证。"),
    "StopMove": ("execution", "停止移动", "提供 StopMove 成功回件及同次时间区间。"),
    "BalanceStand": ("execution", "平衡站立", "提供 BalanceStand 成功回件及同次时间区间。"),
    "control_released": ("execution", "释放控制", "提供该调用释放控制的原始回件。"),
    "receiver_accepted": ("execution", "接回控制", "提供接收方确认及时间区间，保留原调用身份。"),
}
_LABEL = {
    "blocked": "检查受阻", "awaiting_input": "当前待补", "paused": "暂停",
    "rehearsal_complete": "离线演练完成", "interface_accepted": "接口已接收",
    "unproven": "来源待核", "missing": "当前缺项", "failed": "已记录失败", "unknown": "待查终态",
}


def _finding(code, status, module, reason, next_step, fields=(), **details):
    return dict(code=code, status=status, module=_MODULE[module], reason=reason,
                next=next_step, fields=list(fields), **details)


def _evidence(task, state, result):
    settings = state["guard_config"]
    mapping = {call: native for native, call in settings.get("native_calls", {}).items()}
    verified = result["verified"]
    actions = []
    for call, entry in settings.get("execution_feedback", {}).items():
        records = entry["records"]
        terminal = [r for r in records if r["kind"] == "skill_result"]
        arrivals = [r for r in records if r["kind"] == "arrived"]
        actions.append(dict(call_id=call, native_call_id=mapping.get(call),
                            skill=records[0]["skill"] if records else None,
                            terminal=[{k: row[k] for k in ("status", "reason", "verified", "source_ref") if k in row}
                                      for row in terminal],
                            arrival=[{k: row[k] for k in ("status", "verified", "source_ref", "station_id", "frame_id",
                                                           "map_version", "measured", "final_pose") if k in row}
                                     for row in arrivals],
                            records=[{k: row[k] for k in ("kind", "status", "reason", "verified", "source_ref") if k in row}
                                     for row in records],
                            effect_in_rehearsal=call in verified))
    profile = settings.get("module_profile")
    calibration = dict(placement_reference_registered=settings.get("placement_policy") is not None,
                       clock_alignment_registered=bool(profile and profile.get("alignment")),
                       desk_input_accepted="desk_before" in settings,
                       desk_return_accepted="desk_arrival" in settings,
                       field_verified=False)
    return dict(source_status="unproven", transport_session=state.get("session"),
                profile=dict(status="interface_accepted" if profile else "missing",
                             registered_keys=sorted(profile or {}),
                             required_for_chain=["session_id", "clock_id", "robot_id", "tools", *_PROFILE_KEYS[task]]),
                calibration=calibration, sensor_captures=settings.get("sensor_captures", {}),
                process_evidence=settings.get("process_evidence", {}),
                white_history=settings.get("white_history"),
                desk_return_rows=settings.get("desk_return_rows", []),
                observation_checks=state["guard_checks"],
                observation_counts={kind: sum(row["event"] == kind for row in state["log"])
                                    for kind in ("observation", "observation_rejected")},
                actions=actions, completed_goals=result["completed"], verified_effect_calls=verified)


def _current(result):
    packet, preflight = result["packet"], result["preflight"]
    observation = preflight["observation"] or {}
    request = observation.get("request", packet["request"])
    active = result["feedback"]["scope"] if result["feedback"] is not None else request
    return dict(step=result["step"], kind=request["kind"], scope={k: active[k] for k in
                ("task_id", "call_id", "subgoal_id", "scene_version", "after_call", "skill", "target") if k in active},
                reason=request.get("reason") or observation.get("prior_reason"),
                fields=request.get("fields", []), minimum_frame_seq=observation.get("minimum_frame_seq"),
                previous_unknown=observation.get("previous_unknown", []),
                clarification_anchor=packet.get("clarification_anchor"),
                attachments=packet.get("attachments", []), feedback=result["feedback"],
                return_missing=packet.get("return_missing", []),
                return_accepted=packet.get("return_accepted", False),
                missing_local_services=preflight["current"]["missing"],
                prerequisites=preflight["prerequisites"])


def _active(task, current, result):
    findings = []
    kind = current["kind"]
    if current["return_missing"]:
        return [_finding("return_trip", "awaiting_input", "navigation", "原搬箱动作已核验，等待回桌和停稳。",
                         "只补后续原始记录，停稳前不采图。", current["return_missing"])]
    if kind in ("observe", "verify_effect"):
        observation = result["preflight"]["observation"]
        goal = current["scope"]["subgoal_id"]
        step = _STEP_CHECK[task, goal]
        mode = "等待关联原动作的独立终态新帧。" if kind == "verify_effect" else "等待当前请求绑定的新观察。"
        for source, fields in observation["sources"].items():
            if task == "05" and ("return-trip" in current["attachments"] or current["return_accepted"]):
                # The module adapter reads these from the saved box call and
                # its confirmed handoff. No second receipt should be requested.
                carried = ["box_call_id", "receiver_accepted"]
                if current["return_accepted"]:
                    carried.extend(["returned_to_desk", "settled_at_desk"])
                derived = [key for key in fields if key in carried]
                if derived:
                    findings.append(_finding(source, "interface_accepted", source, "从本次搬箱调用和交接记录读取。",
                                             "沿用原调用，无需重发。", derived))
                    fields = [key for key in fields if key not in derived]
                if not fields:
                    continue
            retry = [key for key in fields if key in current["previous_unknown"]]
            reason = mode if not retry else mode + "上一帧未给出 " + "、".join(retry) + "。"
            findings.append(_finding(source, "awaiting_input", source, reason, step, fields))
        for need in current["prerequisites"]:
            findings.append(_finding(need, "missing", "geometry", "当前调用尚无绑定的动作前白杯基准。",
                                     "提交动作前同一白杯的实例、画面、桌面系、位姿与误差。后续帧不能补作基准。"))
        if current["return_accepted"]:
            findings.append(_finding("white_history", "awaiting_input", "observation", "回桌后须复核白杯保护过程。",
                                     "用独立记录覆盖首次白杯基准至本次回桌曝光，白杯移动须暂停。", ("white_history",)))
        if "process" in current["attachments"]:
            findings.append(_finding("process", "awaiting_input", "observation", "本次效果还需独立的过程证据。",
                                     "提供原动作、实例、前后帧和时钟对应的过程记录。", ("process",)))
        if "visual" in current["attachments"]:
            findings.append(_finding("visual", "awaiting_input", "identity", "当前请求需核对同帧视觉候选。",
                                     "提交原始检测帧与独立实例确认。保留未确认候选及占位观察。", ("visual",)))
        if "rgbd" in current["attachments"] and "view-config" not in current["attachments"]:
            findings.append(_finding("rgbd_calibration", "awaiting_input", "geometry",
                                     "当前请求需使用运行方已登记的桌面标定。",
                                     "提供彩色图、原深度图、相机参数与同次配准、曝光及实例依据。沿用已登记标定。",
                                     ("rgbd", "view")))
        elif task == "05" and goal == "stage":
            findings.append(_finding("rgbd_calibration", "awaiting_input", "geometry", "当前桌面核验须复核原始彩深与标定。",
                                     "提交同次彩色图、深度图、相机参数和各自曝光时间，核对桌面坐标与配准。",
                                     ("rgbd", "config")))
        if ("return-trip" in current["attachments"] or
                (task == "05" and goal == "stage" and kind == "observe" and not current["return_accepted"])):
            findings.append(_finding("return_trip", "awaiting_input", "navigation", "需要绑定原搬箱调用的回桌和停稳依据。",
                                     "提供回桌导航终态、实测位姿及该次 StopMove/BalanceStand 回件。", ("return_trip",)))
    elif kind == "query_call" and current["feedback"] is not None:
        for name in current["feedback"]["missing"]:
            module, label, next_step = _FEEDBACK[name]
            findings.append(_finding(name, "awaiting_input", module, f"原调用尚无合格的{label}回件。", next_step, (name,)))
    elif kind == "paused":
        reason = current["reason"]
        if reason == MISSING_WATER_REGION:
            findings.append(_finding("water_region", "paused", "permission", "水瓶放置区域未确认。",
                                     "沿用暂停时的任务、原调用与画面关联提交澄清，随后用新帧核对选区。"))
        elif reason == OLD_TABLE_BUSY:
            findings.append(_finding("old_table_in_use", "paused", "observation", "长桌仍在使用。",
                                     "等待释放，复核当前占用及演示桌从就绪起的独立过程。"))
        else:
            findings.append(_finding("host_pause", "paused", "host", "宿主保留当前暂停。",
                                     "按原调用核对暂停原因及该次证据，保持暂停直到相应条件得到确认。",
                                     source_reason=reason))
    return findings


def _failures(evidence, saved, preview):
    failures, seen = [], set()

    def add(call, row, origin):
        if row.get("status") not in ("failed", "unknown") and "status" in row:
            return
        kind, reason = row["kind"], row.get("reason")
        key = (call, kind, row.get("source_ref"), reason)
        if key in seen:
            return
        seen.add(key)
        module = _FEEDBACK.get(kind, ("host",))[0]
        if row.get("status") == "unknown":
            failures.append(_finding(kind, "unknown", module, "回件中的终态仍未知。",
                                     "用原调用查询后续终态，保留未知回件。", call_id=call, source_reason=reason,
                                     origin=origin))
        else:
            failures.append(_finding(kind, "failed", module, "回件或校验保留了失败记录。",
                                     "核对原回件和失败区间，保留控制状态与同次终态。", call_id=call, source_reason=reason,
                                     origin=origin))

    for action in evidence["actions"]:
        for record in action["records"]:
            add(action["call_id"], record, "stored")
    for row in evidence["observation_checks"]:
        if row["verdict"] is False:
            failures.append(_finding("observation_conflict", "failed", "observation", "同次观察或效果判据记录冲突。",
                                     "核对该帧、对应动作与独立的对象或时序依据。", call_id=row["call_id"],
                                     source_reason=row["reason"], origin="stored"))
    for origin, batches in (("stored", saved), ("dry_run", preview)):
        for item in batches:
            receipt = item.get("receipt") or {}
            for row in receipt.get("failures", []):
                add(receipt.get("call_id"), row, origin)
    return failures


def check_field(folder, path=None, *, expect=None):
    """Read the current session and optionally validate a candidate JSONL prefix in memory."""
    findings = []
    report = dict(schema="619-field-check/1", task=None, run_id=None, head=None, status="blocked",
                  current=None, candidate_current=None, findings=findings, evidence=None, import_preview=None,
                  execution_authorized=False, physical_result_verified=False)
    try:
        stored = runtime.status(folder, expect=expect)
        task = stored["preflight"]["task"]
        report.update(task=task, run_id=stored["packet"]["run_id"], head=stored["head"], current=_current(stored))
        with runtime._db(folder) as db:
            port, _, _, _ = runtime._restore(db, stored["head"])
            report["evidence"] = _evidence(task, port.run.state, stored)
            saved = [row for row, _ in runtime._records(db, stored["head"]) if (row["receipt"] or {}).get("failures")]
    except (OSError, ValueError, sqlite3.Error) as exc:
        findings.append(_finding("owner_history", "blocked", "host", "无法一致读取运行方会话。",
                                 "核对会话目录与最新摘要后重新读取，保留原会话。", source_reason=str(exc)))
        return report

    evidence = report["evidence"]
    findings.append(_finding("source_provenance", "unproven", "host", "本检查只能确认离线接口接收和关联，原始现场来源待核。",
                             "提供同次原始记录、可追溯来源和独立物理终态。"))
    selected = stored
    preview_rows = []
    if path is not None:
        preview = import_log(folder, path, expect=report["head"], dry_run=True)
        report["import_preview"] = {k: preview[k] for k in ("status", "validated", "skipped", "simulated_head", "error")}
        if preview["current"] is not None and preview["initial_head"] == report["head"]:
            selected = preview["current"]
            report["candidate_current"] = _current(selected)
            preview_rows = preview["rows"]
        if preview["error"] is not None:
            error = preview["error"]
            source = {"return_trip": "navigation", "arrival": "navigation", "rgbd": "geometry",
                      "view": "observation"}.get(error["field"].split(".")[0].split("[")[0], "host")
            findings.append(_finding("import_line", "blocked", source, "待导入日志在此行受阻，预检未写入会话。",
                                     "核对该行与原始附件和当前调用范围，保留前缀与失败原因。",
                                     (error["field"],), line=error["line"], source_reason=error["reason"]))

    current = _current(selected)
    if current["kind"] != "simulation_complete":
        needed = _ACTIVE_PROFILE_KEYS.get((task, current["scope"].get("subgoal_id")), ())
        if current["scope"].get("skill") == "retrieve_cup":
            needed = (*needed, "home")
        elif current["reason"] == MISSING_WATER_REGION:
            needed = (*needed, "regions")
        profile_missing = [k for k in ("session_id", "clock_id", "robot_id", "tools", *needed)
                           if k not in evidence["profile"]["registered_keys"]]
        if profile_missing:
            findings.append(_finding("module_profile", "missing", "host", "会话未登记完整的现场模块绑定。",
                                     "由运行方对照现场会话、时钟、已注册技能和本站场景配置。", profile_missing))
    findings.extend(_active(task, current, selected))
    failures = _failures(evidence, saved, preview_rows)
    findings.extend(failures)
    report["status"] = ("blocked" if any(row["status"] == "blocked" for row in findings) else
                        {"simulation_complete": "rehearsal_complete", "paused": "paused"}.get(current["kind"], "awaiting_input"))
    return report


def review(report):
    """Render the report for the owner without implying physical acceptance."""
    label = "日志预检" if report["import_preview"] is not None else "已保存会话"
    lines = ["# 619 现场证据检查", "", f"任务 {report['task'] or '未知'} · {label} · {_LABEL[report['status']]}", "",
             "本地只读检查。实物结果和现场来源仍需用同次原件与独立终态核验。", ""]
    for title, state in (("已保存进度", report["current"]), ("待导入日志的预检进度", report["candidate_current"])):
        if state is not None:
            scope = state["scope"]
            lines.append(f"- {title}　第 {state['step']} 步 · `{state['kind']}` · {scope.get('call_id', '无挂起调用')}")
    active = report["candidate_current"] or report["current"]
    if active and active["missing_local_services"]:
        lines.append("- 离线入口未注册的本地服务为 " + "、".join(active["missing_local_services"])
                     + "。现场服务是否可用仍待确认。")
    evidence = report["evidence"]
    if evidence is not None:
        lines.append(f"- 已存 {evidence['observation_counts']['observation']} 次合约内观察，"
                     f"{len(evidence['verified_effect_calls'])} 次离线效果核验。动作和原生回件逐次记录见 JSON。")
    lines += ["", "|状态|建议责任模块|当前证据或缺项|补件方式|", "|---|---|---|---|"]
    for item in report["findings"]:
        fields = "、".join(f"`{key}`" for key in item["fields"])
        context = (f"第 {item['line']} 行　" if item.get("line") else "") + item["reason"]
        context += f" {fields}" if fields else ""
        if item.get("source_reason"):
            reason = str(item["source_reason"]).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
            context += f" 原因 `{reason}`。"
        if item.get("origin") == "dry_run":
            context = "待导入日志　" + context
        lines.append(f"|{_LABEL[item['status']]}|{item['module']}|{context}|{item['next']}|")
    return "\n".join(lines) + "\n"
