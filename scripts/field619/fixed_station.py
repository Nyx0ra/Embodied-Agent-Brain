"""Explicit operator entry. No service, firmware, socket or sensor activity on import."""
from hashlib import sha256
import json
from contextlib import suppress
import os
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep, time_ns
from uuid import uuid4

from scene_memory.fixed_guard import FixedGuard
from scene_memory.v6_log import _require, digest
from .fixed_client import ExistingSkillOwner, OriginalClient, connected_stream
from .fixed_service import compose_receiver, original_modules, reviewed_files
from .fixed_window import StationWindow, _load, _mark, _private, cancel_unused, next_window
from .station_check import verify


def _interactive_line(prompt):
    """No default choice, environmental approval, script input, or carry over."""
    _require(sys.stdin.isatty() and sys.stdout.isatty() and os.tcgetpgrp(0) == os.getpgrp(),
             "interactive_station_required")
    import termios
    # A line typed into the inactive terminal must not accept its next prompt.
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    return input(prompt).strip()


def _agree(prompt, text):
    head, _, ref = text.rpartition(" ")
    if head and ref.startswith(("window-", "transfer-")):
        # Keep the original in view and in every journal. Only shorten the
        # typing challenge, never the ID supplied to the host or a skill.
        prompt += "\n原号 " + ref
        text = head + " " + ref.split(".", 1)[0][-8:]
    _require(_interactive_line(f"{prompt}\n确认请输入 {text}，其他输入停止 > ") == text,
             "operator_confirmation_required")


def _decision(record, stage, prompt, text):
    """No automatic acceptance, alternate input or fallback on dismissal."""
    if record.get("grasp_method") == "side":
        prompt = "杯身侧抓 · 核对水平进退与侧向净空。\n" + prompt
    panel = record.get("panel")
    if panel is None:
        return _agree(prompt, text)
    from .fixed_viewer import confirm_step
    _require(os.environ.get("DISPLAY") and sys.stdin.isatty() and sys.stdout.isatty()
             and os.tcgetpgrp(0) == os.getpgrp() and panel["hand"] in ("left", "right")
             and panel["noun"] in ("cup", "bowl") and record["purpose"] in ("observe", "transfer"),
             "interactive_station_required")
    mode = "真实移放" if record["purpose"] == "transfer" else "无发送"
    scope = f'{mode} · {record["operator"]} · {panel["hand"]} {panel["noun"]}'
    _require(confirm_step(stage=stage, ref=record["ref"], notice=f"{scope}\n{prompt}\n{text}") is True
             and os.tcgetpgrp(0) == os.getpgrp(), "operator_confirmation_required")


def _keeper_confirmation(record, step):
    operator, ref = record["operator"], record["ref"]
    if step == "reserve":
        _decision(record, "核对停止页并预留资源", "请确认本轮停止页编号一致、按钮已加载。需另获现场许可。确认原 Web 已交接，其他运动入口与机载直控已隔离。"
               "将占用控制资源并执行原健康检查，含共享相机、机载登录检查和运动模式核查。",
               f"{operator} RESERVE {ref}")
    else:
        _require(step == "takeover", "unexpected_keeper_step")
        _decision(record, "待机启桥", "此步将通过原机载登录入口另查导航进程，然后启动待机桥并使用相机，真实抓取执行时才接管双臂和腰部。确认本次已获许可，平台处于原厂常规运控，"
               "空手站稳、净空、急停与安全接管可用。异常时停止后续动作，持物时不可自行退出原桥。",
               f"{operator} TAKEOVER {ref}")


def _operator_record(trial, action, window, *, holding=None, returned=False):
    row = dict(**trial.child(action), operator=window.operator, clock_id=trial.meta["clock_id"],
               source="operator_visual_review", state_ref="state-" + uuid4().hex, activity="idle",
               standing_confirmed=True, workspace_clear=True, sole_operator=True,
               handoff="returned" if returned else "confirmed",
               hand_state="empty" if returned or action == "grasp" else "holding")
    if returned:
        row.update(observed_monotonic_s=monotonic())
    else:
        row.update(bridge_ref=window.bridge_ref)
        if action == "place":
            _require(holding and len(trial.receipts) == 1, "fresh_holding_confirmation_required")
            row.update(holding_after_call_id=trial.receipts[0]["call_id"], holding_ref=holding)
    return row


def _placement_photo(window, trial):
    """Best effort, only when specifically approved. Preserve the normal exit path on camera errors."""
    from scene_memory.fixed_observation import capture_placement_photo

    def check():
        return (trial.managed is window and window.request["purpose"] == "transfer"
                and trial.stage == "handoff" and window.receiver.bindings.guard.phase == "handback"
                and window.controllers() == [] and not os.path.lexists(window.folder / "exit.json"))

    try:
        capture_placement_photo(trial.camera, held=trial.views[1], place=trial.receipts[1], check=check)
    except Exception as exc:
        # A diagnostic failure cannot confirm an outcome, trigger a retry or prevent handback.
        print("放后补图未完成，保留原件，不重试。", type(exc).__name__, flush=True)
    else:
        print("已保存放后补图，仍需交还后第三张图及独立复核。", flush=True)


def _move_once(window, run, client, owner, confirm, *, placement_photo=False):
    """Future approved physical use only. Never select or retry after an exception."""
    trial = run.adapter.trial
    for action in ("grasp", "place"):
        child = trial.child(action)
        if action == "place":
            _require(trial.stage == "view2" and len(trial.receipts) == 1
                     and trial.receipts[0]["invocation_ref"] == trial.child("grasp")["invocation_ref"],
                     "original_grasp_receipt_required")
            side = run.cup_destination()
            direction = {"left": "体验者左侧", "right": "体验者右侧", None: ""}[side]
            if side:
                trial.camera.cup_destination = direction
            confirm((f"仅放至{direction}，方向不清请取消。" if side else "") + "独立目视确认原手稳定持同一个容器、原桥未换、同桌落区清空。"
                    "放下后保持现场不变，等第三张图留存再复位。"
                    "新画面点击将提交本次真实放置，成功后将平滑交还原厂运控，注意双臂回落。无法确认则停止并保持。",
                    ("PLACE-" + side.upper() + " " if side else "PLACE ") + child["invocation_ref"])
            holding = "holding-" + uuid4().hex
        else:
            confirm("确认空手、站稳、手侧和同一空容器。新画面点击将提交一次真实抓取并允许原桥平滑接管双臂和腰部。",
                    "GRASP " + child["invocation_ref"])
            holding = None
        op = _operator_record(trial, action, window, holding=holding)
        selected = run.select(action=action, operator_record=op, review_ref="selection-" + uuid4().hex)
        run.deliver(selected, client=client, owner=owner)
        _require(trial.receipts[-1]["invocation_ref"] == child["invocation_ref"]
                 and trial.receipts[-1]["native_completed"] is True, "action_outcome_unknown")
    _require(trial.stage == "handoff", "incomplete_place")
    if placement_photo is True:
        _placement_photo(window, trial)
    print("抓放回执已齐，请保持现场，先不复位。A 等待 B。现场核实已放稳、撤手、空手、无待决动作且可安全交还，才可按原规程退桥。", flush=True)
    window.wait_for_bridge(exiting=True)
    confirm("已核原桥归零退出。核实本人已接手、空手、站稳和净空。"
            "此步还要核第三视图和资源释放。请先不要移动容器或相机。",
            "EMPTY " + window.ref)
    run.handback(_operator_record(trial, "place", window, returned=True))
    _require(window.released and run.stage == "returned", "station_release_unconfirmed")
    print("交还后第三张图已保存，资源已释放。", flush=True)
    return run.inspect()


def _host(window, confirmation):
    from agent_v1.external import ControllerLease
    from .fixed_run import console_observers, open_fixed_run, _stopped

    window.preflight()
    client = OriginalClient.workstation()
    operator, noun, hand = (confirmation[k] for k in ("operator", "noun", "hand"))
    live = window.request["purpose"] == "transfer"
    sample = confirmation.get("cup_sample")
    goal = confirmation.get("cup_goal")
    method = confirmation.get("method", "auto")
    _require(method == window.request.get("grasp_method", "auto")
             and (method == "auto" or (method == "side" and noun == "cup"
                  and (goal if live else sample) is not None)), "station_grasp_method_changed")
    _require(sample is None or (not live and noun == "cup"), "cup_comparison_is_observation_only")
    frame, inventory = console_observers(window.folder, window.ref, noun, operator,
                                         physical_submission=live, cup_sample=sample, cup_goal=goal)
    receiver = window.receiver
    run = open_fixed_run(window.folder, enabled=True, run_id=window.ref, task_id="fixed", noun=noun, hand=hand,
                         method=method, frame_for=frame, inventory_for_frame=inventory, lease=ControllerLease(),
                         active_controllers=window.controllers, station_exclusion=receiver.bindings.guard,
                         cup_sample=sample, cup_goal=goal)
    try:
        pending = run.request_approval(comparison_only=confirmation.get("comparison_only", False))
        if sample is not None:
            print("样板和当前杯位", run.comparison, flush=True)
            if pending is None:
                _require(run.stage == "comparison_only" and run.adapter.trial is None and not live,
                         "cup_comparison_incomplete")
                return dict(status="comparison_only", comparison=run.comparison, sent=False,
                            reason=run.comparison["reason"],
                            execution_authorized=False, physical_result_verified=False)
        print("当前模式", window.request["purpose"], operator, noun, hand, method, flush=True)
        explanation = ("Agent 核验样板为体验者左侧，当前杯居中，选择右手侧抓。"
                       "请核实桌面、相机方位与样板一致，仍为同一只轻质空杯。后续只确认建议点，不用框选。"
                       if confirmation.get("automatic") else "")
        _decision(window.request, "宿主审批", explanation + "核对本人、目标、手侧和本次审批范围。"
                  + ("下一步另行确认实际抓取。" if live else "随后开始无发送选点。"), pending["approval_id"])
        run.approve(pending["approval_id"], True, operator=operator)
        print("宿主原号及检查点", window.ref, run.checkpoint, flush=True)
        if live:
            owner = ExistingSkillOwner(run, bindings=receiver.bindings, web_server=receiver.web,
                                       skills_server=receiver.skills)
            def confirm(prompt, text):
                stage = {"GRASP": "真实抓取并接管", "PLACE": "持物确认与真实放置", "EMPTY": "退出后确认本人已接手"}
                return _decision(window.request, stage[text.split()[0].split("-")[0]], prompt, text)

            return _move_once(window, run, client, owner, confirm,
                              placement_photo=confirmation.get("placement_photo", False))
        # A separate object, no owner and no skill socket. There is no
        # transition to a physical run, even after a successful click.
        op = _operator_record(run.adapter.trial, "grasp", window)
        selected = run.select(action="grasp", operator_record=op, review_ref="selection-" + uuid4().hex)
        packet = client.stop_before_write(selected)
        state = _stopped(run)
        _require(state["stopped_before_first_write"] and state["client_connection"] == "intercepted"
                 and state["query"] is None and state["invocation_ref"] == packet["invocation_ref"]
                 and state["reason"] == "stopped_before_first_write", "no_send_unconfirmed")
        state.update(remaining_frame_ms=round((packet["frame_deadline_s"] - packet["at_write_s"]) * 1000, 2))
        if run.comparison is not None:
            state["comparison"] = run.comparison
        print("已在抓前截断，不进行放置。", flush=True)
        return state
    except BaseException:
        if run.stage == "external":
            run.pause("operator_window_interrupted")
        print("暂停，只查原号。", run.checkpoint, flush=True)
        raise


def _wait_perception(receiver):
    """Wait for the stock loader, before reserving a bridge or acquiring a frame."""
    end = monotonic() + 150
    session = receiver.app.session
    while True:
        _require(not receiver.web.should_exit and not session.stop.is_set(), "perception_start_interrupted")
        status = session.perception.status
        if status == "就绪":
            return
        _require(status == "加载模型", "stock_perception_load_failed")
        _require(monotonic() < end, "stock_perception_load_timeout")
        sleep(.1)


def _console(window, confirmation):
    web = window.receiver.web
    end = monotonic() + 15
    while not web.started:
        _require(not web.should_exit and monotonic() < end, "guarded_web_not_ready")
        sleep(.05)
    window.check_receiver()
    if window.request["purpose"] == "transfer":
        _wait_perception(window.receiver)
        window.check_receiver()
        print("原感知模型已就绪。", flush=True)
    print("本轮模式", window.request["purpose"], "编号", window.ref, "目录", window.folder, flush=True)
    print("本机软件停止页 http://127.0.0.1:18766/fixed-stop ，先核编号并保留此页。", flush=True)
    print("A 正在等待 B 启动待机桥。现在不要在 A 输入。", flush=True)
    window.wait_for_bridge(exiting=False)
    summary = ""
    try:
        prefix = ("Agent 将自动核对两张桌面图。请确认固定视角未变，桌上只有同一只直立浅蓝空杯。"
                  if confirmation.get("automatic") else "")
        _decision(window.request, "开始两次核图", prefix + "原桥已就绪。请核对唯一操作、"
               "急停、空手、站稳和净空。接下来保存本次获准的观察，审批前最多核对两张画面。",
               "OBSERVE " + window.ref)
        state = _host(window, confirmation)
        if window.request["purpose"] == "observe" and confirmation["noun"] == "cup":
            # Save the comparison only after the trial has stopped. The
            # original operator click and RGB-D remain the source of truth.
            _mark(window.folder, "cup-review.json", dict(ref=window.ref, sent=False, result=state))
        if state.get("status") == "comparison_only":
            summary = state["comparison"]["message"] + " 本轮仅比较，未测发送时效。"
        elif state.get("stopped_before_first_write") is True:
            summary = f'抓前截断，剩余 {state["remaining_frame_ms"]} 毫秒。未执行移放。'
        print(json.dumps(state, ensure_ascii=False, allow_nan=False), flush=True)
    except Exception as exc:
        # Only the permanently unsendable branch may finish after a rejected
        # observation. The keeper still checks its own copy and all receipts.
        if (window.request["purpose"] != "observe" or not (window.folder / "attached.json").is_file()
                or window.receiver.bindings.guard.phase not in ("new", "hold", "grasp")):
            raise
        window.receiver.bindings.guard.fail_closed("observation_incomplete")
        code = str(exc)
        reason = (code if type(exc) is ValueError and code.isascii() and code.isidentifier()
                  and len(code) <= 80 else type(exc).__name__)
        _mark(window.folder, "observation-failed.json",
              dict(ref=window.ref, error=type(exc).__name__, reason=reason, at=time_ns()))
        window.controllers()
        summary = "观察未通过，保留原号，禁止继续抓放。" + reason
    if window.request["purpose"] == "observe":
        print(summary, flush=True)
        print("A 等待 B，不要输入。核实未提交动作、空手站稳且可安全交还后，在 B 按原规程退桥。", flush=True)
        window.wait_for_bridge(exiting=True)
        _decision(window.request, "无发送交还", summary + "\n已核原桥退出。请确认没有提交动作、双手为空、现场已安全接手。",
               "EMPTY " + window.ref)
        window.observed_return()
    _require(window.released, "incomplete_station_return")


def _selection(line):
    """Keep the original receiver command line identical for both peers."""
    from .fixed_probe import _assertion
    panel = line.startswith("panel ")
    fields = line.removeprefix("panel ").split(maxsplit=4)
    if len(fields) == 5 and fields[3] in ("side", "agent"):
        from .fixed_run import reviewed_sample
        confirmation = _assertion(" ".join(fields[:3]))
        args = fields[4].split(maxsplit=1)
        _require(confirmation["noun"] == "cup" and len(args) == 2 and args[0] in ("observe", "place-like"),
                 "side_requires_cup_sample")
        if fields[3] == "agent":
            _require(panel and confirmation["hand"] == "right", "agent_requires_right_cup_panel")
            sample = reviewed_sample(Path(args[1]), confirmation["operator"], automatic=True)
            confirmation["automatic"] = True
        else:
            sample = reviewed_sample(Path(args[1]), confirmation["operator"])
        confirmation.update(panel=panel, method="side")
        if args[0] == "observe":
            return dict(confirmation, cup_sample=sample), "observe"
        return dict(confirmation, cup_goal=sample), "transfer"
    if len(fields) == 5 and fields[2] == "cup" and fields[3] in ("compare", "place-like"):
        from .fixed_run import reviewed_sample
        confirmation = _assertion(" ".join(fields[:3]))
        sample = reviewed_sample(Path(fields[4]), confirmation["operator"])
        if fields[3] == "compare":
            return dict(confirmation, panel=panel, cup_sample=sample, comparison_only=True), "observe"
        return dict(confirmation, panel=panel, cup_goal=sample), "transfer"
    _require(len(fields) in (4, 5) and fields[3] in ("observe", "transfer"), "explicit_station_purpose_required")
    confirmation, purpose = _assertion(" ".join(fields[:3])), fields[3]
    if fields[3:] == ["transfer", "photo"]:
        confirmation["placement_photo"] = True
    elif len(fields) == 5:
        from .fixed_run import reviewed_sample
        _require(purpose == "observe" and confirmation["noun"] == "cup", "cup_comparison_is_observation_only")
        confirmation["cup_sample"] = reviewed_sample(Path(fields[4]), confirmation["operator"])
    return dict(confirmation, panel=panel), purpose


def _receiver(base, ledger, manifest, reference=None):
    from .fixed_service import require_vacant_endpoints
    _require(Path.cwd() == base / "grasp" and os.environ.get("DISPLAY")
             and os.environ.get("G1_STATE_SOCKET") == str(base / "g1config/.monitor.sock"),
             "local_station_display_and_shared_feedback_required")
    require_vacant_endpoints(base / "grasp")
    _require((base / "g1config/.monitor.sock").is_socket()
             and not (base / "g1config/.monitor.sock").is_symlink(), "shared_monitor_required")
    line = _interactive_line("需另获现场许可。可选前缀 panel 使用本地逐步确认。输入本人代号、手侧、空容器种类、模式。"
                             "observe 仅无发送观察，cup observe 后可附样板照片绝对路径。"
                             "杯身侧抓用 cup side observe 或 cup side place-like，均须附样板绝对路径。"
                             "固定浅蓝杯自动建议用 panel 本人代号 right cup agent observe 或 place-like 加样板绝对路径。"
                             "cup compare 样板绝对路径仅比位置。cup place-like 样板绝对路径为独立真实移杯。"
                             "transfer 需另获一次真实移放许可。仅另获放后补图许可时用 transfer photo > ")
    confirmation, purpose = _selection(line)
    operator = confirmation["operator"]
    notice = ("启动受控 Web 和技能服务，确认旧服务已安全交接、无现存控制流。"
              "需另行明确批准设备、采集和启停。")
    previous = None
    if confirmation.get("method") == "side":
        notice += "本轮指定杯身侧抓，水平伸入、水平退出，不回退到自动抓取。"
    if "cup_goal" in confirmation:
        from .fixed_progress import prior_cup
        previous = prior_cup(ledger, manifest, confirmation)
        notice += "已核上轮样板和版本。确认桌面布局、设备配置及手侧未变，已获准按样板独立移杯。"
    if purpose == "transfer":
        extra = confirmation.get("placement_photo", False)
        if extra:
            notice += "本轮另获许可，放置完成回执后、退桥前留存一次同源 RGB-D 补图。"
        _agree(notice + "另核真实执行、原感知模型、接管和独立记录人。"
               "仅限固定桌前同手一次轻质空容器移放。", f"{operator} START ONE TRANSFER" + (" PHOTO" if extra else ""))
    else:
        _agree(notice + "本轮仅无发送观察。", f"{operator} START observe")
    require_vacant_endpoints(base / "grasp")

    def confirm_review(review):
        notice = ("上次无发送选点超时，退桥时中断。未登记抓放，原桥未发布控制且已退出，未见残余占用。"
                  if review["status"] == "interrupted_selection_timeout" else
                  "上次观察在批准前中断，原记录仍保留。原桥已归零退出，未见抓放调用或残余占用。")
        _agree(notice +
               "仅本人确认已接手、空手站稳、无待决动作，并另获新一轮无发送观察许可时继续。",
               f"{operator} REVIEW {review['ref']}")
        return True

    def confirm_incident(review):
        from .fixed_window import _incident_call
        incident = {
            "interrupted_handoff_after_place": (
                "上次右手侧抓与放置均有完成回执，原桥平滑交还、归零退出。"
                "退出期间桥锁取证中断，未完成宿主交还和第三张验效图。"
                "请核实已人工接手、双手空且无接触。原号保持暂停，禁止续跑或重发。"),
            "interrupted_place_timeout": (
                "上次右手侧抓后已发放置，关节跟踪超时，放置效果未证。"
                "原桥中断后有一次通信告警，随后归零退出。须核实杯已人工取下，双手空且无接触。"
                "原放置保留待查，禁止重发或续跑。"),
            "interrupted_grasp_cancelled_before_place": (
                "上次右手抓取回执完成，现场持物效果未验证，曾登记持物，放置选点取消，未发放置。"
                "须已现场核清杯在桌上、双手空且无接触、原桥归零退出并人工接手。"
                "原号保持暂停，禁止续跑、重发或放置。"),
            "interrupted_grasp_submit": "上次抓取在提交检查时画面过期。原号发送状态未知，禁止重发。",
            "rejected_grasp_admission": "上次抓取已写出，接收检查拒绝，原桥未发布控制。原号保留，禁止重发。",
            "interrupted_grasp_planning_failure": (
                "上次右手抓杯已写出，原技能报告腕部调整余量不足，完成手数为零。"
                "原桥未发布控制。保留中断及全部日志，禁止重发或放置。"),
            "interrupted_grasp_active_record_failure": (
                "上次右手抓杯已接管并发布控制，记录校验中断，原桥随后归零退出。"
                "须确认杯仍在桌上、双手未持物且已安全接手。原号保留，禁止重发或放置。"),
            "interrupted_grasp_receiver_abort": (
                "上次抓取已写出，接收进程中断，未取得回执，受理和完成情况均未知。"
                "原桥未发布控制。原号保持暂停，禁止重发或放置。"),
        }[review["status"]]
        challenge = {"interrupted_place_timeout": "REVIEW-PLACE",
                     "interrupted_handoff_after_place": "REVIEW-HANDOFF"}.get(review["status"], "REVIEW-GRASP")
        _agree(incident +
               "仅在已独立复核原件、人工接手、现场空手站稳、无待决动作，且另获无发送观察许可时继续。"
               f"\n原调用 {_incident_call(review)['invocation_ref']}\n独立清单已匹配 {review['records_sha256']}",
               f"{operator} {challenge} {review['records_sha256'][:12]}")
        return True

    folder = next_window(ledger, purpose=purpose, operator=operator, confirm_review=confirm_review,
                         confirm_incident=confirm_incident, reference=reference)
    try:
        if previous is not None:
            _require(folder.name == previous, "cup_history_changed")
        _serve_once(base, folder, manifest, confirmation, purpose)
    except BaseException:
        with suppress(OSError, ValueError):
            cancel_unused(folder)
        raise


def _serve_once(base, folder, manifest, confirmation, purpose):
    operator = confirmation["operator"]
    panel = ({k: confirmation[k] for k in ("hand", "noun")} if confirmation.get("panel") else None)
    window = StationWindow(folder, operator=operator, manifest=manifest, purpose=purpose, panel=panel,
                           method=confirmation.get("method", "auto"))
    guard = FixedGuard(reservation=window, managed=window, sender=window.peer, listener=window.peer,
                       journal=folder, stream_pair=connected_stream)
    receiver = compose_receiver(base, original_modules(base), guard=guard, peer=window.peer, folder=folder)
    window.receiver = receiver
    done = []

    def console():
        try:
            _console(window, confirmation)
            done.append(True)
            receiver.web.should_exit = True
        except BaseException as exc:
            guard.fail_closed("station_interrupted")
            print("窗口暂停，保留原号。不自动停桥或解锁。", type(exc).__name__, folder, flush=True)
            _mark(folder, "revoked.json", dict(ref=window.ref, reason=type(exc).__name__, at=time_ns()))
            # Keep the original stop page available. The operator owns recovery.
            try:
                cancel_unused(folder)
            except (OSError, ValueError):
                return
            receiver.web.should_exit = True

    with receiver.listening():
        if purpose == "transfer":
            receiver.app.session.start()
        worker = Thread(target=console, name="fixed-operator", daemon=True)
        worker.start()
        try:
            receiver.web.run()
        finally:
            guard.fail_closed("receiver_exiting")
    if (folder / "closed.json").is_file() and _load(folder, "closed.json").get("status") == "never_armed":
        print("已取消，未进入手臂接管。", folder)
        return
    _require(done == [True] and window.released, "station_control_unknown")
    _mark(folder, "closed.json", dict(window=folder.name, status="closed",
          release_sha256=digest(_load(folder, "released.json"))))
    if purpose == "transfer" and confirmation.get("automatic"):
        # Strictly downstream of service exit, release and durable closure.
        # Never backfill the window or turn a failed review into a retry.
        from scene_memory.cup_outcome import review_outcome
        outcome = review_outcome(folder, target=confirmation["cup_goal"]["side"])
        print("同轮图像和回执复核（不代表连续持稳或独立目击）", json.dumps(outcome, ensure_ascii=False),
              flush=True)


def main(argv):
    _require(argv in (["--receiver"], ["--keeper"]) and sys.platform == "linux"
             and all(s.isatty() for s in (sys.stdin, sys.stdout, sys.stderr))
             and os.geteuid() > 0 and os.getpgrp() == os.tcgetpgrp(0), "interactive_station_required")
    home = Path.home()
    os.umask(0o077)
    release = Path(__file__).resolve().parents[2]
    root = home / "agent/station"
    inventory = verify(release)
    _require(release.parent == root and inventory["working_tree_changes"] is False
             and Path(sys.executable).resolve() == (home / "robot/grasp/env/runtime/bin/python").resolve(),
             "unapproved_operator_build")
    manifest = sha256((release / "installed.json").read_bytes()).hexdigest()
    files = reviewed_files(home / "robot")
    ledger = root / "operator-windows"
    if argv[0] == "--receiver":
        _receiver(home / "robot", ledger, manifest, inventory.get("incident_review"))
    else:
        from .fixed_keeper import supervise
        _private(ledger)
        folder = max(ledger.iterdir())
        _private(folder)
        supervise(folder, manifest, release, files, _keeper_confirmation)


if __name__ == "__main__":
    main(sys.argv[1:])
