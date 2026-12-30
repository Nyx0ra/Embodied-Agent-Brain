"""Display the original window verdict without issuing or resuming actions."""
from .fixed_window import _load, _private, _completed_observation, inspect_latest
from scene_memory.fixed_trial import transfer_id
from scene_memory.v6_log import _matches, _require, digest


def previous_scope(folder, report, manifest):
    if report["status"] != "closed" or report.get("observation_failure"):
        return "review_required"
    owner = _load(folder, "receiver.json")
    if owner["manifest"] != manifest:
        return "changed_release"
    if owner["purpose"] == "observe":
        return "cutoff" if _completed_observation(folder) else "no_timing_evidence"
    children = report.get("children", [])
    if (owner["purpose"] == "transfer" and len(children) == 2
            and all(_matches(c, dispatched=True, completed=True) for c in children)
            and _matches(report["original"], receiver_guard="handback_recorded", query=None,
                         arm_handoff_observed=True, last_hand_state="empty")):
        return "prior_transfer"
    return "review_required"


def progress(base, manifest):
    report = inspect_latest(base)
    out = dict(report, status="hold", routine_candidate=None, message="暂停，核对原号和现场，禁止重发。")
    try:
        if report["status"] in ("no_history", "never_armed"):
            return dict(out, status=report["status"], message="无本轮演练证据，先核对现场和版本。")
        if report.get("reason"):
            return out
        folder = base / report["window"]
        _private(folder)
        marks = set(report["markers"])
        if marks.intersection({"interrupted.json", "revoked.json", "stop.request", "lock-backup-hold.json"}):
            if (_matches(report.get("original"), stage="handoff", query=None, receiver_guard="hold")
                    and len(report.get("children", [])) == 2
                    and all(_matches(child, dispatched=True, completed=True) for child in report["children"])):
                return dict(out, phase="handoff_interrupted",
                            message="抓放均有完成回执，交还中断。请核实现场、原桥退出和资源状态。"
                                    "验效未确认，禁止重发或复位。")
            return out
        if report["status"] == "closed":
            scope = previous_scope(folder, report, manifest)
            if scope not in ("prior_transfer", "cutoff"):
                if (scope == "no_timing_evidence" and not report.get("parent")
                        and (folder / "cup-review.json").is_file()):
                    return dict(out, status="closed", previous_scope=scope, phase="comparison_only",
                                message=_cup_result(report, folder) + "本轮仅比较，不提供时效证据。")
                return dict(out, status="closed", previous_scope=scope, message="无同版时效结论，核对差异。")
            parent = report["parent"]
            host = folder / ("host-" + digest([parent["run_id"], parent["task_id"]])[:32])
            _private(host)
            record = _load(host, "host.json")
            owner = _load(folder, "receiver.json")
            trial = folder / transfer_id(parent)
            _private(trial)
            keeper = _load(folder, "keeper.json")
            method = owner.get("grasp_method", "auto")
            _require(method == "auto" or (method == "side" and record["noun"] == "cup"),
                     "invalid_station_grasp_method")
            identity = dict(run_id=report["ref"], task_id="fixed", hand=record["hand"], method=method)
            _require(_matches(record, **identity, model_requests=0)
                     and record["hand"] in ("right", "left") and record["noun"] in ("cup", "bowl")
                     and _matches(keeper, **owner)
                     and _matches(_load(trial, "run.json"), **identity, parent=parent,
                                  managed_window=owner["ref"], operator=owner["operator"])
                     and _matches(_load(trial, "grasp.json")["selection"], **identity, action="grasp",
                                  operator=owner["operator"], noun=record["noun"]),
                     "different_previous_host")
            candidate = dict(operator=owner["operator"], hand=record["hand"], noun=record["noun"],
                             sample=record.get("cup_goal") or record.get("sample"))
            if candidate["sample"]:
                from scene_memory.cup_autonomy import SAMPLE, SOURCE
                machine = candidate["sample"]["source"] == SAMPLE
                for action in (("grasp", "place") if scope == "prior_transfer" else ("grasp",)):
                    click = _load(trial, action + ".json")["live_click"]
                    _require(("agent_proposal" in click) == machine, "changed_selection_mode")
                    if machine:
                        _require(_matches(click["agent_proposal"], profile=SOURCE, action=action,
                                          sample_sha256=candidate["sample"]["image_sha256"],
                                          target=candidate["sample"]["side"], recorded_time_only=False),
                                 "different_agent_rehearsal")
            if method == "side":
                candidate["method"] = method
            return dict(out, status="closed", previous_scope=scope, routine_candidate=candidate,
                        message="仅同版、同配置、同类且现场未变可评估免重复演练。核资源，新动作另批。")
        phase, message = _phase(report, marks, folder)
        return dict(out, phase=phase, message=message)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
        return dict(out, reason="progress_unconfirmed")


def _phase(report, marks, folder):
    """Describe evidence already present. Never infer the live hand state or suggest a retry."""
    if "preflight-failed.json" in marks:
        return "preflight_failed", "基础检查失败，核对本轮记录。"
    if "exit.json" in marks:
        return "exit_recorded", "已有退桥记录，待核接手、留图和资源释放。请保持现场。"
    if "observation-failed.json" in marks:
        return "observation_failed", "观察未通过，核原号和交还状态，不重试。"
    if report.get("original", {}).get("query"):
        return "pending_query", "子调用待核，按原号查询。勿重复点击或自行退桥。"
    if "parent.json" in marks:
        children = report["children"]
        _require(len(children) == 2, "missing_child_records")
        if children[0].get("stopped_before_first_write") is True:
            return "cutoff_recorded", "已记抓前截断，核对原号和交还。没有放置步骤。"
        if all(_matches(c, dispatched=True, completed=True) for c in children):
            return "place_recorded", "已有两条完成回执。核实放稳、撤手和交还，暂勿复位。"
        if _matches(children[0], dispatched=True, completed=True):
            return "grasp_recorded", "已有抓取回执。现场核实持物与原桥状态，勿自行退桥。"
        return "parent_recorded", "已有父调用。按本轮原号核对，勿重复点击。"
    if "attached.json" in marks:
        if report["purpose"] == "observe" and (folder / "cup-review.json").is_file():
            return "comparison_only", _cup_result(report, folder) + "本轮不选点，核对交还。"
        return "attached", "已关联桥，核对本轮画面和审批阶段。"
    if "keeper-claim.json" in marks:
        return "reserved", "已登记预留请求，按持锁端当前提示核对。"
    return "preparing", "准备中，核对当前停止页和持锁端提示。"


def _cup_result(report, folder):
    from scene_memory.single_cup_host import cup_position_decision
    row = _load(folder, "cup-review.json")
    _require(_matches(row, ref=report["ref"], sent=False)
             and _matches(row["result"], status="comparison_only", sent=False, execution_authorized=False),
             "different_cup_review")
    fact = row["result"]["comparison"]
    decision = cup_position_decision(fact["sample_side"], fact["current_slot"])
    _require(decision["reason"] == row["result"]["reason"], "different_cup_review")
    return decision["message"]


def prior_cup(base, manifest, confirmation):
    """A new goal needs compatible prior evidence. This does not start or approve anything."""
    from scene_memory.single_cup_host import check_sample
    sample = confirmation["cup_goal"]
    check_sample(sample)
    report = progress(base, manifest)
    expected = dict(operator=confirmation["operator"], hand=confirmation["hand"], noun="cup", sample=sample)
    method = confirmation.get("method", "auto")
    if method == "side":
        expected["method"] = method
    _require(report.get("status") == "closed" and report.get("previous_scope") in ("cutoff", "prior_transfer")
             and sample["operator"] == confirmation["operator"] and confirmation["noun"] == "cup"
             and method in ("auto", "side") and report["routine_candidate"] == expected,
             "matching_cup_rehearsal_required")
    from .fixed_departure import departure
    _require(_matches(departure(base), status="resources_clear", window=report["window"], ref=report["ref"]),
             "prior_cup_return_unconfirmed")
    return f'window-{int(report["window"].split("-")[1]) + 1:08d}'
