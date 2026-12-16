"""Read-only collection guidance for a single outstanding V6 evidence request.

Never issue calls, infer facts or reset the host's observation budget. This is
an owner-side note, not part of the provider's reply or the wire protocol.
"""
from .v6_joint import provider_request

_VIEWS = {
    ("01", "seats"): "复查座位朝向、通道和桌面空位，区分已放与仍可取用的水瓶。",
    ("01", "water"): "对照已澄清的区域观察放置位置，逐瓶去重，复核通道与稳定性。",
    ("02", "layout"): "用同一观察方向对照两桌的槽位、颜色和杯子实例。",
    ("02", "clear"): "核对旧桌是否还在使用，查演示桌从就绪到本次的连续变化记录。",
    ("03", "drawer"): "观察抽屉与碗的支撑状态，核对手是否已撤离。",
    ("03", "discard"): "区分纸盒与大箱，核对脚踏、开盖、释放、松踏、闭盖与站稳的顺序。",
    ("03", "box"): "核对空箱和地垫，搬运后另取落垫及回桌原遮挡区画面，复核设备。",
    ("04", "retrieve"): "逐桌记录杯子实例，取杯前用同一帧核实杯内状态与小桌实例。",
    ("04", "demo"): "区分归还杯与受保护杯，核对空杯、倾斜对象和接收碗。",
    ("05", "shelf"): "核实碗和层架，动作前将白杯初始测量绑定到本次图像。",
    ("05", "box"): "核实空箱与地垫，落垫稳定和撤手须由动作后画面确认。",
    ("05", "stage"): "回桌停稳后重新观察整个遮挡区、线缆与双杯，测量桌面局部位置和净空。",
}
_SOURCES = {
    "host": "box_call_id demo_unchanged_since equipment_reference previously_occluded_by",
    "execution": "control_accepted receiver_accepted held_with_both_hands stable_before_release phases",
    "navigation": "returned_to_desk settled_at_desk returned_and_settled stance_stable",
    "permission": "carry_allowed",
    "history": ("white_unchanged protected_stationary other_unchanged demo_unchanged moved_object_ids "
                "all_other_unchanged equipment_unchanged large_box_kept"),
    "geometry": "frame_id unit angle_unit clearance_m clearance_error_m grip_space orientation_ok blue_centered",
    "identity": ("home_ids small_ids used_cup_id protected_cup_id empty_cup_id original_id current_id "
                 "long_ids demo_ids cups equipment_ids box_id bin_id carton_id mat_id zone_id"),
}
_SOURCE = {field: key for key, names in _SOURCES.items() for field in names.split()}


def source_groups(fields):
    groups = {}
    for field in fields:
        groups.setdefault(_SOURCE.get(field, "observation"), []).append(field)
    return groups


def observation_needs(port):
    """Describe the pending observation only, including on recovery from a checkpoint."""
    state = port.run.state
    pending = state["pending"]
    if not pending or pending["kind"] not in ("observe", "verify_effect"):
        return None
    request = provider_request(pending)
    task, goal = port.run.task, request["subgoal_id"]
    groups = source_groups(request["fields"])
    # Use only a linked preceding attempt. Never copy facts from it to a retry.
    reason, gaps = None, []
    if request["attempt"] > 1:
        for row in reversed(state["log"][:-1]):
            if row["event"] not in ("observation", "observation_rejected"):
                continue
            if row["event"] == "observation_rejected":
                reason = "rejected_frame"
                break
            if (row["subgoal"] == goal and row["scene_version"] == request["scene_version"]
                    and row["after_call"] == request["after_call"]):
                previous = next(e["request"] for e in reversed(state["log"])
                                if e["event"] == "request" and e["request"]["call_id"] == row["call_id"])
                if previous["kind"] == request["kind"] and previous["fields"] == pending["fields"]:
                    gaps = [k for k in request["fields"] if row["observed"].get(k) is None]
                    reason = next((c["reason"] for c in reversed(state["guard_checks"])
                                   if c["call_id"] == row["call_id"] and c["verdict"] is None), None)
            break
    prerequisites = []
    if task == "05" and goal in ("shelf", "stage") and not state["guard_config"]["placement_policy"]:
        prerequisites.append("bind_initial_reference" if goal == "shelf" else "recover_pre_action_reference")
    return dict(run_id=port.run_id, request=request, task=task, sources=groups,
                previous_unknown=gaps, prior_reason=reason, prerequisites=prerequisites,
                observe=_VIEWS[task, goal], minimum_frame_seq=state["frame_seq"] + 1,
                acceptance="按当前请求用新帧重新核验，不沿用旧值。明确冲突暂停，缺证保留未知。"
                           "控制接收、回桌和停稳须分别有记录，不从静态图像推断。",
                execution_authorized=False)
