"""Analytical current-call process observations for the 04 local host replay."""
from scene_memory.v6_cup_process import requires
from scripts.fixture_619_guest_cup import _sequence


def attach(packet, data, context=None):
    """Track synthetic view metadata per callback and attach the 04 effect evidence."""
    req = packet["request"]
    view = data["view"]
    if context is None:
        context = {}
    if not requires(req):
        if req["kind"] == "observe":
            role = next((key for key in ("home", "long", "small") if key + "_cups" in req["fields"]), None)
            if role in ("home", "small"):
                context["demo" if req["subgoal_id"] == "demo" else role] = {
                    "frame_id": view["frame_id"], "interval_s": list(view["interval_s"]),
                    "table_id": view["table_id"], "cup_ids": [cup["id"] for cup in view["cups"]],
                }
        return data

    retrieve = req["subgoal_id"] == "retrieve"
    before = context["small" if retrieve else "demo"]
    home = context["home"]
    baseline = home if retrieve else context["returned"]
    call, target, protected = req["after_call"], view["action_identity"]["id"], home["cup_ids"][0]
    table, frame, t = home["table_id"], view["frame_id"], 100 * _sequence(call)
    native = "native-" + call
    scope = dict(run_id=packet["run_id"], task_id=req["task_id"], subgoal_id=req["subgoal_id"],
                 scene_version=req["scene_version"], call_id=call, native_call_id=native,
                 terminal_source_ref="end-" + native, verified=True, independent_of_executor=True)

    def evidence(name, interval, **fields):
        return dict(scope, clock_id=view["clock_id"], source_ref=f"process-{call}-{name}",
                    interval_s=interval, identity_verified=True, **fields)

    def event(kind, start, end, **observed):
        row = evidence(kind, [t + start, t + end], frame_ref=f"process-frame-{call}-{kind}",
                       kind=kind, item_id=target, observed=observed)
        if kind == "grasped":
            row["input_frame_ref"] = before["frame_id"]
        return row

    protection = evidence("protection", [baseline["interval_s"][0], view["interval_s"][1]],
                          item_id=protected, table_id=table, from_frame_ref=baseline["frame_id"],
                          to_frame_ref=frame, continuous=True, visible=True, motion_detected=False)
    process = dict(scope, frame_ref=frame, protection=protection)
    if retrieve:
        context["returned"] = dict(frame_id=frame, interval_s=list(view["interval_s"]))
        process["events"] = [
            event("grasped", 1.2, 1.3, table_id=before["table_id"], support="gripper", grip="stable"),
            event("in_transit", 1.4, 2.2, support="gripper", base_motion="walking", continuous=True),
            event("settled", 2.3, 2.4, table_id=table, support="gripper", base_motion="stationary"),
            event("released", 3.2, 3.3, table_id=table, support="table", grip="clear", stable=True),
        ]
    else:
        bowl = "fixture-pink-bowl"
        process["receiver"] = evidence("receiver", before["interval_s"], frame_ref=before["frame_id"],
                                       item_id=bowl, table_id=table, kind="pink_bowl", visible=True)
        process["events"] = [
            event("grasped", 1.15, 1.2, table_id=table, support="gripper", grip="stable", axis="upright"),
            event("tilted", 1.3, 1.4, table_id=table, support="gripper", axis="toward_receiver", receiver_id=bowl),
            event("upright", 1.6, 1.7, table_id=table, support="gripper", axis="upright"),
            event("released", 2.2, 2.3, table_id=table, support="table", grip="clear", stable=True, axis="upright"),
        ]
    return dict(data, process=process, view={k: value for k, value in view.items()
                                             if k not in {"independent", "action_identity"}})
