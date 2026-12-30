"""Controlled records only. Use with test_posnav_phases.field20."""
from copy import deepcopy
import json

from scene_memory.fixed_trial import transfer_id
from scene_memory.v6_log import digest


def _shift(rows, offset_ns):
    """Reserve time for the source-table exposure without altering any fixture."""
    cap, handoff = rows["capture"], rows["handoff"]
    for k in ("arrived_ns", "started_ns", "deadline_ns", "reviewed_ns"):
        cap[k] += offset_ns
    for k in ("motion_update", "navigation_status", "arm_handoff"):
        cap[k]["at_ns"] += offset_ns
    lines = cap["controller_link"]["log"]["lines"]
    for i, line in enumerate(lines):
        record = json.loads(line.removeprefix("G1_NAV "))
        if "pose_stamp_ns" in record:
            record["pose_stamp_ns"] += offset_ns
            lines[i] = "G1_NAV " + json.dumps(record)
    reply = cap["motion_update"]["reply"]
    for k in ("start_ns", "end_ns"):
        reply["motion_observation"][k] += offset_ns
    stamp = reply["pose_after_settle"]["header"]["stamp"]
    stamp["sec"], stamp["nanosec"] = divmod(stamp["sec"]*10**9 + stamp["nanosec"] + offset_ns, 10**9)
    for k in ("arrived_ns", "standstill_ns"):
        handoff[k] += offset_ns
    for k in ("stop_events", "control_events"):
        for event in handoff[k].values():
            event["at_ns"] += offset_ns
    handoff["observation_link"]["exposure_ns"] += offset_ns
    rows["inventory"]["exposure_ns"] += offset_ns


def handoff_case(field20, *, offset_ns=0):
    rows = deepcopy(field20)
    if offset_ns:
        _shift(rows, offset_ns)
    cap, data = rows["capture"], rows["inventory"]
    station = rows.pop("stations")[cap["station_id"]]
    rows.pop("require_controller", None)
    plan = rows["plan"] = dict(station=station, operation_call_id="single-cup", **{
        k: cap[k] for k in ("run_id", "task_id", "navigation_call_id", "request_id", "transform_version")})
    scope = dict({k: v for k, v in plan.items() if k != "station"}, station_id=station["station_id"],
                 clock_id=cap["clock_id"])
    quiet = dict(navigation_listener=False, panel_listener=False, onboard_navigation_present=False,
                 active_controllers=[], channels=dict(arm="not_observed", body="not_observed",
                 nav="not_observed", handoff_session=False, interlock=False, field_pending=False))
    controller = cap["controller_link"]
    rows["backend_exit"] = dict(scope, **quiet, at_ns=offset_ns+16, source_ref="nav-exit", backend_exited=True,
                                controller_session=controller["controller_session"], run=controller["run"],
                                arrival_ref=cap["source_ref"])
    parent = dict(run_id="window-" + "7"*32, task_id="fixed", call_id="original-fixed-call",
                  step_id="move", plan_version=1, scene_version=2)
    children = []
    for action in ("grasp", "place"):
        call = transfer_id(parent) + "." + action
        children.append(dict(call_id=call, invocation_ref=call+".invoke", completed=True, dispatched=True))
    window = dict(status="closed", purpose="transfer", ref=parent["run_id"], source="local_window_records",
                  window="window-00000001", parent=parent, children=children,
                  original=dict(query=None, last_hand_state="empty", arm_handoff_observed=True,
                                receiver_guard="handback_recorded", stage="independent_review",
                                status="needs_independent_review"))
    link = dict(scope, source_ref="handoff-owner", backend_exit_ref="nav-exit", parent=deepcopy(parent),
                arrival_image_sha256=data["image_sha256"], arrival_observation_call_id=data["observation_call_id"],
                at_ns=offset_ns+20, noun="cup", granted=True)
    released = dict(ref=parent["run_id"], source="guarded_station_window", recorded_ns=offset_ns+61,
                    absence=dict(status="absence_observed"))
    closed = dict(status="closed", window=window["window"], release_sha256=digest(released))
    site = dict(scope, **deepcopy(quiet), parent=deepcopy(parent), window=window["window"], hand_state="empty",
                standing_confirmed=True, independent_of_executor=True, pending=False, lease_owner=None,
                source_ref="site-owner", at_ns=offset_ns+62)
    rows["returned"] = dict(window=window, link=link, released=released, closed=closed, site=site)
    return rows
