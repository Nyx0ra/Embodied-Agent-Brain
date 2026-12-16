"""Small analytical inputs for offline 05 module wiring. No device data."""
from io import BytesIO
import json

import numpy as np
from PIL import Image

from scene_memory.v6_log import digest
from scene_memory.v6_rgbd import inspect_rgbd
from scene_memory.v6_stage_guard import fields
from scripts.fixture_619_joint import placement_policy, reply_for


def pinhole():
    policy = placement_policy()
    req = dict(task_id="t", call_id="t.007", scene_version=2, after_call="t.005")
    packet = dict(run_id="r", request=dict(req, kind="observe", subgoal_id="stage", execution_authorized=False,
                                         fields=[*fields("stage", "observe"), "blue_bound", "white_bound",
                                                 "current_id", "center", "white_unchanged"]))
    cal = dict(id="cal", camera_id="cam", frame_id=policy["frame_id"], verified=True, rectified=True,
               unit="m", angle_unit="rad", direction="camera_to_desk", shape=[32, 40],
               intrinsics=[100., 100., 0., 0.], rotation=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
               translation_m=[0., .30, 1.1], translation_error_m=.001, rotation_error_rad=0.,
               depth_error_m=.001, ray_error=.001, min_samples=1, max_skew_s=.01)
    survey = dict(source_ref="survey", frame_id=policy["frame_id"], frame_ref="img", unit="m",
                  calibration_id="cal", bounds_m=[-.5, -.5, .5, .5], distance_error_m=.001,
                  target_error_m=.001, full_zone_visible=True, complete_height_coverage=True,
                  obstacles_m=[[.18, -.01, .2, .01]])
    view = dict(req, run_id="r", camera_id="cam", clock_id="clock", frame_ref="img", calibration_id="cal",
                registration_ref="registration", registered=True, depth_ref="d",
                depth_kind="optical_axis_z_mm", settle=dict(upper_s=2., clock_id="clock", source_ref="stop",
                                                          verified=True, run_id="r", task_id="t", box_call_id="t.005"),
                depth_s=[3., 3.001], rgb_s=[3.002, 3.003], survey=survey,
                depth_mm=np.full((32, 40), 1000, np.uint16), source=np.ones((32, 40), np.uint8),
                excluded=np.zeros((32, 40), bool), instances=[])
    for color, x, y in (("blue", 23, 18), ("white", 35, 10)):
        mask = np.zeros((32, 40), bool)
        mask[y, x] = True
        view["instances"].append(dict(color=color, id=color+"-1", identity_ref=color+"-identity",
                                      identity_confirmed=True, occluded=False, frame_ref="img", mask_ref=color+"-mask",
                                      anchor_ref=color+"-axis", anchor_mask=mask, axis_offset_bound_m=.001,
                                      anchor_kind="instance_axis", unit="m", angle_unit="rad",
                                      yaw_frame_id=policy["frame_id"],
                                      yaw_rad=0., yaw_error_rad=.01, exterior_radius_m=.04))
    return packet, view, cal, policy


def profile():
    def station(name, x):
        return dict(station_id=name, frame_id="map", map_version="fixture", unit="m", angle_unit="rad",
                    goal=dict(x=x, y=2., yaw=0.), position_tolerance_m=.05, yaw_tolerance_rad=.1)
    return dict(clock_id="example_clock", session_id="fixture", robot_id="offline", desk_id="desk",
                tools={s: "test." + s for s in ("shelve_bowl", "move_box", "stage_blue")},
                mat=station("mat", 1.), desk=station("desk", 3.))


def _nav(scope, name, t, owner=None):
    site = (owner or profile())[name]
    station = {k: site[k] for k in ("station_id", "frame_id", "map_version", "unit", "angle_unit")}
    common = dict(protocol="nebula.navigation.tcp.v1", request_id="req-" + name,
                  coordinate_frame="map", client_connection_id="client")
    def stamp(sec):
        return dict(sec=sec, nanosec=0)
    common["coordinate_frame"] = site["frame_id"]
    link = dict(station, request_id=common["request_id"], source_ref="trace-" + name, ros_frame_id=site["frame_id"],
                client_connection_id="client", navigation_call_id="nav-" + name, source_action_id="action-" + name,
                ros_interval=[stamp(t), stamp(t+2)])
    request = dict(common, type="navigate", source_action_id=link["source_action_id"],
                   goal={"g_" + k: v for k, v in site["goal"].items()})
    from math import cos, sin
    yaw = site["goal"]["yaw"]
    pose = dict(position=dict(x=site["goal"]["x"]+.01, y=site["goal"]["y"], z=0.),
                orientation=dict(x=0., y=0., z=sin(yaw/2), w=cos(yaw/2)))
    final = dict(header=dict(stamp=stamp(t+1), frame_id=site["frame_id"]), pose=pose)
    result = dict(success=True, reason="arrived", final_pose=final)
    response = dict(common, type="result", data=dict(ros_goal_status=4, server_reported_arrival=True, result=result))
    return dict(scope=scope, clock_id=(owner or profile())["clock_id"], interval_s=[t, t+.1], correlation=link,
                request=request, accepted=dict(common, type="goal_accepted"), response=response)


def _action(state, owner=None):
    from scripts.rehearse_619_runtime import fixture_feedback

    batch, _ = fixture_feedback(state["packet"])
    owner = owner or profile()
    batch["clock_id"] = owner["clock_id"]
    scope = state["feedback"]["scope"]
    raw = {r["kind"]: r for r in batch["records"]}
    batch["records"] = [r for r in batch["records"] if r["kind"] not in ("arrived", "skill_result")]
    name = owner["tools"][scope["skill"]]
    native = "native-" + scope["call_id"]
    common = dict(call_id=native, task_id=scope["task_id"], session_id=owner["session_id"], source=name, domain="execution")
    item = {"stage_blue": "blue-1", "move_box": "box-1"}.get(scope["skill"], scope["target"])
    args = dict(item_id=item)
    started = dict(common, event_type="tool_started", status="running", id="start-"+native,
                   timestamp=raw["control_accepted"]["interval_s"][0], payload=dict(arguments=args, robot_id=owner["robot_id"]))
    result = dict(call_id=native, name=name, status="completed", error=None, result=dict(payload={}))
    finished = dict(common, event_type="tool_finished", status="completed", id="end-"+native,
                    timestamp=raw["skill_result"]["interval_s"][0], payload=result)
    link = dict(scope, verified=True, arguments_sha256=digest(args), clock_id=batch["clock_id"],
                source_ref="binding-"+native, native_call_id=native)
    files = dict(feedback=batch, tool_events=dict(binding=link, started=started, finished=finished))
    if "arrived" in raw:
        station = "home" if scope["skill"] == "retrieve_cup" else "mat"
        files["arrival"] = _nav(scope, station, raw["arrived"]["interval_s"][0], owner)
    return files


def _png(grid):
    out = BytesIO()
    Image.fromarray(grid).save(out, format="PNG")
    return out.getvalue()


def _frame(placed):
    _, view, cal, _ = pinhole()
    depth = view.pop("depth_mm")
    depth[0, 0] += int(placed)
    camera = dict(width=40, height=32, K=[100,0,0,0,100,0,0,0,1], P=[100,0,0,0,0,100,0,0,0,0,1,0])
    files = (_png(np.full((32, 40, 3), int(placed), dtype=np.uint8)), _png(depth), json.dumps(camera).encode())
    refs = inspect_rgbd(*files)
    del view["settle"]
    view.update(frame_ref=refs["frame_ref"], depth_ref=refs["depth_ref"])
    view["survey"].update(frame_ref=refs["frame_ref"], source_ref="survey-" + refs["frame_ref"])
    for cup in view["instances"]:
        cup["frame_ref"] = refs["frame_ref"]
    if placed:
        mask = view["instances"][0]["anchor_mask"]
        mask[18, 23], mask[30, 0] = False, True
    return json.loads(json.dumps(view, default=lambda v: v.tolist())), dict(cal, desk_id="desk"), files


def sample(state):
    packet = state["packet"]
    req = packet["request"]
    if req["kind"] == "skill_preview":
        return _action(state)
    placed = req["kind"] == "verify_effect"
    if req["subgoal_id"] != "stage":
        facts, seq = {
            ("shelf", False): (dict(bowl_bound=True, shelf_free=True, white_bound=True, original_id="white-1"), 1),
            ("shelf", True): (dict(right_shelf=True, stable=True, withdrawn=True), 2),
            ("box", False): (dict(box_bound=True, box_empty=True, contents_visible=True,
                                  mat_free=True, control_accepted=True), 3),
            ("box", True): (dict(box_off_table=True, released=True, withdrawn=True, stable=True, inside_mat=True), 4),
        }[req["subgoal_id"], placed]
        body = reply_for(req, facts, seq)
        t = int(req["call_id"].split(".")[-1]) * 100
        body.update(frame_id=f"sim-{seq:03}", run_id=packet["run_id"], verified=True,
                    source_ref=f"sensor-{seq}", clock_id=profile()["clock_id"], interval_s=[t, t+.1],
                    method="independent_observation", observed=body.pop("facts"))
        if req["subgoal_id"] == "box":
            body.update(box_id="box-1", mat_id="mat")
        if "control_accepted" in body["observed"]:
            body["control"] = dict(verified=True, accepted=body["observed"].pop("control_accepted"),
                                   source_ref="control", **{k:body[k] for k in
                                   ("run_id", "task_id", "call_id", "frame_id", "box_id", "mat_id")})
        return dict(view=body)
    scope = dict(run_id=packet["run_id"], task_id=req["task_id"])
    clock = profile()["clock_id"]
    view, cal, files = _frame(placed)
    t = 820 if placed else 630
    view.update(scope, session="synthetic", usable=True, frame_seq=9 if placed else 7, desk_id="desk",
                clock_id=clock, depth_s=[t, t+.001], rgb_s=[t+.002, t+.003],
                **{k:req[k] for k in ("call_id", "subgoal_id", "scene_version", "after_call")})
    values = dict(view=view, config=dict(calibration=cal, desk_id="desk"), rgbd=files)
    if placed:
        view.update(verified=True, source_ref="end-survey", method="independent_observation",
                    independent=dict(cable_in_zone=False, stable=True, gripper_clear=True),
                    motion=dict(scope, clock_id=clock, verified=True, source_ref="movement", continuous=True,
                                independent_of_executor=True, moved_ids=["blue-1"], interval_s=[630., 821.],
                                action_id=req["after_call"], before=_frame(False)[0]["frame_ref"], after=view["frame_ref"]))
    else:
        view.update(independent=dict(center="free", cable_in_zone=False, white_unchanged=True))
        link = dict(scope, box_call_id=req["after_call"], desk_id="desk")
        trip = dict(arrival=_nav(link, "desk", 620))
        for i, kind in enumerate(("StopMove", "BalanceStand")):
            trip[kind] = dict(link, clock_id=clock, kind=kind, status="completed", verified=True,
                              interval_s=[623+i, 623.1+i], source_ref="desk-" + kind)
        values["return_trip"] = trip
    return values
