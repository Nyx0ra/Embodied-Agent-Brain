"""S21 offline protocol contract; no ROS/Qwen/network/hardware calls."""
from copy import deepcopy
import json
import math

import pytest

from scene_memory.g1_protocol import build_command_bundle, G1ReplaySession


def target():
    return dict(frame_id="map",reference_point="imu_xy",x=2.,y=1.,yaw=.6,stamp_sec=10,stamp_nanosec=20,reviewed=True)


def binding():
    return dict(task_id="task-local",step_id="observe",object_id="fixture/frame-1/2",context_digest="context-local",map_version="reviewed-map-v1")


def bundle():return build_command_bundle(target(),binding())
def session():return G1ReplaySession(bundle())
def status(active=True,state="walk",message="Navigation running",stg=None):
    return dict(active=active,state=state,message=message,stg=stg)
def arrival():return status(False,"idle","Arrived within 0.50 m")
def pose():
    return dict(header=dict(frame_id="map",stamp=dict(sec=10,nanosec=30)),
        pose=dict(position=dict(x=1.9,y=1.,z=0.),orientation=dict(x=0.,y=0.,z=0.,w=1.)))
def start(s,seq=1):return s.record_start_response(dict(success=True,message="Navigation started"),sequence=seq)


def test_bundle_exact_remote_shapes_and_local_binding_no_input_changes():
    t,b=target(),binding();before=deepcopy((t,b));out=build_command_bundle(t,b)
    assert (t,b)==before
    assert set(out)=={"goal","start","stop","cancel","sidecar"}
    assert out["goal"]["topic"]=="/g1/live_bev/goal_2d" and out["goal"]["type"]=="geometry_msgs/msg/PoseStamped"
    msg=out["goal"]["payload"]
    assert set(msg)=={"header","pose"} and msg["header"]==dict(frame_id="map",stamp=dict(sec=10,nanosec=20))
    assert msg["pose"]["position"]==dict(x=2.,y=1.,z=0.)
    assert msg["pose"]["orientation"]["z"]==pytest.approx(math.sin(.3))
    assert out["start"]==dict(service="/g1/navigation/start",type="std_srvs/srv/Trigger",request={})
    assert out["stop"]==dict(service="/g1/navigation/stop",type="std_srvs/srv/Trigger",request={})
    assert out["cancel"]==dict(topic="/g1/navigation/cancel",type="std_msgs/msg/Empty",payload={})
    assert out["sidecar"]["binding"]==b
    assert not out["sidecar"]["association_verified"] and not out["sidecar"]["physical_completion_verified"]
    assert "task_id" not in json.dumps(msg) and "reference_point" not in json.dumps(msg)
    assert out["sidecar"]["reviewed_target"]["reference_point"]=="imu_xy"


@pytest.mark.parametrize("change",[{"frame_id":"camera_optical"},{"reference_point":"base_link"},{"reference_point":"camera"},{"reviewed":False},{"reviewed":1},{"x":True},{"y":"1"},
    {"yaw":float("nan")},{"x":float("inf")},{"x":10**1000},{"stamp_sec":True},{"stamp_sec":-1},
    {"stamp_nanosec":1000000000},{"stamp_sec":2147483648},{"bbox_center":[1.,2.,3.]}])
def test_unreviewed_camera_or_invalid_target_is_rejected(change):
    t=target();t.update(change)
    with pytest.raises(ValueError):build_command_bundle(t,binding())


@pytest.mark.parametrize("key",list(target()))
def test_target_fields_are_explicit_not_defaulted(key):
    t=target();t.pop(key)
    with pytest.raises(ValueError):build_command_bundle(t,binding())


@pytest.mark.parametrize("key",list(binding()))
@pytest.mark.parametrize("bad",[None," ",3])
def test_local_binding_requires_original_nonblank_strings(key,bad):
    b=binding();b[key]=bad
    with pytest.raises(ValueError):build_command_bundle(target(),b)


def test_bundle_is_revalidated_and_snapshot_does_not_alias_inputs():
    b=bundle();s=G1ReplaySession(b);b["goal"]["payload"]["pose"]["position"]["x"]=99.
    assert s.snapshot()["bundle"]["goal"]["payload"]["pose"]["position"]["x"]==2.
    before=s.snapshot();before["bundle"]["sidecar"]["binding"]["task_id"]="changed"
    assert s.snapshot()["bundle"]["sidecar"]["binding"]["task_id"]=="task-local"
    with pytest.raises(ValueError):G1ReplaySession(b)


def test_start_accepted_is_not_completion_or_activity():
    s=session();out=start(s)
    assert out["start_accepted"] is True and out["phase"]=="start_accepted"
    assert out["activity_sequence"] is None and not out["navigation_reported_arrival"]
    assert out["association_verified"] is out["physical_completion_verified"] is False


def test_latched_or_immediate_arrival_without_activity_is_unassociated():
    s=session();s.record_status(arrival(),sequence=1);start(s,2)
    s.record_pose(pose(),sequence=3);out=s.record_status(arrival(),sequence=4)
    assert not out["navigation_reported_arrival"] and out["phase"]=="arrival_unassociated"
    s.record_status(status(),sequence=5);out=s.record_status(arrival(),sequence=6)
    assert not out["navigation_reported_arrival"]  # pose preceded activity
    out=s.record_pose(pose(),sequence=7)
    assert out["navigation_reported_arrival"]


@pytest.mark.parametrize("pose_before_arrival",[False,True])
def test_post_start_activity_then_arrival_and_independent_pose_only_coarse_report(pose_before_arrival):
    s=session();start(s);s.record_status(status(stg=[2.,1.]),sequence=2)
    if pose_before_arrival:s.record_pose(pose(),sequence=3)
    out=s.record_status(json.dumps(arrival()),sequence=4)
    assert out["navigation_reported_arrival"] is pose_before_arrival
    if not pose_before_arrival:out=s.record_pose(pose(),sequence=5)
    assert out["navigation_reported_arrival"] and out["phase"]=="navigation_reported_arrival"
    assert not out["association_verified"] and not out["physical_completion_verified"]
    assert out["high_level_task_feedback"] is None


def test_start_rejected_never_associates_arrival():
    s=session();s.record_start_response(dict(success=False,message="Waiting for map update"),sequence=1)
    s.record_status(status(),sequence=2);s.record_pose(pose(),sequence=3)
    assert not s.record_status(arrival(),sequence=4)["navigation_reported_arrival"]


@pytest.mark.parametrize("state,message",[("obstacle","Navigation running"),("plan_wait","STG segment is blocked"),
    ("plan","Waiting for pose"),("walk","Waiting for map update")])
def test_waiting_is_active_and_can_recover(state,message):
    s=session();start(s);out=s.record_status(status(True,state,message),sequence=2)
    assert out["phase"]=="active_waiting" and not out["navigation_reported_arrival"]
    assert out["last_status"]==status(True,state,message)
    s.record_status(status(),sequence=3);s.record_pose(pose(),sequence=4)
    assert s.record_status(arrival(),sequence=5)["navigation_reported_arrival"]


@pytest.mark.parametrize("change",[{"active":1},{"active":"true"},{"state":"idle"},{"state":"unknown"},{"message":3},
    {"stg":[1.,float("nan")]},{"stg":[1.]},{"stg":[True,2.]},{"goal_id":"fabricated"}])
def test_invalid_status_does_not_commit_or_pollute_prior_state(change):
    s=session();start(s);before=s.snapshot();raw=status();raw.update(change)
    with pytest.raises(ValueError):s.record_status(raw,sequence=2)
    assert s.snapshot()==before


@pytest.mark.parametrize("raw",['{"active":true,"active":false,"state":"idle","message":"Ready","stg":null}',
    '{"active":true,"state":"walk","message":"Running","stg":[NaN,1]}',"[]","not JSON"])
def test_malformed_or_duplicate_json_is_rejected(raw):
    s=session();before=s.snapshot()
    with pytest.raises(ValueError):s.record_status(raw,sequence=1)
    assert s.snapshot()==before


@pytest.mark.parametrize("kind",["frame","missing_yaw_part","zero_q","small_q","nan_q","bool_x","string_y","missing_time","bad_nsec"])
def test_bad_independent_pose_does_not_complete_or_mutate(kind):
    s=session();start(s);s.record_status(status(),sequence=2);s.record_status(arrival(),sequence=3)
    raw=pose()
    if kind=="frame":raw["header"]["frame_id"]="camera_optical"
    if kind=="missing_yaw_part":raw["pose"]["orientation"].pop("w")
    if kind=="zero_q":raw["pose"]["orientation"]=dict(x=0.,y=0.,z=0.,w=0.)
    if kind=="small_q":raw["pose"]["orientation"]=dict(x=0.,y=0.,z=0.,w=1e-12)
    if kind=="nan_q":raw["pose"]["orientation"]["w"]=float("nan")
    if kind=="bool_x":raw["pose"]["position"]["x"]=True
    if kind=="string_y":raw["pose"]["position"]["y"]="1"
    if kind=="missing_time":raw["header"].pop("stamp")
    if kind=="bad_nsec":raw["header"]["stamp"]["nanosec"]=True
    before=s.snapshot()
    with pytest.raises(ValueError):s.record_pose(raw,sequence=4)
    assert s.snapshot()==before and not before["navigation_reported_arrival"]


@pytest.mark.parametrize("sequence",[0,-1,1,True,"2",1.5])
def test_sequence_is_local_original_positive_strictly_increasing(sequence):
    s=session();start(s)
    with pytest.raises(ValueError):s.record_status(status(),sequence=sequence)
    assert s.snapshot()["sequence"]==1


@pytest.mark.parametrize("message,phase",[("Goal redrawn; press Start Navigation","goal_redrawn_reported"),
    ("No valid STG; navigation stopped","no_stg_reported"),("Navigation stopped: source exception","source_error_reported"),
    ("Stopped by user","stop_reported"),("Localization stopped or map reset","cancel_reported")])
def test_nonarrival_idle_reasons_are_preserved_not_completed(message,phase):
    s=session();start(s);s.record_status(status(),sequence=2)
    out=s.record_status(status(False,"idle",message),sequence=3)
    assert out["phase"]==phase and out["last_status"]["message"]==message
    s.record_pose(pose(),sequence=4)
    assert not s.record_status(arrival(),sequence=5)["navigation_reported_arrival"]


def test_stop_response_only_reports_and_cancel_has_no_remote_ack():
    s=session();start(s);s.record_status(status(),sequence=2)
    out=s.record_stop_response(dict(success=True,message="Navigation stopped"),sequence=3)
    assert out["phase"]=="stop_reported" and not out["navigation_reported_arrival"]
    assert out["high_level_task_feedback"] is None and not out["physical_completion_verified"]
    other=session();start(other);out=other.record_cancel_request(sequence=2)
    assert out["phase"]=="cancel_requested" and not out["cancel_acknowledged"]
    out=other.record_status(status(False,"idle","Localization stopped or map reset"),sequence=3)
    assert out["phase"]=="cancel_reported" and not out["association_verified"]


def test_exact_arrival_text_only_and_inputs_unmodified():
    s=session();start(s);raw=status();s.record_status(raw,sequence=2);p=pose();before=deepcopy((raw,p))
    s.record_pose(p,sequence=3)
    out=s.record_status(status(False,"idle","Arrived within 0.50 m "),sequence=4)
    assert not out["navigation_reported_arrival"] and (raw,p)==before


@pytest.mark.parametrize("x,expected",[(2.5,True),(2.500001,False)])
def test_coarse_goal_tolerance_boundary_and_pose_status_conflict(x,expected):
    s=session();start(s);s.record_status(status(),sequence=2)
    p=pose();p["pose"]["position"]["x"]=x
    # Deliberately different yaw: the upstream does not settle terminal yaw.
    p["pose"]["orientation"]=dict(x=0.,y=0.,z=1.,w=0.)
    s.record_pose(p,sequence=3);out=s.record_status(arrival(),sequence=4)
    assert out["navigation_reported_arrival"] is expected
    assert out["reported_goal_distance_m"]==pytest.approx(x-2.)
    if not expected:assert out["phase"]=="arrival_pose_conflict"
    assert out["association_verified"] is out["physical_completion_verified"] is False


def test_later_contradictory_pose_retracts_coarse_report():
    s=session();start(s);s.record_status(status(),sequence=2);s.record_pose(pose(),sequence=3)
    assert s.record_status(arrival(),sequence=4)["navigation_reported_arrival"]
    p=pose();p["pose"]["position"]["x"]=20.
    out=s.record_pose(p,sequence=5)
    assert not out["navigation_reported_arrival"] and out["phase"]=="arrival_pose_conflict"


@pytest.mark.parametrize("where",["target","status","pose"])
def test_nonnative_python_numeric_objects_are_not_json_coerced(where):
    import numpy as np
    value=np.float64(1.)
    if where=="target":
        t=target();t["x"]=value
        with pytest.raises(ValueError):build_command_bundle(t,binding())
    else:
        s=session();start(s);before=s.snapshot()
        with pytest.raises(ValueError):
            if where=="status":s.record_status(status(stg=[value,2.]),sequence=2)
            else:
                p=pose();p["pose"]["position"]["x"]=value;s.record_pose(p,sequence=2)
        assert s.snapshot()==before


@pytest.mark.parametrize("operation",["cancel","stop"])
def test_cancel_or_accepted_stop_before_late_start_response_cannot_revive_attempt(operation):
    s=session()
    if operation=="cancel":s.record_cancel_request(sequence=1)
    else:s.record_stop_response(dict(success=True,message="Navigation stopped"),sequence=1)
    before=s.snapshot()
    with pytest.raises(ValueError):start(s,2)
    assert s.snapshot()==before
    s.record_status(status(),sequence=2);s.record_pose(pose(),sequence=3)
    assert not s.record_status(arrival(),sequence=4)["navigation_reported_arrival"]
    fresh=session();start(fresh);fresh.record_status(status(),sequence=2);fresh.record_pose(pose(),sequence=3)
    assert fresh.record_status(arrival(),sequence=4)["navigation_reported_arrival"]


@pytest.mark.parametrize("message",["Ready","Arrived within 0.50 m","Goal redrawn; press Start Navigation"])
def test_pre_start_latched_status_does_not_falsely_seal_fresh_attempt(message):
    s=session();s.record_status(status(False,"idle",message),sequence=1);start(s,2)
    s.record_status(status(),sequence=3);s.record_pose(pose(),sequence=4)
    assert s.record_status(arrival(),sequence=5)["navigation_reported_arrival"]


def test_rejected_stop_before_start_does_not_cancel_attempt():
    s=session();s.record_stop_response(dict(success=False,message="Stop rejected"),sequence=1)
    start(s,2);s.record_status(status(),sequence=3);s.record_pose(pose(),sequence=4)
    assert s.record_status(arrival(),sequence=5)["navigation_reported_arrival"]
