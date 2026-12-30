import pytest

from scene_memory.posnav_review import review_posnav
from scene_memory.single_cup_move import approach, review_move_reply
from test_operation_view import limits
from test_posnav_phases import field20, linked, trial


@pytest.fixture
def position(field20):
    inv = field20["inventory"]
    inv.update(robot_station="desk", pose_id="desk-1")
    env = limits(inv, skill="fixed_transfer")
    ctx = dict(empty_hands=True, fixed_window_open=False, transport_socket_exists=False,
               interlock=False, nav_idle=True, observation_call_id=inv["observation_call_id"],
               image_sha256=inv["image_sha256"], station_id="desk", calibration_ref="cal-3",
               clearance_refs={"turn-right": "sweep-2", "turn-left": "sweep-3"},
               intrinsics=[600., 600., 320., 240.], prediction_error_px_m=[1., .01],
               optical_to_body_m=[[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]])

    def evaluate(x=400, **kwargs):
        inv["objects"]["cup"]["bbox_xyxy"] = [x-30, 200, x+30, 280]
        nav = review_posnav(**field20)
        return approach(inv, object_id="cup", navigation=nav, envelope=env,
                        context=dict(ctx, **kwargs), adjusted=kwargs.get("adjusted", False))
    return evaluate, env


def test_reproject_existing_skill_window_and_stop(position):
    run, profile = position
    assert run(320)["status"] == "host_review"
    assert run(240)["direction"] == "turn-left"
    r = run()
    assert r["argv"] == ["bash", "run.sh", "move", "turn-right"]
    assert 320 < r["predicted_uv_depth_m"][0] < 360 and not r["allows_motion"]
    reply = dict(status="completed", stop_verified=False, velocity=[0.,0.,-.30],
                 duration_s=.30, direction="turn-right")
    assert review_move_reply(r, reply)["status"] == "new_arrival_required"
    rounded = dict(reply, duration_s=.1+.2, velocity=[0, 0, -.30000001])
    assert review_move_reply(r, rounded)["status"] == "new_arrival_required"
    for patch in (dict(direction="turn-left"), dict(duration_s=.31), dict(status="unknown"),
                  dict(stop_verified=True), dict(velocity=[0,0,.3]), dict(velocity=[0,0,-.30001]),
                  dict(velocity=[False,0,-.3]), dict(duration_s=float("nan"))):
        assert review_move_reply(r, dict(reply, **patch))["status"] == "query_original_only"
    profile["measurement"]["depth_m"] = 1.03
    assert run(320, clearance_refs={"forward":"sweep"})["status"] == "reselect_station"
    profile["measurement"]["depth_m"] = 1.02
    assert run(320, clearance_refs={"forward":"sweep"})["direction"] == "forward"


@pytest.mark.parametrize("change", [dict(adjusted=True), dict(clearance_refs={}),
    dict(empty_hands=False), dict(fixed_window_open=True), dict(transport_socket_exists=True),
    dict(nav_idle=False), dict(calibration_ref="other"), dict(interlock=True),
    dict(image_sha256="b"*64), dict(intrinsics=[float("nan")]*4),
    dict(optical_to_body_m=[[1,0,0,0],[0,1,0,0],[0,0,-1,0],[0,0,0,1]])])
def test_no_move_on_conflict_or_second_attempt(position, change):
    result = position[0](**change)
    assert result["status"] == "reselect_station" and "argv" not in result


def test_stale_path_requires_matched_new_implementations_and_no_active_session(position, field20):
    from scene_memory.single_cup_move import MOVE_SOURCE, TRANSPORT_SOURCE
    review = dict(socket_listener=False, session_active=False, movement_sha256=MOVE_SOURCE,
                  transport_cli_sha256=TRANSPORT_SOURCE, source_ref="local-lock-review",
                  observation_call_id=field20["inventory"]["observation_call_id"])
    run = position[0]
    assert run(transport_socket_exists=True, transport_review=review)["route"] == "original_cli_connect_check"
    for patch in (dict(session_active=True), dict(socket_listener=True), dict(movement_sha256="previous"),
                  dict(transport_cli_sha256="previous"), dict(observation_call_id="old")):
        result = run(transport_socket_exists=True, transport_review=dict(review, **patch))
        assert result["status"] == "reselect_station" and result["adjustment_issue"] == "transport_route_unknown"
