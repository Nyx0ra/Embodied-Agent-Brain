"""Exercise the CLI's actual 619 map and file filter, with controlled localization."""
import json
import os
from pathlib import Path

import pytest

from scene_memory.posnav_review import FIELD20_FRAME
from scripts.review_619_single_cup import archive_review, review_saved
from test_posnav_phases import _stamped, field20, linked, trial
from test_single_cup import opening


@pytest.mark.skipif(not os.environ.get("G1_NAV_ROOT"), reason="requires reviewed local goal filter")
def test_static_map_to_task_and_arrival(opening, record_property):
    pytest.importorskip("agent_v1")
    pytest.importorskip("embodied_pipeline.execution.navigation_free_space")
    from scripts.review_619_stations import ARCHIVE, PAIR
    if not (ARCHIVE.parent / PAIR).is_file() or not (ARCHIVE / "scene.zip").is_file() or not Path("data/observations").is_dir():
        pytest.skip("requires paired map and retained observation inputs")
    review = archive_review()
    assert [r["status"] for r in review["stations"]] == ["candidate","candidate","paused"]
    for row in review["original_views"]:
        assert row["cases"]["desk"]["decision"] == "proposal"
        assert row["cases"]["bowl_inside"]["decision"] == "pause"
    candidate = review["stations"][0]
    plan = opening.pop("plan")
    opening.pop("candidate")
    req = {k:candidate[k] for k in ("map_version","frame_id","start_pose","start_ref",
                                   "work_xy_m","distance_m","table_id")}
    req.update(unit="m",angle_unit="rad",table_ref="table-b")
    station = plan.pop("station")
    plan.update({k:station[k] for k in ("station_id","position_tolerance_m","yaw_tolerance_rad")})
    data = dict(opening,station_request=req,dispatch=plan)
    arrival = data.pop("arrival")
    for item in (data["sample"]["layout"],data["sample"]["inventory"],data["layout"]):
        item["map_version"] = req["map_version"]
    assert review_saved(data)["reason"] == "explicit_field20_map_registration_required"
    data["registration"] = dict(transform_version=plan["transform_version"],source_frame="map",
        target_frame=FIELD20_FRAME, map_version=req["map_version"],grid_sha256=candidate["grid_sha256"],
        identity_verified=True,source_ref="controlled-registration-only")
    start = review_saved(dict(data,unresolved=None))
    assert start["report"]["status"] == "planned"
    # Regenerate all synthetic controller fixtures around the selected static goal.
    # No archived field return is modified, or presented as a matching physical run.
    goal = candidate["selected_goal"]
    pose = dict(goal, x=goal["x"]+.02, yaw=goal["yaw"]+.02)
    cap, handoff = arrival["capture"], arrival["handoff"]
    log = cap["controller_link"]["log"]
    for row in (cap,handoff,log,cap["motion_update"],arrival["inventory"]):
        row["map_version"] = req["map_version"]
    cap["goal"] = goal
    cap["args"] = [str(goal[k]) for k in ("x","y","yaw")]
    cap["stdout"] = json.dumps(dict(json.loads(cap["stdout"]),pose=list(pose.values()))) + "\n"
    cap["navigation_status"]["reply"]["final_goal"] = list(goal.values())
    handoff["final_pose"] = pose
    for i, key, value in ((0,"goal",goal),(3,"pose",pose)):
        log["lines"][i] = "G1_NAV " + json.dumps(dict(json.loads(log["lines"][i][7:]), **{key:list(value.values())}))
    stamped = _stamped(pose,114)
    stamped["header"]["frame_id"] = FIELD20_FRAME
    cap["motion_update"]["reply"]["pose_after_settle"] = stamped
    assert review_saved(dict(data, arrival=arrival, place={}, unresolved=None))["status"] == "paused"
    result = review_saved(dict(data,checkpoint=start["checkpoint"],arrival=arrival))
    assert result["report"]["status"] == "review_fixed_transfer", result["report"].get("reason")
    record_property("single_cup_map_host",json.dumps(dict(status=result["report"]["status"],
        goal=goal, source="offline_map_controlled_registration_pose_and_arrival", sent=False)))
