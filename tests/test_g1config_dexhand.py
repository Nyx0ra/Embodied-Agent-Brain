"""G1config's field protocol is exercised with local data and inert replies."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scene_memory.g1config_dexhand import review_dexhand_pixel, review_dexhand_receipt
from scene_memory.topagent_binding import query_inventory
from scene_memory.topagent_readonly import first_observation, initial_capture_result
from scene_memory.v6_log import digest
from test_dexhand_camera import JPEG, _capture, _header, _wire, fake


@pytest.fixture
def frame_case(fake):
    fake.responses = [_wire(_header()), _wire(_header(1))]
    capture, jpeg = _capture()
    capture.update(run_id="run-A", task_id="task-A", observation_call_id="task-A.c1")
    ctx = SimpleNamespace(run_id="run-A", task_id="task-A", call_id="task-A.c1", skill="observe",
                          target=None, step_id=None, observations=(), scene_version=0)
    result = initial_capture_result(ctx, capture, jpeg)
    observation = dict(result["observations"][0], observation_id="task-A:o1", scene_version=1,
                       after_call=ctx.call_id, target_call_id=None)
    observation["data"]["objects"] = {
        "cup-A": dict(noun="cup", color="white", bbox_xyxy=[230, 160, 280, 220]),
        "table-A": dict(noun="table", bbox_xyxy=[10, 190, 540, 450]),
    }
    return observation, capture, jpeg, fake.clock


def review_case(frame_case, action="grasp"):
    observation, capture, jpeg, now = frame_case
    ctx = SimpleNamespace(observations=(observation,), run_id="run-A", task_id="task-A",
                          scene_version=1, exclusions=(), clarification=None)
    data = observation["data"]
    grasp = action == "grasp"
    query = dict(target_label="cup", attributes={"color": "white"}) if grasp else dict(target_label="table")
    binding = query_inventory(query, ctx, {"color": {"type": "string"}})
    scope = dict(run_id="run-A", task_id="task-A", scene_version=1, observation_id="task-A:o1")
    link = dict(scope, **{k: data[k] for k in ("observation_call_id", "evidence_ref", "image_sha256", "web_frame_id")})
    x, y = (250, 180) if grasp else (350, 240)
    request = dict(scope, call_id="task-A.c2", action=action, hand="left", x=x, y=y, frame=data["web_frame_id"])
    evidence = dict(link, source_kind="visual_review", synthetic=False, review_ref="pixel-note",
                    image_size=[640, 480], action=action, object_id=binding["selected_object_id"], x=x, y=y)
    host_state = dict(link, state_ref="state-note", service_status="online", activity="idle", handoff="confirmed",
                      hand="left", hand_state="empty" if grasp else "holding", observed_monotonic_s=now)
    if grasp:
        request["method"] = "rim"
        evidence["point_on_object"] = True
    else:
        evidence["clear_support"] = True
        host_state["holding_ref"] = "independent-carry-check"
    return dict(request=request, observation=observation, capture=capture, jpeg=jpeg, now=now,
                binding=binding, pixel_evidence=evidence, host_state=host_state)


def offline(row):
    assert all(row[k] is False for k in ("execution_authorized", "sent", "allows_motion", "physical_result_verified"))


@pytest.mark.parametrize("action", ["grasp", "place"])
def test_current_bound_pixel_projects_to_original_frame(frame_case, action):
    result = review_dexhand_pixel(**review_case(frame_case, action))
    assert result["status"] == "preview"
    assert result["call_id"] == "task-A.c2"
    assert result["observation_call_id"] == "task-A.c1"
    assert result["coordinate_space"] == "original_image_pixels"
    assert result["object_frame_id"] == 92 and result["preview"]["frame"] == 80001
    assert result["pixel_source_kind"] == "visual_review"
    assert ("method" in result["preview"]) is (action == "grasp")
    offline(result)


@pytest.mark.parametrize("record,change,reason", [
    ("request", {"frame": 92}, "web_frame_mismatch"),
    ("request", {"x": True}, "invalid_parameters"),
    ("request", {"x": 230}, "point_outside_bound_region"),
    ("request", {"method": "other"}, "invalid_parameters"),
    ("request", {"scene_version": True}, "invalid_call_scope"),
    ("request", {"call_id": "task-A.c1"}, "foreign_observation"),
    ("observation", {"scene_version": 0}, "foreign_observation"),
    ("binding", {"candidate_ids": ["cup-A", "cup-B"]}, "stable_target_required"),
    ("binding", {"observation_id": "old:o1"}, "stable_target_required"),
    ("pixel_evidence", {"web_frame_id": 92}, "same_frame_pixel_evidence_required"),
    ("pixel_evidence", {"image_size": [320, 240]}, "same_frame_pixel_evidence_required"),
    ("pixel_evidence", {"point_on_object": False}, "same_frame_pixel_evidence_required"),
    ("host_state", {"service_status": "offline"}, "service_state_unconfirmed"),
    ("host_state", {"handoff": "unknown"}, "activity_or_handoff_unconfirmed"),
    ("host_state", {"activity": "pending"}, "activity_or_handoff_unconfirmed"),
    ("host_state", {"hand_state": "unknown"}, "empty_hand_unconfirmed"),
    ("host_state", {"observed_monotonic_s": 29.5}, "host_state_not_current"),
])
def test_pixel_rejects_mismatched_unknown_or_invalid_inputs(frame_case, record, change, reason):
    case = review_case(frame_case)
    case[record].update(change)
    result = review_dexhand_pixel(**case)
    assert result["status"] == "blocked" and result["preview"] is None
    assert result["reason"] == reason
    offline(result)


def test_camera_age_and_replaced_jpeg(frame_case):
    case = review_case(frame_case)
    assert review_dexhand_pixel(**dict(case, now=30.31))["reason"] == "stale_frame"
    assert review_dexhand_pixel(**dict(case, now=30.01))["reason"] == "future_frame"
    assert review_dexhand_pixel(**dict(case, jpeg=JPEG[:-2]))["status"] == "blocked"


def test_place_needs_hold_and_clear_support_independently(frame_case):
    case = review_case(frame_case, "place")
    del case["host_state"]["holding_ref"]
    assert review_dexhand_pixel(**case)["reason"] == "held_object_unconfirmed"
    del case["pixel_evidence"]["clear_support"]
    assert review_dexhand_pixel(**case)["reason"] == "same_frame_pixel_evidence_required"


def reply_case(frame_case, action="grasp", reply=None, exit_code=0):
    preview = review_dexhand_pixel(**review_case(frame_case, action))
    wire = preview["preview"]
    if reply is None:
        reply = dict(action=action, hand=wire["hand"], frame=wire["frame"], completed_hands=[wire["hand"]],
                     status="completed", finished=True, verified=False)
        if action == "place":
            reply.update(estimated_object=False, estimated_depth=True)
    stdout = json.dumps(reply) + "\n"
    invocation = {k: preview[k] for k in ("run_id", "task_id", "scene_version", "observation_id", "call_id")}
    invocation.update(source="g1config_agent", invocation_ref="agent-exit-record", exit_code=exit_code,
                      preview_sha256=digest(preview), reply_sha256=sha256(stdout.encode()).hexdigest())
    return preview, invocation, stdout


def test_native_completion_is_not_an_effect_or_return(frame_case):
    result = review_dexhand_receipt(*reply_case(frame_case, "place"))
    assert result["native_completed"] and result["call_link_verified"]
    assert result["status"] == "needs_independent_effect"
    assert result["estimated_depth"] is True and result["estimated_object"] is False
    assert result["control_returned"] is None and not result["retry_eligible"]
    offline(result)


@pytest.mark.parametrize("change", [{"source": "operator"}, {"source": "web"}, {"call_id": "other"},
                                    {"reply_sha256": "wrong"}, {"preview_sha256": "wrong"}])
def test_same_native_shape_cannot_supply_host_provenance(frame_case, change):
    preview, invocation, stdout = reply_case(frame_case)
    result = review_dexhand_receipt(preview, dict(invocation, **change), stdout.encode())
    assert result["status"] == "blocked" and result["reason"] == "unlinked_original_reply"
    assert not result["native_completed"] and not result["call_link_verified"]
    offline(result)


@pytest.mark.parametrize("reply,code,expected", [
    (dict(status="pending", reason="待机", queued=False), 2, "pending"),
    (dict(status="pending", queued=True), 2, "unknown"),
    (dict(status="pending", queued=False), 0, "unknown"),
    (dict(status="unknown", finished=False, verified=False, error="timeout"), 1, "unknown"),
    (dict(status="timeout", finished=True, verified=False, error="timeout"), 1, "unknown"),
    (dict(status="completed", action="grasp", hand="left", frame=92, finished=True,
          verified=False, completed_hands=["left"]), 0, "unknown"),
    (None, 1, "unknown"),
    (None, True, "unknown"),
])
def test_pending_and_native_unknown_are_closed_without_retry(frame_case, reply, code, expected):
    result = review_dexhand_receipt(*reply_case(frame_case, reply=reply, exit_code=code))
    assert result["status"] == expected and not result["retry_eligible"]
    assert result["queued"] is (False if expected == "pending" else None)
    assert result["control_returned"] is None
    offline(result)


def test_original_619_a_is_no_detection_not_a_grasp_preview():
    folder = Path(__file__).resolve().parents[1] / "data" / "619-a"
    run = folder / "observe-A-sample"
    if not run.exists():
        pytest.skip("local 619 A source packet is unavailable")
    capture = json.loads((run / "capture.json").read_bytes())
    jpeg = (run / "color.jpg").read_bytes()
    observation = first_observation([json.loads(line) for line in (run / "events.jsonl").read_bytes().splitlines()])
    data = observation["data"]
    cpu = json.loads((folder / "same_frame_cpu.json").read_bytes())["inventory"]
    assert data["image_sha256"] == cpu["image_sha256"] and cpu["objects"] == {}
    assert data["frame_id"] == 296 and data["web_frame_id"] == 731530954918
    request = {k: data[k] for k in ("run_id", "task_id", "scene_version")}
    request.update(call_id=f"{data['task_id']}.review-only", observation_id=observation["observation_id"],
                   action="grasp", hand="right", x=300, y=250, frame=data["web_frame_id"], method="auto")
    ctx = SimpleNamespace(observations=(observation,), run_id=data["run_id"], task_id=data["task_id"],
                          scene_version=data["scene_version"], exclusions=(), clarification=None)
    binding = query_inventory(dict(target_label="bowl", attributes={"color": "pink"}), ctx,
                              {"color": {"type": "string"}})
    result = review_dexhand_pixel(request, jpeg=jpeg, capture=capture, observation=observation,
                                 binding=binding, pixel_evidence=None, host_state=None,
                                 now=capture["dexhand"]["stamp"] + capture["producer_age_s"])
    assert result["status"] == "blocked" and result["reason"] == "stable_target_required"
    assert result["preview"] is None
    offline(result)
