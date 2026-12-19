"""Link the actual box request and native JPEG paths without a device."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from scene_memory import Fact, SceneMemory
from scene_memory.box_capture_link import bind_capture, check_capture
from scene_memory.preplan_clarification import PreplanSession


CAMERA = dict(session_id="offline-client", hypothesis_id="fixture-hypothesis", anchor_id=179,
              command_id="field-command", request_id="field-request", robot_id="fixture-g1",
              map_version="fixture-v1", viewpoint_id="table-view", capture_request_id="capture-1")


@pytest.fixture
def jpeg():
    out = BytesIO()
    Image.new("RGB", (640, 480)).save(out, "JPEG")
    return out.getvalue()


@pytest.fixture
def preplan():
    data = json.loads((Path(__file__).parent / "fixtures/scene_memory/snapshot.json").read_bytes())
    blue, yellow = data["objects"][1:3]
    blue["label"] = yellow["label"] = "box"
    facts = [Fact("contains-item", yellow["object_id"], "has_items", "true", ("fixture:review",))]
    memory = SceneMemory.from_snapshot(data, relations=[], facts=facts)
    session = PreplanSession(memory, task_id="move-box", visit_id="box-visit", instruction="Inspect the box",
                             task={"target_label": "box", "attributes": {"has_items": "false"}},
                             region_id="room-a", token_budget=50000, available_skills=("observe",))
    view = session.view()
    assert view.status == "needs_evidence"
    assert [t.object_id for t in view.observation_request.targets] == [blue["object_id"]]
    return view.observation_request


def coral_receipt(jpeg, *, frame=11, **scope):
    checksum = sha256(jpeg).hexdigest()
    meta = dict(serial="serial", session="session", frame_id=frame, baseline_frame_id=frame - 1,
                image_size=[640, 480], device_timestamp_ms=33 * frame, baseline_timestamp_ms=33 * (frame - 1),
                producer_age_s=.01, sha256=checksum)
    return dict(CAMERA | scope, coral=meta, sha256=checksum, call_id=f"coral-call-{frame}",
                resource_id=f"coral:serial:session:{frame}", freshness_evidence_level="coral_advancing_frame")


def test_preplan_receipt_links_original_instance_and_round(preplan, jpeg):
    dispatch = bind_capture(preplan, CAMERA)
    receipt = coral_receipt(jpeg)
    # The persisted dispatch is ordinary JSON. Replaying it preserves the exact
    # original request even though the camera's anchor belongs to a different namespace.
    dispatch = json.loads(json.dumps(dispatch))
    before = deepcopy(receipt)
    result = check_capture(dispatch["pending"], receipt, jpeg, dispatch=dispatch)
    assert result["status"] == "same_call_candidate" and result["box_contents"] == "unknown"
    assert result["pending"]["targets"] == [
        dict(object_id=preplan.targets[0].object_id, fields=["has_items"])]
    assert result["device_timestamp_ms"] == before["coral"]["device_timestamp_ms"]
    assert result["exposure_verified"] is result["execution_authorized"] is False
    assert "facts" not in result and "session" not in result
    assert before == receipt
    next_round = dict(dispatch["pending"], round=preplan.round + 1)
    assert check_capture(next_round, receipt, jpeg, dispatch=dispatch)["status"] == "foreign_capture"


@pytest.mark.parametrize("key,value", [
    ("capture_request_id", "another-read"), ("request_id", "another-request"),
    ("session_id", "another-session"), ("robot_id", "another-robot"),
    ("anchor_id", "179"), ("viewpoint_id", "another-view"),
])
def test_camera_receipt_from_another_request(preplan, jpeg, key, value):
    dispatch = bind_capture(preplan, CAMERA)
    receipt = coral_receipt(jpeg, **{key: value})
    assert check_capture(preplan, receipt, jpeg, dispatch=dispatch)["status"] == "foreign_capture"


def test_unbound_and_probe_jpeg_are_preview_only(preplan, jpeg):
    checksum = sha256(jpeg).hexdigest()
    teleimager = dict(sha256=checksum, preview_only=True, frame_id=None, exposure_time=None,
                     freshness_verified=False, bound_to_station_or_round=False)
    dispatch = bind_capture(preplan, CAMERA)
    assert check_capture(preplan, teleimager, jpeg, dispatch=dispatch)["status"] == "preview_only"
    receipt = coral_receipt(jpeg)
    assert check_capture(preplan, receipt, jpeg)["status"] == "preview_only"
    assert check_capture(preplan, coral_receipt(jpeg)["coral"], jpeg)["status"] == "preview_only"
    with pytest.raises(ValueError, match="camera reply"):
        bind_capture(preplan, receipt)
    with pytest.raises(ValueError, match="map versions differ"):
        bind_capture(preplan, dict(CAMERA, map_version="another-map"))
    probe = bind_capture(preplan, dict(mode="single_image_probe", robot_id=CAMERA["robot_id"],
                                     capture_request_id="probe-capture"))
    receipt = dict(call_id="read-head", resource_id="resource-1", capture_request_id="probe-capture",
                   sha256=checksum, freshness_evidence_level="host_order_and_dedup_only")
    assert check_capture(preplan, receipt, jpeg, dispatch=probe)["status"] == "preview_only"


def test_reuse_regression_and_invalid_image(preplan, jpeg):
    dispatch = bind_capture(preplan, CAMERA)
    receipt = coral_receipt(jpeg)
    assert check_capture(preplan, receipt, jpeg, dispatch=dispatch,
                         previous_receipts=[receipt])["status"] == "stale_capture"
    newer = coral_receipt(jpeg, frame=14, capture_request_id="earlier-call")
    assert check_capture(preplan, receipt, jpeg, dispatch=dispatch,
                         previous_receipts=[newer])["reason"] == "older_coral_frame_in_same_session"
    aged = deepcopy(receipt)
    aged["coral"]["producer_age_s"] = .7
    assert check_capture(preplan, aged, jpeg, dispatch=dispatch)["status"] == "stale_capture"
    wrong_resource = dict(receipt, resource_id="coral:serial:session:9")
    assert check_capture(preplan, wrong_resource, jpeg, dispatch=dispatch)["status"] == "invalid_capture"
    assert check_capture(preplan, dict(receipt, sha256="wrong"), jpeg)["status"] == "invalid_capture"
    assert check_capture(preplan, receipt, jpeg[:-100])["status"] == "invalid_capture"


@pytest.fixture(params=["03", "05"])
def current_box_packet(request, tmp_path):
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory import v6_runtime as runtime
    from scene_memory.v6_log import GOALS
    from scripts.fixture_619_modules import placement_policy, profile, sample

    folder = tmp_path / "owner"
    if request.param == "03":
        pytest.importorskip("scripts.fixture_619_cleanup_modules")
        pytest.importorskip("scripts.run_619")
        from scripts.fixture_619_cleanup_modules import profile, sample, task_inputs
        from scripts.run_619 import ARCHIVE, PAGE

        if not ARCHIVE.is_file() or not PAGE.is_file():
            pytest.skip("existing 03 rehearsal fixture unavailable")
        plan, command = task_inputs()
        state = runtime.start(folder, plan, command, module_profile=profile())
    else:
        command = "把碗放回架子，将大箱搬到地垫，把蓝杯放在棕色桌中央，白杯不动。"
        nodes = [dict(key=k, skills=list(v), depends_on=list(GOALS["05"])[:i] or None)
                 for i, (k, v) in enumerate(GOALS["05"].items())]
        plan = dict(task_id="t", execution_authorized=False, nodes=nodes,
                    contract=dict(profile="d3-619-rehearsal-v1", protected=["white_cup"]))
        state = runtime.start(folder, plan, command, module_profile=profile(), policy=placement_policy())
    for _ in range(12):
        item = state["packet"]["request"]
        if item["subgoal_id"] == "box" and item["kind"] == "observe":
            break
        state = runtime.submit(folder, **sample(state))
    packet = state["packet"]
    assert {"box_empty", "contents_visible"} <= set(packet["request"]["fields"])
    packet["minimum_frame_seq"] = state["preflight"]["observation"]["minimum_frame_seq"]
    return packet


def test_public_coral_client_loopback_matches_current_v6_call(current_box_packet):
    pytest.importorskip("zmq")
    client = pytest.importorskip("embodied_pipeline.ui.coral_observe")
    from embodied_pipeline.tests.test_coral_observe_offline import FakeCoral, frame

    packet = current_box_packet
    # Camera sequence is in its own namespace. The small frame IDs only have
    # meaning relative to this fixture camera's baseline.
    dispatch = bind_capture(packet, CAMERA)
    server = FakeCoral([frame(0), frame(1)])
    try:
        site = client.CoralSite(server.address, None)
        receipt, image = site.capture(dispatch["camera_request"], timeout=3)
        assert set(server.requests) == {b"get_frame_meta"}
    finally:
        server.close()
    result = check_capture(packet, receipt, image, dispatch=dispatch)
    assert result["status"] == "same_call_candidate"
    assert result["device_frame_id"] == 1 < packet["minimum_frame_seq"]
    assert result["pending"]["request"]["after_call"] == packet["request"]["after_call"]
    assert result["pending"]["attachments"] == packet["attachments"]
    assert result["pending"]["minimum_frame_seq"] == packet["minimum_frame_seq"]
    assert result["box_contents"] == "unknown" and result["exposure_verified"] is False
    for changed in (dict(packet, run_id="another-run"), dict(packet, request=dict(
            packet["request"], after_call="another-action")), dict(packet, request=dict(
            packet["request"], scene_version=packet["request"]["scene_version"] + 1))):
        assert check_capture(changed, receipt, image, dispatch=dispatch)["status"] == "foreign_capture"
    with pytest.raises(ValueError, match="active 03/05"):
        bind_capture(dict(packet, return_missing=["BalanceStand"]), CAMERA)


def test_public_unitree_client_reads_journal_jpeg(preplan, jpeg):
    client = pytest.importorskip("embodied_pipeline.ui.unitree_observe")
    checksum = sha256(jpeg).hexdigest()
    ref = dict(id="head-resource", media_type="image/jpeg", uri="blob:" + checksum,
               metadata={"camera": "head"})
    call_id = "native-observe"

    def observe(name, args, context, *, timeout):
        assert (name, args, context) == ("state.unitree.observe", {}, CAMERA)
        return call_id, dict(call_id=call_id, source=name, event_type="tool_finished",
                             payload=dict(status="completed", result=dict(resource_refs=[ref])))

    def read_resource(resource_id, *, timeout):
        assert resource_id == ref["id"]
        return jpeg

    dispatch = bind_capture(preplan, CAMERA)
    receipt, image = client.UnitreeObserveSite(None, observe, read_resource).capture(
        dispatch["camera_request"], timeout=3)
    result = check_capture(preplan, receipt, image, dispatch=dispatch)
    assert result["status"] == "same_call_candidate"
    assert result["freshness_evidence_level"] == "host_order_and_dedup_only"
    assert "device_frame_id" not in result and result["exposure_verified"] is False
    assert result["box_contents"] == "unknown"
    for key in ("capture_request_id", "call_id", "resource_id"):
        assert check_capture(preplan, receipt, image, dispatch=dispatch,
                             previous_receipts=[{key: receipt[key]}])["status"] == "stale_capture"
