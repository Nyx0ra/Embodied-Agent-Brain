"""Offline wire-to-consumer checks using the existing protocol and host fixtures."""
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from scene_memory.station_frame import normalize_initial_coral_frame
from scene_memory.topagent_effect import shelf_verdict
from scene_memory.topagent_handoff import _before
from scene_memory.topagent_inventory import observation_inventory
from scene_memory.topagent_observation_needs import observation_needs
from scene_memory.topagent_readonly import (first_observation, initial_capture_result,
                                            post_shelf_capture_result, validate_saved_capture)
from scene_memory.topagent_shelf import review_shelf
from scripts.check_619_topagent_readonly import main
from test_dexhand_camera import DEPTH, JPEG, _capture, _header, _wire, fake
from test_topagent_effect import sample as shelf_case
from test_topagent_inventory import record
from test_topagent_readonly import sample as host_case


@pytest.fixture
def camera_pair(fake):
    def capture(i, rgb):
        fake.responses = [_wire(_header(i-1)), _wire(dict(_header(i), jpg=len(rgb)), rgb)]
        meta, jpeg = _capture()
        meta.update(run_id="test-run", task_id="test-task", map_version="map-A",
                    observation_call_id=f"test-task.c{i:04}")
        return meta, jpeg

    out = BytesIO()
    Image.new("RGB", (640, 480), "white").save(out, format="JPEG")
    return capture(1, JPEG), capture(2, out.getvalue())


def initial(packet, jpeg):
    ctx = SimpleNamespace(run_id=packet["run_id"], task_id=packet["task_id"],
                          call_id=packet["observation_call_id"], skill="observe", target=None,
                          step_id=None, observations=(), scene_version=0)
    return ctx, initial_capture_result(ctx, packet, jpeg)["observations"][0]["data"]


def test_linked_log_and_original_header(camera_pair, host_case, tmp_path):
    packet, jpeg = camera_pair[0]
    events, data, _, _ = host_case
    data.clear()
    data.update(initial(packet, jpeg)[1])
    assert first_observation(events)["data"]["evidence_ref"] == "dexhand:camera-7:session-1:92"
    frame = validate_saved_capture(tmp_path, packet, jpeg, data=data)
    assert frame["web_frame_id"] == 80001 and frame["exposure_verified"] is False
    with pytest.raises(ValueError):
        validate_saved_capture(tmp_path, packet, jpeg, data=dict(data, web_frame_id=80009))
    with pytest.raises(ValueError):
        validate_saved_capture(tmp_path, packet, jpeg, data={k: v for k, v in data.items() if k != "frame_id"})
    data.update(source_kind="coral")
    with pytest.raises(ValueError):
        first_observation(events)
    with pytest.raises(ValueError, match="Invalid DexHand"):
        review_shelf(data, [], {})
    with pytest.raises(ValueError):
        normalize_initial_coral_frame(jpeg, dict(packet, source_kind="coral"))
    with pytest.raises(ValueError):
        normalize_initial_coral_frame(jpeg, {k: v for k, v in packet.items() if k != "source_kind"})
    packet["dexhand"]["jpg"] += 1
    with pytest.raises(ValueError):
        normalize_initial_coral_frame(jpeg, packet)


def test_readonly_validates_file_pair_before_review(camera_pair, tmp_path, capsys):
    packet, jpeg = camera_pair[0]
    (tmp_path / "color.jpg").write_bytes(jpeg)
    depth = tmp_path / "depth-001.png"
    packet["depth_file"] = depth.name

    def replay():
        (tmp_path / "capture.json").write_text(json.dumps(packet), encoding="utf-8")
        assert main([str(tmp_path)]) == 2
        return json.loads(capsys.readouterr().out)

    assert replay()["status"] == "blocked"
    depth.write_bytes(DEPTH)
    assert replay()["status"] == "frame_only"
    depth.write_bytes(DEPTH[:-1] + b"x")
    assert replay()["reason"] == "invalid_paired_depth"
    packet["depth_file"] = "../depth-001.png"
    assert replay()["reason"] == "unexpected_depth_file"
    (tmp_path / "camera.json").write_text(json.dumps(packet), encoding="utf-8")
    packet.pop("depth_file")
    assert replay()["reason"] == "original_camera_metadata_mismatch"


@pytest.mark.parametrize("after", [None, "action"])
def test_field_view_supports_only_paired_host_additions(camera_pair, tmp_path, after):
    packet, jpeg = camera_pair[0]
    packet.update(depth_file="depth-001.png", after_call_id=after)
    raw = {k: v for k, v in packet.items()
           if k not in ("run_id", "task_id", "observation_call_id", "after_call_id", "map_version")}
    view = tmp_path / "view1"
    view.mkdir()
    for folder in (tmp_path, view):
        (folder / "camera.json").write_text(json.dumps(raw), encoding="utf-8")
        (folder / packet["depth_file"]).write_bytes(DEPTH)
    assert validate_saved_capture(view, packet, jpeg)["web_frame_id"] == 80001
    with pytest.raises(ValueError, match="original_camera_metadata_mismatch"):
        validate_saved_capture(tmp_path, packet, jpeg)
    with pytest.raises(ValueError, match="original_camera_metadata_mismatch"):
        validate_saved_capture(view, dict(packet, extra=True), jpeg)
    packet.pop("after_call_id")
    with pytest.raises(ValueError, match="original_camera_metadata_mismatch"):
        validate_saved_capture(view, packet, jpeg)


def test_inventory_and_relation_receipts_preserve_service(camera_pair):
    packet, jpeg = camera_pair[0]
    ctx, data = initial(packet, jpeg)
    link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256",
                                  "evidence_ref", "web_frame_id")}
    receipt = dict(record(), **link, frames=[92], image_size=[640, 480])
    relations = dict(link, source_kind="visual_review", synthetic=False,
                     receipt_sha256=receipt["receipt_sha256"])
    inventory = observation_inventory(jpeg, data, receipt, relations=relations)
    assert inventory["source_kind"] == "dexhand"
    assert initial_capture_result(ctx, packet, jpeg, inventory=inventory)["status"] == "ok"
    needs = observation_needs(inventory, "05")
    assert needs["observation"]["web_frame_id"] == 80001
    assert not any(item["reason"] == "missing_or_conflicting_frame_link" for item in needs["facts"].values())
    with pytest.raises(ValueError):
        observation_inventory(jpeg, data, dict(receipt, web_frame_id=80002))
    with pytest.raises(ValueError):
        observation_inventory(jpeg, data, receipt, relations=dict(relations, web_frame_id=80002))
    inventory.update(source_kind="coral")
    with pytest.raises(ValueError):
        initial_capture_result(ctx, packet, jpeg, inventory=inventory)
    assert all(item["reason"] == "missing_or_conflicting_frame_link"
               for item in observation_needs(inventory, "05")["facts"].values())


def test_refresh_rejects_web_frame_regression_and_source_switch(camera_pair):
    ctx, prior = initial(*camera_pair[0])
    ctx.observations = [dict(subject="world", target_call_id=None, after_call=ctx.call_id, data=prior)]
    packet, jpeg = camera_pair[1]
    ctx.scene_version, ctx.call_id = 1, packet["observation_call_id"]
    assert _before(ctx, packet, jpeg)["status"] == "ok"
    prior.update(web_frame_id=80002)
    with pytest.raises(ValueError, match="foreign_or_reused_refresh"):
        _before(ctx, packet, jpeg)
    prior.pop("web_frame_id")
    prior.update(source_kind="coral", evidence_ref="coral:camera-7:session-1:92")
    with pytest.raises(ValueError, match="foreign_or_reused_refresh"):
        _before(ctx, packet, jpeg)


def test_post_action_requires_same_service_and_independent_review(camera_pair, shelf_case):
    ctx, receipt, _ = shelf_case
    (first, rgb), (last, jpeg) = camera_pair
    first.update(run_id="run", task_id="task", observation_call_id="initial")
    last.update(run_id="run", task_id="task", observation_call_id="look", after_call_id="action")
    prior, after = ctx.observations
    prior["data"] = initial(first, rgb)[1]
    observing = SimpleNamespace(**dict(vars(ctx), skill="observe", observations=[prior],
                                       scene_version=1, call_id="look"))
    result = post_shelf_capture_result(observing, last, jpeg, receipt=receipt)
    after["data"] = result["observations"][0]["data"]
    assert after["data"]["web_frame_id"] == 80002
    assert shelf_verdict(ctx, receipt=receipt)["reason"] == "independent_shelf_review_required"
    after["data"]["web_frame_id"] = 80001
    assert shelf_verdict(ctx, receipt=receipt)["reason"] == "fresh_post_action_observation_required"
    prior["data"].pop("web_frame_id")
    prior["data"].update(source_kind="coral", evidence_ref="coral:camera-7:session-1:92")
    with pytest.raises(ValueError, match="changed_or_reused_camera_evidence"):
        post_shelf_capture_result(observing, last, jpeg, receipt=receipt)
