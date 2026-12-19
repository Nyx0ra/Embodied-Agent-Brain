"""Fixture-only checks, including a native RunLog when the reviewed host is installed."""
from collections import deque
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from scene_memory.topagent_binding import binding_specs
from scene_memory.topagent_readonly import first_observation, initial_capture_result, initial_coral_result, match_frame
from scene_memory.topagent_shelf import appearance_regions
from scene_memory.topagent_skills import SHELF
from scripts.check_619_topagent_readonly import main


def camera_request(ctx):
    return dict(session_id="fixture", hypothesis_id="test", anchor_id=1, command_id="test",
                request_id="request", robot_id="fixture", map_version="test", viewpoint_id="test-view",
                capture_request_id=ctx.call_id)


@pytest.fixture
def sample():
    buf = BytesIO()
    Image.new("RGB", (640, 480)).save(buf, "JPEG")
    jpeg = buf.getvalue()
    digest = sha256(jpeg).hexdigest()
    meta = dict(serial="test", session="camera", frame_id=11, baseline_frame_id=10,
                device_timestamp_ms=335, baseline_timestamp_ms=300, producer_age_s=.04,
                image_size=[640, 480], sha256=digest)
    receipt = dict(coral=meta, capture_request_id="test-task.c0001", call_id="cam-call", sha256=digest,
                   resource_id="coral:test:camera:11", freshness_evidence_level="coral_advancing_frame")
    scope = dict(run_id="test-run", task_id="test-task")
    data = dict(**scope, synthetic=False, source_kind="coral", source_id="test-view",
                observation_call_id="test-task.c0001", after_call_id=None, scene_version=1,
                capture_request_id="test-task.c0001", evidence_ref=receipt["resource_id"], image_sha256=digest,
                objects={"b": dict(id="b", noun="bowl", color="pink", on="t"),
                         "t": dict(id="t", noun="table"), "r": dict(id="r", noun="rack", free_layers=[2])})
    result = dict(status="ok", skill="observe", step_id=None, call_id="test-task.c0001", data={},
                  observations=["test-task:o0001"], facts=[dict(subject="world", data=data)])
    events = [dict(event="session_started"),
              dict(event="tool_request", tool="observe", call_id="test-task.c0001", model_args={}),
              dict(event="call_created", role="observe", skill="observe", step_id=None,
                   call_id="test-task.c0001", scene_version=0),
              dict(event="call_settled", call_id="test-task.c0001", status="ok", step_state="done"),
              dict(event="tool_result", tool="observe", call_id="test-task.c0001", handler_called=True,
                   status="ok", result=result)]
    for i, row in enumerate(events, 1):
        row.update(**scope, seq=i, profile="integration", synthetic=False)
    return events, data, receipt, jpeg


@pytest.mark.parametrize("change", [
    {"run_id": "other"}, {"task_id": "other"}, {"observation_call_id": "cam-call"},
    {"after_call_id": "action"}, {"archived": True}, {"source_kind": "map"},
    {"scene_version": False}, {"scene_version": 2}, {"synthetic": True}, {"preview_only": True},
])
def test_wrong_observation(sample, change):
    events, data, _, _ = sample
    data.update(change)
    with pytest.raises(ValueError):
        first_observation(events)


def test_reject_partial_mixed_or_extended_session(sample):
    events, _, _, _ = sample
    assert first_observation(events)["after_call"] == "test-task.c0001"
    for bad in (events[1:], events[:-1], events + [dict(events[1], seq=6, tool="shelve_bowl")],
                [events[0], dict(events[1], profile="offline"), *events[2:]],
                events[:2] + [dict(events[2], role="action"), *events[3:]]):
        with pytest.raises(ValueError):
            first_observation(bad)


@pytest.mark.parametrize("change", [
    {"baseline_frame_id": 11}, {"device_timestamp_ms": 290}, {"session": "old"},
    {"producer_age_s": .251}, {"sha256": "bad"}, {"device_timestamp_ms": None},
])
def test_rejected_frame(sample, change):
    _, data, receipt, jpeg = sample
    receipt["coral"].update(change)
    with pytest.raises(ValueError):
        match_frame(data, receipt, jpeg)


def test_camera_link(sample):
    _, data, receipt, jpeg = sample
    assert match_frame(data, receipt, jpeg)["exposure_verified"] is False
    for bad in (dict(receipt, capture_request_id="other"), dict(receipt, preview_only=True),
                dict(receipt, sha256="other"), dict(receipt, resource_id="other"),
                dict(receipt, viewpoint_id="other")):
        with pytest.raises(ValueError):
            match_frame(data, bad, jpeg)
    with pytest.raises(ValueError):
        match_frame(data, receipt, jpeg[:-1])


def test_missing_run(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert "events" in result["missing"] and result["preview"] is None


def test_link_public_client_without_network(sample, monkeypatch):
    coral = pytest.importorskip("embodied_pipeline.ui.coral_observe")
    _, data, receipt, jpeg = sample
    ctx = SimpleNamespace(skill="observe", step_id=None, target=None, run_id="run", task_id="task",
                          call_id="task.c0001", scene_version=0, observations=())
    request = camera_request(ctx)
    monkeypatch.setattr(coral, "capture_frame", lambda address, timeout: (receipt["coral"], jpeg))
    reply, image = coral.CoralSite(None, None).capture(request, timeout=1)
    raw = initial_coral_result(ctx, request, reply, image)
    row = raw["observations"][0]["data"]
    assert row["objects"] == {} and row["observation_call_id"] != reply["call_id"]
    assert row["image_sha256"] == receipt["sha256"]
    with pytest.raises(ValueError, match="foreign_capture_request"):
        initial_coral_result(ctx, request, dict(reply, viewpoint_id="another"), image)
    with pytest.raises(ValueError, match="foreign_inventory"):
        initial_coral_result(ctx, request, reply, image, inventory=dict(data, image_sha256="other"))
    bad = dict(synthetic=False, image_sha256=row["image_sha256"], evidence_ref=row["evidence_ref"],
               objects={"b": dict(noun="bowl", evidence_ref="other")})
    with pytest.raises(ValueError, match="foreign_inventory"):
        initial_coral_result(ctx, request, reply, image, inventory=bad)


def test_capture_pair_validates_without_host_or_stop(tmp_path, sample, capsys):
    _, _, receipt, jpeg = sample
    meta = receipt["coral"]
    (tmp_path / "color.jpg").write_bytes(jpeg)
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(meta), "utf-8")
    assert main([str(tmp_path), "--inventory", str(tmp_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "frame_only" and result["preview"] is None
    assert not result["host_link_verified"] and not result["frame"]["post_settled_verified"]
    assert "camera_call_id" not in result["frame"] and "stop_record_id" not in result["frame"]
    for change in (dict(baseline_frame_id=11), dict(baseline_timestamp_ms=336),
                   dict(sha256="wrong"), dict(simulated=True), dict(producer_age_s=.26)):
        path.write_text(json.dumps(dict(meta, **change)), "utf-8")
        assert main([str(tmp_path)]) == 2
        assert json.loads(capsys.readouterr().out)["status"] == "blocked"


def test_local_diagnostic_does_not_fill_in_missing_host_log(tmp_path, sample, monkeypatch, capsys):
    from scripts import check_619_topagent_readonly as cli

    _, _, receipt, jpeg = sample
    (tmp_path / "color.jpg").write_bytes(jpeg)
    (tmp_path / "capture.json").write_text(json.dumps(receipt["coral"]), encoding="utf-8")
    seen = []

    def diagnostic(image, weights, profile):
        seen.append(image)
        return dict(objects={"b": dict(noun="bowl")})

    monkeypatch.setattr(cli, "image_diagnostic", diagnostic)
    args = [str(tmp_path), "--model", "fixture"]
    assert main(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["local_image_diagnostic"]["objects"] and result["status"] == "frame_only"
    assert not result["host_link_verified"] and result["preview"] is None
    (tmp_path / "color.jpg").write_bytes(jpeg[:-10])
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "blocked"
    assert seen == [jpeg]


def test_appearance_is_never_an_object_identity():
    from scene_memory.bowl_appearance import BowlAppearance
    from PIL import ImageDraw

    profile = BowlAppearance("a" * 64, (0, 0, 9, 9), (204, 136, 166))
    rgb = Image.new("RGB", (320, 180), "white")
    draw = ImageDraw.Draw(rgb)
    draw.ellipse((60, 70, 117, 110), fill=profile.color_rgb)
    draw.ellipse((73, 78, 102, 97), fill=(170, 102, 132))
    buf = BytesIO()
    rgb.save(buf, format="JPEG")
    cues = appearance_regions(buf.getvalue(), profile)
    assert cues["regions"] and cues["scope"] == "appearance_only"
    for row in cues["regions"].values():
        assert row["noun"] == "appearance_region" and row["image_sha256"] == cues["image_sha256"]
        assert not set(row).intersection({"on", "free_layers", "layer"})


def test_capture_profile_cannot_promote_color_to_bowl(sample):
    from scene_memory.bowl_appearance import BowlAppearance
    from PIL import ImageDraw

    _, data, receipt, _ = sample
    rgb = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(rgb).ellipse((160, 170, 280, 250), fill=(204, 136, 166))
    buf = BytesIO()
    rgb.save(buf, format="JPEG")
    jpeg = buf.getvalue()
    ctx = SimpleNamespace(skill="observe", step_id=None, target=None, run_id=data["run_id"],
                          task_id=data["task_id"], call_id=data["observation_call_id"],
                          scene_version=0, observations=())
    capture = dict(receipt["coral"], run_id=ctx.run_id, task_id=ctx.task_id,
                   observation_call_id=ctx.call_id, sha256=sha256(jpeg).hexdigest())
    profile = BowlAppearance("a" * 64, (0, 0, 9, 9), (204, 136, 166))
    result = initial_capture_result(ctx, capture, jpeg, appearance_profile=profile)
    row = result["observations"][0]["data"]
    assert row["inventory_scope"] == "appearance_only" and row["objects"]
    assert {o["noun"] for o in row["objects"].values()} == {"appearance_region"}
    supplied = dict(synthetic=False, image_sha256=row["image_sha256"], evidence_ref=row["evidence_ref"],
                    objects={})
    result = initial_capture_result(ctx, capture, jpeg, inventory=supplied, appearance_profile=profile)
    assert result["observations"][0]["data"]["objects"] == {}


def test_same_image_detector_and_provider_precedence(sample):
    _, data, receipt, jpeg = sample
    ctx = SimpleNamespace(skill="observe", step_id=None, target=None, run_id=data["run_id"],
                          task_id=data["task_id"], call_id=data["observation_call_id"],
                          scene_version=0, observations=())
    capture = dict(receipt["coral"], run_id=ctx.run_id, task_id=ctx.task_id,
                   observation_call_id=ctx.call_id, map_version="A")
    calls = []

    def inspect(image, *, include_context, raw_dir):
        calls.append((image, include_context))
        return {}

    detector = SimpleNamespace(inspect=inspect)
    result = initial_capture_result(ctx, capture, jpeg, semantic_detector=detector)
    row = result["observations"][0]["data"]
    assert row["inventory_scope"] == "semantic_2d_only" and not row["objects"]
    inventory = dict(synthetic=False, image_sha256=row["image_sha256"], evidence_ref=row["evidence_ref"],
                     objects=data["objects"], map_version="A")
    result = initial_capture_result(ctx, capture, jpeg, inventory=inventory, semantic_detector=detector)
    assert calls == [(jpeg, True)] and result["observations"][0]["data"]["objects"] == inventory["objects"]
    with pytest.raises(ValueError, match="foreign_inventory"):
        initial_capture_result(ctx, capture, jpeg, inventory=dict(inventory, map_version="B"))


def test_post_capture_rejects_reuse_and_wrong_action(sample):
    from scene_memory.topagent_readonly import post_shelf_capture_result

    _, _, camera, jpeg = sample
    fields = dict(task=SHELF, step=40000, control_returned=True)
    action = dict(role="action", skill="shelve_bowl", status="ok", step_id="s1", seq=3, settled_seq=4,
                  scene_version=1, call_id="place", return_fields=fields,
                  args=dict(bowl_id="b", rack_id="r", layer=2))
    receipt = dict(run_id="run", task_id="task", call_id="place", scene_version=1,
                   result=dict(status="ok", data=fields))
    prior = dict(source_kind="coral", source_id="test", camera_session="camera", frame_id=10,
                 device_timestamp_ms=300, image_sha256="a"*64, evidence_ref="coral:test:camera:10",
                 map_version="A", run_id="run", task_id="task", synthetic=False)
    ctx = SimpleNamespace(skill="observe", step_id=None, target=action, run_id="run", task_id="task",
                          call_id="look", scene_version=1, observations=[dict(subject="world", data=prior)])
    meta = dict(camera["coral"], run_id="run", task_id="task", observation_call_id="look",
                after_call_id="place", map_version="A")
    result = post_shelf_capture_result(ctx, meta, jpeg, receipt=receipt)
    row = result["observations"][0]["data"]
    assert row["after_call_id"] == "place" and row["scene_version"] == 2
    assert not row["post_settled_verified"] and not row["exposure_verified"]
    for change in (dict(after_call_id=None), dict(observation_call_id="old"), dict(map_version="B"),
                   dict(baseline_frame_id=8), dict(baseline_timestamp_ms=290), dict(session="changed")):
        with pytest.raises(ValueError):
            post_shelf_capture_result(ctx, dict(meta, **change), jpeg, receipt=receipt)
    with pytest.raises(ValueError, match="control_return"):
        post_shelf_capture_result(ctx, meta, jpeg, receipt=dict(receipt, call_id="other"))
    prior["image_sha256"] = meta["sha256"]
    with pytest.raises(ValueError, match="reused"):
        post_shelf_capture_result(ctx, meta, jpeg, receipt=receipt)


def test_native_v5_picture_files_from_loopback(tmp_path, capsys, monkeypatch):
    """Exercise the original writer and capture_frame together, without a camera."""
    fixture = pytest.importorskip("embodied_pipeline.tests.test_coral_observe_offline")
    monkeypatch.setattr(fixture.files, "ROOT", tmp_path)
    server = fixture.FakeCoral([fixture.frame(10), fixture.frame(11)])
    try:
        assert server.address.startswith("tcp://127.0.0.1:")
        folder, meta, _ = fixture.coral_preview.take_picture(server.address)
    finally:
        server.close()
    assert server.requests == [b"get_frame_meta", b"get_frame_meta"]
    assert main([str(folder)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "frame_only" and result["frame"]["frame_id"] == 11
    assert result["frame"]["image_sha256"] == meta["sha256"]
    assert result["preview"] is None and not result["execution_authorized"]


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("free", [True, False, None])
def test_native_runlog_to_local_preview(tmp_path, sample, capsys, free, direct, monkeypatch):
    pytest.importorskip("agent_v1")
    from agent_v1.cli import RunLog
    from agent_v1.integration import start
    from agent_v1.tools import SkillSpec, ToolRegistry
    from scripts.check_619_topagent import client_for

    _, data, receipt, jpeg = sample
    if free is False:
        del data["objects"]["r"]["free_layers"]
    data["objects"]["t"] = dict(label="table")
    capture = receipt["coral"].copy()

    def observe(args, ctx):
        data.update(observation_call_id=ctx.call_id)
        request = camera_request(ctx)
        receipt.update(request)
        inventory = dict(objects=data["objects"], synthetic=False, image_sha256=receipt["sha256"],
                         evidence_ref=receipt["resource_id"])
        if direct:
            capture.update(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id)
            return initial_capture_result(ctx, capture, jpeg, inventory=inventory if free is not None else None)
        return initial_coral_result(ctx, request, receipt, jpeg, inventory=inventory if free is not None else None)

    def forbidden(args, ctx):
        pytest.fail("Action or verification was invoked")

    registry = ToolRegistry(binding_specs())
    for name, role, fn in (("observe", "observe", observe), ("disabled_action", "action", forbidden),
                           ("verify_effect", "verify", forbidden)):
        registry.register(SkillSpec(name, "Contract test.", dict(type="object", properties={},
                                    additionalProperties=False), fn, role=role, meta={"provider": "external"}))
    ids = dict(run_id=data["run_id"], task_id=data["task_id"])
    log = RunLog(tmp_path, **ids, profile="integration", key="")
    run = start("Test fixture only", **ids, client=client_for(deque([("observe", {})])),
                registry=registry, scene_version=0, on_event=log.event)
    log.event(dict(event="task", instruction="Test fixture only"))
    run.run(1)
    capsys.readouterr()
    ckpt = dict(task=SHELF, step=40000, run="test", config_present=True, weights_present=True,
                state_dim=41, action_dim=76)
    field = dict(scope="files_only", service_checked=False, execution_authorized=False,
                 start_tasks=[SHELF], paths={"skills/start.sh": "a"*64}, checkpoints=[ckpt])
    catalog = {SHELF: dict(configured=True, instruction_matches=True, release_step=40000,
                           simulation_tools=["shelve_bowl"])}
    camera = ("capture", capture) if direct else ("receipt", receipt)
    for name, value in (("field", field), ("skills", dict(catalog=catalog)), camera):
        (tmp_path / (name + ".json")).write_text(json.dumps(value), "utf-8")
    (tmp_path / ("color.jpg" if direct else "frame.jpg")).write_bytes(jpeg)
    # Keep the private catalog out of this distribution. Exercise rejection
    # before using the matching example catalog in the host test fixture.
    if free:
        from importlib.util import find_spec
        if find_spec("agent_v1.workstation") is not None:
            from agent_v1.whole_body import WHOLE_BODY
            actual, *spec = WHOLE_BODY["shelve_bowl"]
            monkeypatch.setitem(WHOLE_BODY, "shelve_bowl", ("different_task", *spec))
            assert main([str(tmp_path), "--inventory", str(tmp_path)]) == 2
            refused = json.loads(capsys.readouterr().out)
            assert refused["status"] == "blocked" and refused["preview"] is None
            assert refused["reason"] == "native_workstation_preview_mismatch"
            if SHELF != "example_shelf":
                assert actual == SHELF
            monkeypatch.setitem(WHOLE_BODY, "shelve_bowl", (SHELF, *spec))
    code = main([str(tmp_path), "--inventory", str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert code == (0 if free else 2) and result["status"] != "blocked", str(result)
    assert result["observation_call_id"] == data["observation_call_id"]
    assert not result["actual_host_request"] and not result["execution_authorized"]
    if free:
        assert result["preview"]["vla_start_preview"]["step"] == 40000
        from importlib.util import find_spec
        has_workstation = find_spec("agent_v1.workstation") is not None
        assert result["preview"]["native_workstation_checked"] is has_workstation
        if has_workstation:
            from agent_v1.whole_body import START_SCRIPT
            comparison = result["preview"]["launcher_comparison"]
            assert comparison["deployment_verified"] is False and comparison["native_script"] == START_SCRIPT
            assert comparison["same_path"] == (START_SCRIPT == comparison["inventory_script"])
            path = tmp_path / "events.jsonl"
            original = path.read_text(encoding="utf-8")
            events = [json.loads(line) for line in original.splitlines()]
            observation = next(e for e in events if e["event"] == "tool_result")["result"]["facts"][0]["data"]
            observation["objects"]["b"]["station"] = "one"
            observation["objects"]["r"]["station"] = "two"
            path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
            assert main([str(tmp_path), "--inventory", str(tmp_path)]) == 2
            refusal = json.loads(capsys.readouterr().out)
            assert refusal["status"] == "blocked" and refusal["preview"] is None
            path.write_text(original, encoding="utf-8")
    elif free is False:
        assert result["preview"] is None
        assert result["local_binding_review"]["missing"] == ["layer_2_free"]
    else:
        assert not result["local_binding_review"]["bound"] and result["preview"] is None
    if direct and free:
        for key in ("observation_call_id", "run_id", "task_id", "session"):
            (tmp_path / "capture.json").write_text(json.dumps(dict(capture, **{key: "other"})), "utf-8")
            assert main([str(tmp_path), "--inventory", str(tmp_path)]) == 2
            assert json.loads(capsys.readouterr().out)["reason"] == "unlinked_initial_capture"
