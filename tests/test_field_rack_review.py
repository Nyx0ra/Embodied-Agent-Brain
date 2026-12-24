"""Protocol fixtures only. The optional unmodified 619 A return is a negative case."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import pytest

from scene_memory.camera_diagnostics import CameraDiagnostics
from scene_memory.field_rack_review import review_b_return, review_rack_frame
from scene_memory.tabletop_semantics import MODEL_SHA, TabletopDetector
from scene_memory.topagent_readonly import validate_saved_capture
from scene_memory.topagent_shelf import PINK_PROFILE_ID, semantic_inventory
from scene_memory.v6_log import digest
from scripts.review_619_rack_frame import main
from test_dexhand_camera import fake
from test_topagent_dexhand import camera_pair, initial
from test_topagent_readonly import sample as host_case


def _save(folder, packet, jpeg, z=760):
    folder.mkdir(exist_ok=True)
    depth = BytesIO()
    Image.new("I;16", (640, 480), z).save(depth, "PNG")
    packet.update(depth_file="depth-001.png", after_call_id=None, depth_sha256=sha256(depth.getvalue()).hexdigest())
    packet["dexhand"]["png"] = len(depth.getvalue())
    raw = {k: v for k, v in packet.items()
           if k not in ("run_id", "task_id", "observation_call_id", "after_call_id", "map_version")}
    (folder / "color.jpg").write_bytes(jpeg)
    (folder / packet["depth_file"]).write_bytes(depth.getvalue())
    (folder / "capture.json").write_text(json.dumps(packet))
    (folder / "camera.json").write_text(json.dumps(raw))


def _events(folder, events):
    # Native field.py dumps session.audit, without A's on_event decorations.
    raw = [{k: v for k, v in e.items() if k not in ("profile", "synthetic")} for e in events]
    (folder.parent / "events-before.jsonl").write_text("\n".join(json.dumps(e) for e in raw))


@pytest.fixture
def view(tmp_path, camera_pair, host_case):
    packet, jpeg = camera_pair[0]
    folder = tmp_path / "view1"
    _save(folder, packet, jpeg)
    events, data, _, _ = host_case
    data.clear()
    data.update(initial(packet, jpeg)[1])
    _events(folder, events)
    link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")}
    verdict = dict(link, operator="fixture", source="operator_visual_review", automatic_detection=False,
                   labels=["桌上唯一粉碗", "碗底与桌面的接触处", "空闲的第二层中央"],
                   conditions="只有一只碗和一个架子，粉碗直接在桌上。第二层边界清晰、完全可见且空闲。",
                   confirmed=True, recorded_ns=10, points=[[120, 170], [120, 200], [440, 150]])
    return folder, verdict


@pytest.fixture
def detector(monkeypatch):
    def inspect(jpeg, detector, cues):
        sha = sha256(jpeg).hexdigest()
        box = [90, 140, 150, 200]
        row = dict(status="unique", scope="semantic_2d_only", model_sha256=MODEL_SHA, target_label="bowl",
                   image_sha256=sha, candidates=[dict(bbox_xyxy=box, reflected_box=box, scores=[.9, .9])])
        return semantic_inventory(jpeg, {"bowl": row}, cues)

    monkeypatch.setattr(TabletopDetector, "__init__", lambda self, model: None)
    monkeypatch.setattr("scene_memory.topagent_shelf.semantic_regions", inspect)


def test_operator_only_retains_pixel_roles_and_manual_provenance(view):
    folder, review = view
    assert review_rack_frame(folder)["status"] == "needs_observation"
    (folder / "operator.json").write_text(json.dumps(review))
    report = review_rack_frame(folder)
    assert report["status"] == "facts_established" and report["cpu_needs"] is None
    assert all(f["source"] == "manual" for f in report["needs"]["facts"].values())
    assert all(p["depth_m"] == .76 for p in report["points"])
    assert report["inventory"]["objects"]["rack"]["point_xy"] == review["points"][2]
    assert "bbox_xyxy" not in report["inventory"]["objects"]["rack"]
    assert report["inventory"]["receipt_sha256"] == digest(review)
    assert not any(report[k] for k in ("execution_authorized", "sent", "physical_result_verified"))
    with pytest.raises(ValueError, match="operator_review_mismatch"):
        review_rack_frame(folder, operator=dict(review, operator="someone else"))


def test_host_visual_receipt_must_match_operator_and_cli_does_not_overwrite(view, host_case, capsys):
    folder, review = view
    events, data, _, _ = host_case
    data.update(receipt_sha256=digest(review), relation_source="visual_review",
                inventory_scope="scene_relations", objects={"rack": {"noun": "rack", "free_layers": [2]}})
    _events(folder, events)
    assert review_rack_frame(folder)["inventory"]["objects"] == {}
    with pytest.raises(ValueError, match="different_host_operator_receipt"):
        review_rack_frame(folder, operator=dict(review, recorded_ns=100))
    path = folder / "operator.json"
    path.write_text(json.dumps(review))
    assert main(["--run", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "facts_established"
    with pytest.raises(FileExistsError):
        main(["--run", str(folder), "--output", str(path)])
    (folder.parent / "report.json").write_text(json.dumps(dict(kind="B", run_id=data["run_id"],
                                                              task_id=data["task_id"], operator="other")))
    with pytest.raises(ValueError, match="different_field_operator"):
        review_rack_frame(folder)


def test_frozen_cpu_replay_remains_separate_from_manual_facts(view, detector):
    folder, review = view
    cpu = review_rack_frame(folder, model="fixture")["inventory"]
    assert "pink" not in str(cpu["objects"])
    result = review_rack_frame(folder, cpu, operator=review)
    assert result["needs"]["facts"]["pink_bowl_candidate"]["source"] == "manual"
    assert result["cpu_needs"]["facts"]["pink_bowl_candidate"]["status"] == "missing"
    with pytest.raises(ValueError, match="foreign_cpu_observation"):
        review_rack_frame(folder, dict(cpu, observation_id="other"))
    with pytest.raises(ValueError, match="changed_cpu_inventory"):
        review_rack_frame(folder, dict(cpu, objects={}))
    with pytest.raises(ValueError, match="unlinked_cpu_receipt"):
        review_rack_frame(folder, dict(cpu, receipt_sha256="a" * 64))
    # A fixture for the pinned detector plus appearance cue. Never a real-world success.
    raw = cpu["detector_receipt"]
    cues = dict(image_sha256=cpu["image_sha256"], scope="appearance_only", appearance_status="unique",
                profile_id=PINK_PROFILE_ID, regions={"appearance_0": dict(
                    bbox_xyxy=[90, 140, 150, 200], image_sha256=cpu["image_sha256"])})
    raw["appearance"] = cues
    raw["semantic"] = semantic_inventory((folder / "color.jpg").read_bytes(), raw["semantic"]["detections"], cues)
    cpu["receipt_sha256"] = digest(raw)
    next(iter(cpu["objects"].values()))["color"] = "pink"
    result = review_rack_frame(folder, cpu, operator=review)
    facts = result["needs"]["facts"]
    assert facts["pink_bowl_candidate"]["source"] == "automatic"
    assert facts["rack_candidate"]["source"] == "manual"
    assert result["cpu_needs"]["facts"]["rack_candidate"]["reason"] == "detector_category_unsupported"
    assert "rack" not in raw["semantic"]["objects"] and "rack" not in cpu["objects"]
    for i, xy in ((0, [200, 155]), (1, [300, 230]), (2, [100, 165])):
        original = review["points"][i]
        review["points"][i] = xy
        assert review_rack_frame(folder, cpu, operator=review)["status"] == "needs_observation"
        review["points"][i] = original


@pytest.mark.parametrize("update", [
    dict(confirmed=1), dict(automatic_detection=True), dict(labels=["bowl", "table", "rack"]),
    dict(conditions="unclear"), dict(observation_call_id="old"), dict(image_sha256="f" * 64),
    dict(points=[[1, 1], [1, 2], [300, 300]]), dict(points=[[1, 1], [1, 22], [640, 250]]),
    dict(points=[[True, 1], [1, 22], [333, 250]]), dict(synthetic=True),
])
def test_invalid_field_evidence(view, update):
    folder, review = view
    with pytest.raises(ValueError, match="operator_review|field_clicks"):
        review_rack_frame(folder, operator=dict(review, **update))


def test_refresh_uses_the_host_call_and_rejects_first_view_review(view, host_case, camera_pair):
    folder, review = view
    second = folder.parent / "view2"
    packet, jpeg = camera_pair[1]
    _save(second, packet, jpeg)
    events = host_case[0]
    for e in (dict(event="call_created", role="observe", skill="observe", scene_version=1),
              dict(event="host_call", skill="observe", purpose="preaction", target=None),
              dict(event="call_settled", status="ok", step_state="done")):
        events.append(dict(e, run_id=packet["run_id"], task_id=packet["task_id"], seq=len(events) + 1,
                           call_id=packet["observation_call_id"], profile="integration", synthetic=False))
    _events(second, events)
    assert review_rack_frame(second)["inventory"]["scene_version"] == 2
    with pytest.raises(ValueError, match="foreign_operator"):
        review_rack_frame(second, operator=review)
    events[-2]["purpose"] = "postaction"
    _events(second, events)
    with pytest.raises(ValueError, match="unlinked_preaction_refresh"):
        review_rack_frame(second)


def test_missing_depth_and_invalid_pair_do_not_promote_claims(view, camera_pair, capsys):
    folder, review = view
    _save(folder, *camera_pair[0], z=0)
    result = review_rack_frame(folder, operator=review)
    assert result["reason"] == "missing_point_depth" and result["status"] == "needs_observation"
    assert all(p["depth_m"] is None for p in result["points"])
    (folder / "depth-001.png").write_bytes(b"x")
    assert main(["--run", str(folder)]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "invalid_paired_depth"


def test_unmodified_real_a_return_when_available(capsys):
    root = Path("data/619-a")
    path = root / "same_frame_cpu.json"
    if not path.exists():
        pytest.skip("optional local 619 return")
    run = root / "observe-A-sample"
    assert main(["--run", str(run), "--inventory", str(path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "no_pink_bowl_candidate" and result["points"] == []
    assert result["inventory"]["objects"] == {}
    assert result["needs"]["facts"]["rack_candidate"]["reason"] == "detector_category_unsupported"
    assert main(["--b-return", str(run)]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "expected_observe_B_return"


@pytest.fixture
def b_return(tmp_path, camera_pair, host_case, view):
    folder = tmp_path / "observe-B-20261224-121314-641acb33"
    _, operator = view
    capture, jpeg = camera_pair[0]
    _save(folder, capture, jpeg)
    scope = {k: capture[k] for k in ("run_id", "task_id", "observation_call_id")}
    (folder / "camera.json").write_text(json.dumps({k: v for k, v in capture.items() if k not in scope}))
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, host_case[0])))
    CameraDiagnostics(folder, source="dexhand", task="B").capture(lambda **kw: (capture, jpeg), context=scope)
    frame = validate_saved_capture(folder, capture, jpeg)
    result = dict(task="B", source="dexhand", **scope, status="needs_observation", preview=None,
                  sent=False, physical_result_verified=False, execution_authorized=False,
                  actual_host_request=False, host_link_verified=True, frame=frame,
                  inventory_source="host", missing=["same_frame_objects"], observation_id=scope["task_id"] + ":o0001")
    for name in ("result.json", "terminal.log"):
        (folder / name).write_text(json.dumps(result) + "\n")
    (folder / "operator-status.json").write_text(json.dumps(dict(review="recorded", automatic_detection=False)))
    (folder / "operator.json").write_text(json.dumps(operator))
    return folder


def _b_zip(folder, additions=()):
    target = folder.with_suffix(".zip")
    with ZipFile(target, "x") as archive:
        for path in folder.iterdir():
            archive.write(path, f"{folder.name}/{path.name}")
        for name in additions:
            archive.writestr(name, "{}")
    return target


def test_original_b_zip_and_directory_produce_same_read_only_verdict(b_return, detector, capsys):
    archive = _b_zip(b_return)
    original = archive.read_bytes()
    report = review_b_return(b_return, model="fixture")
    assert main(["--b-return", str(archive), "--model", "fixture"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert archive.read_bytes() == original
    assert report["camera_status"] == "linked_single_capture"
    assert report["operator_status"] == "recorded"
    rack = report["rack_review"]
    assert rack["status"] == "facts_established"
    assert rack["cpu_needs"]["status"] == "needs_observation"
    assert rack["needs"]["facts"]["layer_2_free"]["source"] == "manual"
    station = report["station_review"]
    assert station["status"] == "paused" and station["reason"] == "navigation_review_required"
    assert station["visible"] is True and station["within_envelope"] is None
    assert not any(station[k] for k in ("execution_authorized", "sent", "physical_result_verified", "allows_motion"))


@pytest.mark.parametrize("operator_status", ["declined", "unavailable"])
def test_b_no_marking_retains_camera_and_unknown(b_return, operator_status):
    status = b_return / "operator-status.json"
    status.write_text(json.dumps(dict(review=operator_status, automatic_detection=False)))
    with pytest.raises(ValueError, match="inconsistent_B_operator_review"):
        review_b_return(b_return)
    (b_return / "operator.json").unlink()
    result = review_b_return(b_return)
    assert result["operator_status"] == operator_status and result["camera_status"] == "linked_single_capture"
    assert result["status"] == "needs_observation" and result["rack_review"]["points"] == []


def test_b_rejects_foreign_terminal_diagnostics_and_zip_paths(b_return):
    terminal = b_return / "terminal.log"
    original = terminal.read_bytes()
    terminal.write_bytes(original.replace(b'"task": "B"', b'"task": "A"'))
    with pytest.raises(ValueError, match="inconsistent_B_terminal_result"):
        review_b_return(b_return)
    terminal.write_bytes(original)
    path = b_return / "camera_diagnostics.jsonl"
    path.write_bytes(path.read_bytes().replace(b"test-task.c0001", b"test-task.c0002"))
    with pytest.raises(ValueError, match="unlinked_B_camera_diagnostics"):
        review_b_return(b_return)
    with pytest.raises(ValueError, match="unexpected_B_zip_members"):
        review_b_return(_b_zip(b_return, [f"{b_return.name}/../operator.json"]))


def test_b_blocked_bundle_preserves_original_failure(tmp_path):
    folder = tmp_path / "observe-B-20261224-121314-6302f45e"
    folder.mkdir()
    result = dict(task="B", source="dexhand", status="blocked", sent=False, execution_authorized=False,
                  actual_host_request=False, physical_result_verified=False, host_link_verified=False,
                  stage="capture", code="socket_missing")
    for name in ("result.json", "terminal.log"):
        (folder / name).write_text(json.dumps(result))
    report = review_b_return(_b_zip(folder))
    assert report["status"] == "blocked" and report["camera_status"] == "unverified"
    assert report["field_stage"] == "capture" and report["field_code"] == "socket_missing"
