from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

from scene_memory.topagent_inventory import archive_inventory, cpu_inventory, frame_inventory, observation_inventory
from scene_memory.topagent_readonly import initial_capture_result


def record():
    # Minimal shape of a single tables.html record. All fields are fixtures.
    return dict(model="fixture", receipt_sha256="a" * 64, frames=[12], rows=[
        dict(id=2, label="container", boxes={"A": [50, 50, 800, 900]}),
        dict(id=8, label="cup", color="white", on_id=2, boxes={"A": [100, 100, 200, 200]},
             evidence="white cup inside transparent container"),
    ])


@pytest.fixture
def camera():
    buf = BytesIO()
    Image.new("RGB", (640, 480)).save(buf, "JPEG")
    jpeg = buf.getvalue()
    ctx = SimpleNamespace(run_id="r", task_id="t", call_id="c", skill="observe",
                          target=None, step_id=None, observations=(), scene_version=0)
    capture = dict(serial="s", session="cam", frame_id=12, baseline_frame_id=11,
                   device_timestamp_ms=345, baseline_timestamp_ms=310, producer_age_s=.04,
                   run_id="r", task_id="t", observation_call_id="c",
                   image_size=[640, 480], sha256=sha256(jpeg).hexdigest())
    data = initial_capture_result(ctx, capture, jpeg)["observations"][0]["data"]
    receipt = dict(record(), image_size=[640, 480], image_sha256=sha256(jpeg).hexdigest(),
                   evidence_ref="coral:s:cam:12", run_id="r", task_id="t", observation_call_id="c")
    return jpeg, data, receipt, ctx, capture


def test_archive_retains_local_boxes_but_excludes_reference_and_depth(camera):
    row = record()
    row["rows"][1].update(check={"12": {"hit": "gold_answer"}}, depth={"12": {"z": .9}},
                          px={"12": [32, 18, 64, 36]}, on="o2", free=True)
    result = archive_inventory(row)
    assert result["archived"] and result["source_id"] == "F12"
    assert result["image_size"] == [320, 180] and "image_sha256" not in result
    assert result["objects"]["o8"] == dict(id="o8", noun="cup", color="white",
                                            bbox_xyxy=[32, 18, 64, 36])
    assert result["evidence"]["o2"]["inside_mentions"] == ["o8"]
    assert "gold_answer" not in str(result) and "depth" not in str(result)
    jpeg, data, _, ctx, capture = camera
    with pytest.raises(ValueError):
        initial_capture_result(ctx, capture, jpeg, inventory=result)
    with pytest.raises(ValueError):
        frame_inventory(jpeg, data, row)


def test_receipt_round_trip_for_topagent(camera):
    jpeg, data, receipt, ctx, capture = camera
    inventory = frame_inventory(jpeg, data, receipt)
    assert inventory["evidence_ref"] == data["evidence_ref"]
    assert inventory["receipt_sha256"] == receipt["receipt_sha256"]
    assert inventory["objects"]["o8"]["bbox_xyxy"] == [64, 48, 128, 96]
    assert not data["objects"]
    host = initial_capture_result(ctx, capture, jpeg, inventory=inventory)["observations"][0]["data"]
    assert host["objects"] == inventory["objects"]
    assert host["inventory_scope"] == "semantic_2d_only"
    assert "on" not in host["objects"]["o8"]
    assert not frame_inventory(jpeg, data, dict(receipt, rows=[]))["objects"]
    with pytest.raises(ValueError):
        frame_inventory(jpeg, host, receipt)


def test_independent_relations_must_use_the_same_detector_ids(camera):
    jpeg, data, receipt, ctx, capture = camera
    review = {k: receipt[k] for k in ("run_id", "task_id", "observation_call_id",
                                        "image_sha256", "evidence_ref", "receipt_sha256")}
    review.update(synthetic=False, source_kind="visual_review",
                  boxes=[dict(box_id="o2", bottom_visible=True, fully_visible=True, occupancy="free")])
    result = observation_inventory(jpeg, data, receipt, relations=review)
    assert result["relation_review"]["boxes"]["o2"] == "conflict"
    host = initial_capture_result(ctx, capture, jpeg, inventory=result)["observations"][0]["data"]
    assert host["objects"]["o8"]["inside"] == "o2"
    assert host["objects"]["o2"]["has_items"] is True
    review["receipt_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        observation_inventory(jpeg, data, receipt, relations=review)


def test_archive_group_never_counts_box_contents():
    import json
    from scripts.review_619_observation import review_tables
    raw = dict(records={"F12": record(), "F11+F12": dict(record(), frames=[11, 12])})
    goal = dict(nouns=["cup"], count=1, destination="demo")
    result = review_tables(("const DATA=" + json.dumps(raw) + ";").encode(), goal=goal)
    assert result["skipped_multi_view"] == ["F11+F12"]
    assert result["sources"]["F12"]["group"]["shortfall"] == 1


@pytest.mark.parametrize("matches", [0, 1, 2])
def test_depth_reference_requires_a_unique_exact_match(monkeypatch, matches):
    from base64 import b64encode
    import json
    from scripts import review_619_observation as cli

    buf = BytesIO()
    image = Image.new("RGB", (320, 180))
    image.save(buf, "PNG")
    digest = sha256(image.tobytes()).hexdigest()
    raw = dict(records={"F12": record()},
               img={"12": "data:image/png;base64," + b64encode(buf.getvalue()).decode()})
    rows = [dict(snapshot=str(i)) for i in range(matches)]
    monkeypatch.setattr(cli, "_snapshot_index", lambda _: {digest: rows})
    result = cli.review_tables(("const DATA=" + json.dumps(raw)).encode(), captures="archive")
    source = result["sources"]["F12"]
    assert source["archive_lookup"]["depth_reference"] == (rows[0] if matches == 1 else None)
    assert source["inventory"]["inventory_scope"] == "semantic_2d_only"
    assert "depth_reference" not in source["inventory"]


@pytest.mark.parametrize("change", [
    dict(frames=[11, 12]), dict(frames=[True]), dict(frames=[11]), dict(image_size=[320, 180]),
    dict(observation_call_id="d"), dict(run_id="r2"), dict(task_id="t2"), dict(scene_version=True),
    dict(image_sha256="a" * 64), dict(camera_session="old"), dict(evidence_ref="coral:s:cam:13"),
    dict(archived=True), dict(simulated=True), dict(receipt_sha256="wrong"),
])
def test_reject_foreign_receipt(camera, change):
    jpeg, data, receipt, *_ = camera
    with pytest.raises(ValueError):
        frame_inventory(jpeg, data, dict(receipt, **change))


@pytest.mark.parametrize("change", [
    dict(on_id=8), dict(on_id=9), dict(id=2), dict(archived=True), dict(free_layers=[2]),
    dict(boxes={"B": [1, 2, 3, 4]}), dict(boxes={"A": [0, 0, 15, 1001]}),
    dict(boxes={"A": [1, 3, 1, 4]}), dict(boxes={"A": [0, 0, float("nan"), 80]}),
    dict(px={"12": [32, 18, 64, 36]}), dict(px={"13": [64, 48, 128, 96]}),
])
def test_reject_bad_rows(camera, change):
    jpeg, data, receipt, *_ = camera
    receipt["rows"][1].update(change)
    with pytest.raises(ValueError):
        frame_inventory(jpeg, data, receipt)


def test_cpu_review_pins_original_detections_and_allows_independent_support(camera, monkeypatch):
    from scene_memory.tabletop_semantics import MODEL_SHA, TabletopDetector
    from scene_memory.v6_log import digest

    jpeg, data, _, ctx, capture = camera
    boxes = {"table": [1, 2, 480, 300], "bowl": [8, 10, 40, 50]}

    def inspect(self, raw, *, include_context, raw_dir):
        assert raw == jpeg and include_context and raw_dir is None
        return {k: dict(status="unique", scope="semantic_2d_only", target_label=k,
                        model_sha256=MODEL_SHA, image_sha256=data["image_sha256"],
                        candidates=[dict(bbox_xyxy=box, scores=[.9, .9])]) for k, box in boxes.items()}

    monkeypatch.setattr(TabletopDetector, "__init__", lambda self, model: None)
    monkeypatch.setattr(TabletopDetector, "inspect", inspect)
    source = cpu_inventory(jpeg, data, "fixture")
    assert source["inventory_scope"] == "semantic_2d_only"
    assert source["receipt_sha256"] == digest(source["detector_receipt"])
    ids = {item["noun"]: oid for oid, item in source["objects"].items()}
    assert set(ids) == {"bowl", "table"} and "on" not in source["objects"][ids["bowl"]]
    review = {k: source[k] for k in ("run_id", "task_id", "observation_call_id",
                                       "image_sha256", "evidence_ref", "receipt_sha256")}
    review.update(synthetic=False, source_kind="visual_review",
                  support=[dict(object_id=ids["bowl"], table_id=ids["table"],
                                contact_visible=True, direct=True)])
    result = cpu_inventory(jpeg, data, "fixture", relations=review)
    host = initial_capture_result(ctx, capture, jpeg, inventory=result)["observations"][0]["data"]
    assert host["objects"][ids["bowl"]]["on"] == ids["table"]
    assert result["detector_receipt"] == source["detector_receipt"]
    assert result["receipt_sha256"] == digest(result["detector_receipt"])
    surface = dict(id="rack_seen", noun="rack", visible=True, review_ref="review-7",
                   bbox_xyxy=[400, 40, 630, 470])
    review["surfaces"] = [surface]
    with_rack = cpu_inventory(jpeg, data, "fixture", relations=review)
    assert "free_layers" not in with_rack["objects"]["rack_seen"]
    assert "rack_seen" not in with_rack["detector_receipt"]["semantic"]["objects"]
    review["layers"] = [dict(rack_id="rack_seen", layer=2, boundaries_visible=True,
                             fully_visible=True, occupancy="free")]
    checked = cpu_inventory(jpeg, data, "fixture", relations=review)
    assert checked["objects"]["rack_seen"]["free_layers"] == [2]
    assert checked["objects"]["rack_seen"]["source_kind"] == "visual_review"
    for change in (dict(noun="bowl"), dict(noun="table"), dict(visible=False),
                   dict(free_layers=[2]), dict(bbox_xyxy=[0, 0, 640, 481])):
        with pytest.raises(ValueError, match="independent surface"):
            cpu_inventory(jpeg, data, "fixture", relations=dict(review, surfaces=[dict(surface, **change)]))
    boxes["bowl"] = [8, 10, 50, 60]
    with pytest.raises(ValueError, match="independent observations"):
        cpu_inventory(jpeg, data, "fixture", relations=review)


@pytest.mark.parametrize("change", [
    dict(image_sha256="a" * 64), dict(archived=True), dict(frame_id=True),
    dict(objects={"x": {}}), dict(inventory_scope="semantic_2d_only"),
])
def test_cpu_rejects_foreign_or_existing_inventory_before_loading_weights(camera, change):
    jpeg, data, *_ = camera
    with pytest.raises(ValueError):
        cpu_inventory(jpeg, dict(data, **change), "missing.onnx")


def test_cpu_rejects_unpinned_model_or_profile(camera, tmp_path):
    jpeg, data, *_ = camera
    path = tmp_path / "fixture"
    path.write_text('{"profile":{"reference_sha256":"x","patch_xyxy":[1,2,3,4],"color_rgb":[1,2,3]}}')
    with pytest.raises(ValueError, match="unexpected pink profile"):
        cpu_inventory(jpeg, data, path, profile=path)
    with pytest.raises(ValueError, match="ONNX file size"):
        cpu_inventory(jpeg, data, path)


@pytest.mark.parametrize("inputs", [{}, {"receipt": b"{}", "model": "m"}, {"receipt": b"{}", "profile": "p"}])
def test_cpu_and_supplied_receipts_are_exclusive(inputs):
    from scripts.review_619_observation import review_folder

    with pytest.raises(ValueError, match="Choose one"):
        review_folder(None, **inputs)
