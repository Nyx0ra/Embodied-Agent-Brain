"""Read-only CLI acceptance with a generated observe-only folder and offline receipts."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import pytest

from scripts import review_619_observation as cli
from test_topagent_steps import _image


def test_saved_run_joins_only_the_same_cup_review(tmp_path, monkeypatch):
    entry = pytest.importorskip("agent_v1.observe_only")
    brain = os.environ.get("AGENT_V1_BRAIN_ROOT")
    if not brain or not Path(brain).exists():
        pytest.skip("TopAgent pinned selector is not available")
    run = tmp_path / "control"
    jpeg = _image(2)
    checksum = sha256(jpeg).hexdigest()
    camera = dict(serial="dev", session="camera", frame_id=12, baseline_frame_id=11, device_timestamp_ms=620,
                  baseline_timestamp_ms=600, producer_age_s=.03, image_size=[640, 480],
                  map_version="fixture-map", sha256=checksum)
    # Supply data directly. Even resolving an external reader is a test failure.
    monkeypatch.setattr(entry, "_camera_reader", lambda: pytest.fail("camera provider must not be loaded"))
    entry.capture_once(run, lambda: (camera, jpeg))
    originals = {path: path.read_bytes() for path in run.iterdir()}
    control = json.loads(originals[run / "capture.json"])
    event = next(json.loads(line) for line in originals[run / "events.jsonl"].splitlines()
                 if json.loads(line)["event"] == "tool_result")
    oid = event["result"]["observations"][0]
    link = {key: control[key] for key in ("run_id", "task_id", "observation_call_id")}
    link.update(image_sha256=checksum, evidence_ref="coral:dev:camera:12", receipt_sha256="b"*64)
    rows = [
        dict(id=1, label="table", color="brown", boxes={"A": [5, 5, 980, 980]}),
        dict(id=2, label="cup", color="blue", on_id=1, boxes={"A": [20, 10, 120, 110]}),
        dict(id=3, label="cup", color="white", on_id=1, boxes={"A": [480, 220, 580, 420]}),
    ]
    packet = dict(link, model="fixture", frames=[12], image_size=[640, 480], rows=rows)
    review = dict(link, synthetic=False, source_kind="visual_review",
                  support=[dict(object_id=i, table_id="o1", direct=True, contact_visible=True) for i in ("o2", "o3")])
    cup = dict(link, observation_id=oid, verified=True, independent_of_executor=True, source_kind="visual_review",
               review_ref="marker-track", object_id="o2", table_id="o1", same_surface=True, src=0, dst=1,
               destination_free=True, demo_slots=["blue", None, "white"], interior_visible=True, empty=True,
               identity_method="physical_marker", identity_ref="marker-image", instance_id="real-role-fixture")
    args = ["review_619_observation", "--run", str(run), "--brain-root", brain]
    for name, data in (("receipt", packet), ("relations", review), ("cup-evidence", cup)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        args.extend(["--" + name, str(path)])
    out = tmp_path / "review.json"
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(out)])
    cli.main()
    report = json.loads(out.read_bytes())
    assert report["host"]["host_link_verified"] and report["needs"]["02"]["status"] == "facts_established"
    assert report["needs"]["02"]["facts"]["target_cup_empty"]["source"] == "manual"
    assert report["needs"]["05"]["status"] == "needs_observation"
    assert report["execution_authorized"] is report["physical_result_verified"] is report["sent"] is False
    with pytest.raises(FileExistsError):
        cli.main()
    altered = cli.review_folder(run, json.dumps(packet).encode(), relations=json.dumps(review).encode(),
                                brain_root=brain, cup_evidence=json.dumps(dict(cup, observation_id="other")).encode())
    assert altered["needs"]["02"]["status"] == "needs_observation"
    assert {p: p.read_bytes() for p in run.iterdir()} == originals


def test_archived_cpu_matches_original_bytes_and_rejects_replacement(tmp_path):
    rgb = _image(5)
    digest = sha256(rgb).hexdigest()
    path = tmp_path / "input.jpg"
    path.write_bytes(rgb)
    inventory = dict(archived=True, source_id="f", source_kind="archived_rgb", evidence_ref=digest, objects={})
    raw = json.dumps(dict(execution_authorized=False, model_sha256="a"*64,
                          rows=[dict(image=path.name, inventory=inventory, semantic=dict(image_sha256=digest))])).encode()
    facts = cli.review_cpu_history(raw, tmp_path)["sources"]["f"]["needs"]["05"]["facts"]
    assert facts["rack_candidate"]["reason"] == "detector_category_unsupported"
    path.write_bytes(_image(7))
    with pytest.raises(ValueError, match="Mismatched detector"):
        cli.review_cpu_history(raw, tmp_path)


def test_table_caption_is_not_a_structured_color_or_an_alignment():
    raw = json.dumps([dict(id=374, object_tag="table", caption="Dark brown worktable")]).encode()
    entry = dict(needs={"02": dict(facts=dict(brown_table_candidate=dict(value="local-table")))})
    pair = cli.compare_table_attributes(raw, {"view": entry})
    assert pair["map_tables"]["o374"]["color"] is None
    assert pair["local_tables"]["view"]["value"] == "local-table"
    assert pair["instance_alignment"] == "unknown" and pair["map_updated"] is False
