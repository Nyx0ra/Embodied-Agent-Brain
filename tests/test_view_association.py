"""Synthetic measurements and controlled logits at the real table-search tool boundary."""
import asyncio
from copy import deepcopy
from io import BytesIO
import json

from PIL import Image, ImageDraw
from primitive_vla.planning import Decision
import pytest

from scene_memory.host_bridge import build_task_service
from scene_memory.table_search import TOOL
from scene_memory.view_association import review_pair
from scripts.replay_619_view_association import summarize_pairs
from test_bowl_appearance import setup, visual_visit
from test_semantic_table_search import ControlledOutputs, detector
from test_table_search import QUERY


def read(agent, session):
    call = Decision("call_tool", {"name": TOOL, "arguments": {}})
    output = asyncio.run(agent._dispatch(session, call, 0, 5))
    assert output["status"] == "completed"
    return output["result"]["payload"]


def replay(path, camera_x, object_x, *, enabled=True, fault=None):
    """Two similar bowls at x=0.7 and x=1.3. An opaque screen hides the intervening view.

    Endpoints have identical pixels across the two scenes. One visible bowl
    per view, 400 px focal length and 1 m range. The other is out of view.
    No track labels, graph edges or identities go into the tool.
    """
    agent = build_task_service(None, path).agent
    model = detector()
    opts = dict(review_associations=True) if enabled else {}
    search = setup(agent, model, with_edge=False, **opts)
    session = agent.create_session(QUERY, "g1", "fixture")
    endpoints, measurements, frames = [], [], []
    for seq, cam, x in [(1, .6, .7), (3, camera_x, object_x)]:
        u = round(120 + 400 * (x - cam))
        args = visual_visit(search, session, seq, centers=(u,))
        capture = args["capture"]
        capture.pop("table_projection")
        capture["exposure"]["exposure_start_ms"] = 100 + seq * 100
        scope = capture["scope"]
        endpoints.append(dict(hypothesis_id=args["hypothesis_id"], observe_call_id=capture["call_id"],
                              exposure_start_ms=capture["exposure"]["exposure_start_ms"],
                              image_sha256=capture["image_sha256"], bbox_xyxy=[u-31, 61, u+32, 110]))
        measurements.append(dict(observe_call_id=capture["call_id"], source_ref=f"sample/{seq}",
                                 pose_ref=f"pose/{seq}", calibration_ref="cal/1", registered_verified=True,
                                 exposure_end_upper_ms=110 + seq * 100,
                                 center_m=[x, 2., .85], error_m=.01, camera_m=[cam, 1., .85], camera_error_m=.01))
        model.session = ControlledOutputs([("bowl", u + .5, 6, 6)])
        if seq == 3:
            binding = dict(endpoints=endpoints, target_label="bowl", clock_id="common",
                           **{k: scope[k] for k in ("scene_digest", "map_version", "table_id", "coordinate_frame")})
            proof = dict(binding=binding, measurements=measurements, unit="metre", unchanged_verified=True,
                         static_interval_ref="fixture/fixed-through-1-to-3",
                         min_separation_m=.35, separation_ref="fixture/spacing")
            # Untrusted camera fields must never substitute for the host's proof.
            capture["pair_evidence"] = deepcopy(proof)
            if enabled and fault != "missing":
                args["pair_evidence"] = proof
                if fault:
                    fault(proof)
        report = search.record_visit(session, **args)
        assert report["visual"]["candidates"][0]["bbox_xyxy"] == endpoints[-1]["bbox_xyxy"]
        frames.append(report["visual"])
        if seq == 1:
            assert "view_association" not in read(agent, session)
            # The hidden frame is an intermediate detector control, not a third
            # visit or an excuse to bypass the two-visit cap.
            screen = Image.open(BytesIO(args["rgb"])).convert("RGB")
            ImageDraw.Draw(screen).rectangle((0, 40, 239, 140), fill="grey")
            buffer = BytesIO()
            screen.save(buffer, format="JPEG")
            hidden = detector().inspect(buffer.getvalue())["bowl"]
            assert hidden["status"] == "not_detected"
            assert review_pair(frames[0], hidden)["relation"] == "unknown"
    assert review_pair(hidden, frames[1])["relation"] == "unknown"
    progress = read(agent, session)
    assert progress["latest_review"]["verdict"] == "uncertain"
    assert progress["latest_review"]["checks"]["target_visible_on_table"] == "unknown"
    assert not progress["allows_3d_object_binding"] and progress["search_status"] == "unresolved"
    assert progress["visits_remaining"] == 1 and not progress["candidates"][0]["can_review"]
    assert not agent.ledgers and {c.name for c in agent.router.calls.values()} == {TOOL}
    return progress, frames, agent, session, proof


def test_same_pixels_across_scenarios_and_single_frame_control(tmp_path):
    rows = []
    original, baseline, *_ = replay(tmp_path / "off", .8, .7, enabled=False)
    assert "view_association" not in original
    for case, cam, x, fault, truth in [
        ("occlusion", .8, .7, None, "same"),
        ("lookalike", 1.4, 1.3, None, "different"),
        ("unmeasured", .8, .7, "missing", None),
    ]:
        progress, frames, agent, session, proof = replay(tmp_path / case, cam, x, fault=fault)
        assert frames == baseline and progress["next_observation"] == original["next_observation"]
        result = progress["view_association"]
        assert result["advisory_only"] and result["relation"] == (truth or "unknown")
        assert result["grouped_candidates"] == (1 if truth == "same" else 2)
        rows.append({"review": result, "truth": truth})
        replies = json.loads(agent.memory.read_resource(progress["latest_review"]["evidence_refs"]["replies_id"]))
        assert replies.get("pair_evidence") == (proof if fault is None else None)
        agent.household_epoch = "superseded"
        assert read(agent, session)["view_association"]["relation"] == "unknown"
    score = summarize_pairs(rows)
    assert score["labelled_pairs"] == 2 and score["pairs"] == 3
    assert score["single_frame"] == dict(candidate_occurrences=6, unknown_pairs=3,
                                         false_merges=0, duplicate_candidates=1)
    assert score["pair_review"] == dict(candidate_occurrences=5, unknown_pairs=1,
                                        false_merges=0, duplicate_candidates=0)
    print("synthetic", json.dumps(score, sort_keys=True))
    unlabelled = summarize_pairs(rows[2:])
    for method in ("single_frame", "pair_review"):
        assert unlabelled[method]["false_merges"] is unlabelled[method]["duplicate_candidates"] is None
    assert summarize_pairs([dict(rows[0], truth="different")])["pair_review"]["false_merges"] == 1


@pytest.mark.parametrize("fault", [
    lambda p: p.update(unchanged_verified=False),
    lambda p: p.update(unit="mm"),
    lambda p: p.update(min_separation_m=.015),
    lambda p: p["binding"].update(map_version="old"),
    lambda p: p["binding"]["endpoints"][0].update(image_sha256="0" * 64),
    lambda p: p["binding"]["endpoints"][0].update(bbox_xyxy=[1, 2, 3, 4]),
    lambda p: p["binding"]["endpoints"][1].update(hypothesis_id="foreign"),
    lambda p: p["measurements"].reverse(),
    lambda p: p["measurements"][0].pop("calibration_ref"),
    lambda p: p["measurements"][0].update(registered_verified=False),
    lambda p: p["measurements"][0].update(error_m=True),
    lambda p: p["measurements"][0].update(exposure_end_upper_ms=400),
    lambda p: p["measurements"][1].pop("exposure_end_upper_ms"),
    lambda p: p["measurements"][1].update(center_m=[.8, 2., .85]),
    lambda p: p["measurements"][1].update(camera_m=[.6, 1., .85]),
])
def test_invalid_measurements_cannot_merge_or_split(tmp_path, fault):
    state, *_ = replay(tmp_path, .8, .7, fault=fault)
    result = state["view_association"]
    assert result["relation"] == "unknown" and result["grouped_candidates"] == 2


def test_direct_review_refuses_incomplete_or_replayed_bindings(tmp_path):
    _, frames, _, _, proof = replay(tmp_path, .8, .7)
    for invalidate in (
        lambda p: p["binding"].pop("coordinate_frame"),
        lambda p: p["binding"]["endpoints"][1].update(observe_call_id="observe-1"),
        lambda p: p["measurements"][0].update(error_m=float("nan")),
        lambda p: p["measurements"][0].update(camera_m=[.6, 1., float("inf")]),
        lambda p: p["measurements"][0].update(center_m=[.72, 2., .85]),
    ):
        bad = deepcopy(proof)
        invalidate(bad)
        assert review_pair(*frames, proof=bad, binding=bad["binding"])["relation"] == "unknown"
    missing = review_pair(None, frames[1])
    assert missing["candidate_counts"] == [None, 1] and missing["grouped_candidates"] is None
    score = summarize_pairs([dict(truth=None, review=missing)])
    assert score["single_frame"]["candidate_occurrences"] is None
    with pytest.raises(ValueError):
        summarize_pairs([dict(truth="different", review=missing)])
    for alternate in (
        frames[0],
        dict(frames[1], target_label="cup"),
        dict(frames[1], profile_id="another-detector"),
        dict(frames[1], status="ambiguous", candidate_count=2, candidates=frames[1]["candidates"] * 2),
    ):
        review = review_pair(frames[0], alternate, proof=proof, binding=proof["binding"])
        assert review["relation"] == "unknown"
        assert review["grouped_candidates"] == review["single_frame_candidates"]
