from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from scene_memory.local_recheck import Target, Trace, review
from scene_memory.tabletop_semantics import MODEL_SHA
from scene_memory.window_consensus import decide, observation, review_windows, shifted


def vote(i, kind="unique", x=10):
    box = (x, 10, x+40, 50)
    return dict(kind=kind, boxes=[box, box] if kind in ("unique", "overlap_only") else [],
                rect=(0, 0, 90+i, 100), digest=str(i))


def test_prefix_evidence_and_budget():
    pair = [vote(1), vote(2, "overlap_only")]
    assert decide(pair[:1])["next"] == "inspect_same_image"
    assert decide(pair)["reason"] == "unique_with_support"
    assert decide(pair, strict=True)["status"] == "unknown"
    assert decide([vote(1, "overlap_only"), vote(2, "overlap_only")], budget=2)["status"] == "unknown"
    assert decide([vote(1), vote(2)])["next"] == "verify_identity"
    none = [vote(1, "no_signal"), vote(2, "no_signal")]
    assert decide(none)["next"] == "request_new_view"
    assert decide(none, stop_empty=False)["next"] == "inspect_same_image"
    assert decide(none+[vote(3)])["reason"] == "unconfirmed"
    assert decide([vote(1), vote(2, x=22)])["next"] == "clarify_target"
    assert decide([vote(1), vote(2, "outside_target")])["status"] == "unknown"


def test_duplicate_evidence_never_counts():
    for b in [vote(1), dict(vote(2), digest="1"), dict(vote(2), rect=vote(1)["rect"])]:
        with pytest.raises(ValueError):
            decide([vote(1), b])
    with pytest.raises(ValueError):
        decide([vote(1)], budget=True)


def test_mirror_overlap_can_only_support():
    c = dict(scores=[.8, None], bbox_xyxy=[10, 10, 40, 50], clipped=False, needs_context=False,
             competing_ids=[])
    b = dict(c, scores=[None, .9])
    result = dict(width=100, height=100, image_sha256="digest", status="ambiguous",
                  reason="multiple_candidates", candidate_count=2, candidates=[c, b])
    rect = (4, 4, 104, 104)
    v = observation(rect, result, (12, 12, 43, 52))
    assert v["kind"] == "overlap_only" and v["boxes"][0] == (14, 14, 44, 54)
    assert observation(rect, result, (80, 80, 100, 100))["kind"] == "outside_target"
    b["competing_ids"] = [41]
    assert observation(rect, result, None)["kind"] == "inconclusive"
    b["bbox_xyxy"] = [50, 50, 80, 90]
    assert observation(rect, result, None)["kind"] == "competing_regions"


def test_alignment_and_bounds():
    assert shifted((0, 0, 30, 50), (100, 100), -3, 3) == (0, 3, 30, 53)
    assert shifted((70, 50, 100, 100), (100, 100), scale=1.2) == (64, 40, 100, 100)
    with pytest.raises(ValueError):
        shifted((1, 2, 4, 6), (20, 20), scale=float("nan"))


def fixture():
    im = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(im).rectangle((125, 125, 174, 174), fill="pink")
    buf = BytesIO()
    im.save(buf, format="PNG")
    data = buf.getvalue()
    return data, Trace(Target("task", "station"), 1., sha256(data).hexdigest(),
                       im.size, (125, 125, 175, 175))


def visual(data):
    w, h = Image.open(BytesIO(data)).size
    x, y = w//2, h//2
    box = (x-25, y-25, x+25, y+25)
    return dict(image_sha256=sha256(data).hexdigest(), status="unique", reason="consistent_2d_candidate",
                model_sha256=MODEL_SHA, profile_id="fixture", target_label="bowl", width=w, height=h,
                scope="semantic_2d_only", candidates=[dict(bbox_xyxy=box, reflected_box=box)],
                weak_proposals=[])


def test_opt_in_corroborates_original_coordinates_once_per_crop():
    data, trace = fixture()
    full = dict(visual(data), status="poor_quality")
    calls = []

    def inspect(patch):
        calls.append(patch)
        return visual(patch)

    _, result = review(trace.target, 1., data, full, inspect, consensus=True)
    assert result["calls"] == len(calls) == 2 and calls[0] != calls[1]
    assert result["boxes"][0] == trace.region and result["status"] == "candidate"
    assert not result["allows_motion"] and not result["allows_3d_object_binding"]
    with pytest.raises(ValueError):
        review(trace.target, 1., data, full, lambda _: full, consensus=True)
    with pytest.raises(ValueError):
        review_windows(trace, data+b"x", (40, 40, 260, 260), inspect)


def test_three_windows_stop_at_cap_without_automatically_promoting_one_hit():
    data, trace = fixture()
    calls = []

    def inspect(patch):
        calls.append(1)
        result = visual(patch)
        return result if len(calls) == 1 else dict(result, status="poor_quality", candidates=[])

    result = review_windows(trace, data, (50, 50, 250, 250), inspect)
    assert len(calls) == 3 and result["next"] == "request_new_view"
    assert result["status"] == "unknown" and not result["boxes"]


def test_proposal_is_a_lead_and_still_requires_identity_check():
    data, trace = fixture()
    full = dict(visual(data), status="poor_quality")
    _, result = review(trace.target, 0., data, full, visual, proposal_only=True)
    assert result["status"] == "proposal" and result["calls"] == 1
    assert result["next"] == "verify_identity" and result["reason"] == "single_window_only"
    assert not result["allows_3d_object_binding"] and not result["allows_motion"]
    assert decide([vote(1, "outside_target")], proposal_only=True)["next"] == "clarify_target"
    assert decide([vote(1, "overlap_only")], proposal_only=True)["next"] == "inspect_same_image"
    with pytest.raises(ValueError):
        review(trace.target, 0., data, full, visual, proposal_only=True, consensus=True)
