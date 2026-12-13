"""Synthetic shelf-relative arc measurements via the actual household verifier."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from scene_memory.shelf_placement import ShelfBowlEffect
from test_household_first_chain import run_first_chain
from test_household_placement_review import CHAIN
from test_shelf_placement import setup_review
from test_split_rim import scene, WINDOWS


def detect(data):
    with Image.open(BytesIO(data)) as im:
        rgb = np.asarray(im, dtype=np.int16)
    y, x = np.where(rgb[..., 0] - rgb[..., 1] > 60)
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    return dict(target_label="bowl", status="unique", profile_id="synthetic", scope="semantic_2d_only",
                image_sha256=sha256(data).hexdigest(), width=400, height=320, candidate_count=1,
                candidates=[dict(bbox_xyxy=box, clipped=False, competing_ids=[], needs_context=False)])


def test_auto_windows_require_moving_view_without_manual_windows():
    fixed, _ = setup_review(CHAIN, None)
    view = json.loads(fixed._view)
    view.update(width=400, height=320, bbox_xyxy=[80, 75, 320, 245], auto_rim_windows=True)
    with pytest.raises(ValueError):
        ShelfBowlEffect(CHAIN, None, view=view, detect=detect, read_review=fixed.read_review)
    with pytest.raises(ValueError, match="audit requires"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, audit_rim_registration=True, auto_rim_windows=False,
                                               auto_shelf_anchors=True), detect=detect,
                        read_review=fixed.read_review)
    with pytest.raises(ValueError, match="comparison requires"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, auto_rim_windows=False, compare_soft_rims=True),
                        detect=detect, read_review=fixed.read_review)
    with pytest.raises(ValueError, match="adaptive anchors require"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, adaptive_rim_anchors=True),
                        detect=detect, read_review=fixed.read_review)
    with pytest.raises(ValueError, match="smoothed comparison requires"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, compare_smooth_runs=True),
                        detect=detect, read_review=fixed.read_review)
    with pytest.raises(ValueError, match="rim runs require"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, recover_rim_runs=True),
                        detect=detect, read_review=fixed.read_review)
    with pytest.raises(ValueError, match="temporal comparison"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, auto_rim_windows=False, temporal_rims=True),
                        detect=detect, read_review=fixed.read_review)
    view.update(moving_shelf_anchors_xy=[[x, y] for x in (50, 200, 350) for y in (42, 278)])
    with pytest.raises(ValueError):
        ShelfBowlEffect(CHAIN, None, view=dict(view, auto_shelf_anchors=True), detect=detect,
                        read_review=fixed.read_review)
    with pytest.raises(ValueError, match="gradient limiting"):
        ShelfBowlEffect(CHAIN, None, view=dict(view, limit_rim_gradient=True), detect=detect,
                        read_review=fixed.read_review)
    view.update(rim_windows_xyxy=WINDOWS)
    with pytest.raises(ValueError):
        ShelfBowlEffect(CHAIN, None, view=view, detect=detect, read_review=fixed.read_review)


@pytest.mark.parametrize("mode,case,status", [
    ("manual", "run_return", "unknown"), ("manual", "run_still", "unknown"),
    ("manual", "partial_slide", "unknown"), ("manual", "partial_still", "unknown"),
    ("manual", "cover", "motion_2d"), ("manual", "edge_spot", "motion_2d"),
    ("manual", "camera", "consistent_2d"), ("manual", "slide_return", "motion_2d"),
    ("manual", "lost_right", "unknown"), ("manual", "occluded", "unknown"),
    ("auto", "camera", "consistent_2d"), ("auto", "slide_return", "motion_2d"),
    ("auto", "lost_right", "unknown"), ("auto", "occluded", "unknown"),
    ("auto", "missing_reference", "unknown"),
    ("anchors", "camera", "consistent_2d"), ("anchors", "slide_return", "motion_2d"),
    ("anchors", "untextured_reference", "unknown"), ("anchors", "occluded", "unknown"),
    ("audit", "camera", "consistent_2d"), ("audit", "slide_return", "motion_2d"),
    ("audit", "occluded", "unknown"), ("audit", "untextured_reference", "unknown"),
])
def test_registered_arcs_remain_diagnostic_through_agent(tmp_path, mode, case, status):
    reviews = []
    limited = case in ("cover", "edge_spot")
    runs = case.startswith("run_")
    temporal = runs or case in ("partial_slide", "partial_still", "occluded", "lost_right")
    expected_dx = {"cover": 5, "edge_spot": -5, "slide_return": 5, "partial_slide": 5}.get(case, 0)

    def build(chain, memory):
        fixed, control = setup_review(chain, memory)
        view = json.loads(fixed._view)
        view.update(width=400, height=320, bbox_xyxy=[80, 75, 320, 245],
                    moving_shelf_anchors_xy=[[x, y] for x in (50, 200, 350) for y in (42, 278)])
        if temporal:
            view["temporal_rims"] = True
        if runs:
            view.update(recover_rim_runs=True, compare_smooth_runs=True, adaptive_rim_anchors=True)
        if limited:
            view.update(compare_soft_rims=True, limit_rim_gradient=True)
        if mode == "audit":
            view["audit_rim_registration"] = True
            view["compare_soft_rims"] = True
        if mode in ("anchors", "audit"):
            del view["moving_shelf_anchors_xy"]
            view["auto_shelf_anchors"] = True
        if mode != "manual":
            view["auto_rim_windows"] = True
        else:
            view["rim_windows_xyxy"] = WINDOWS
        low, high = (160, 246) if mode in ("anchors", "audit") else (30, 190)
        background = np.random.default_rng(57).integers(low, high, (320, 400, 1), dtype=np.uint8)

        def read(scope):
            packet = json.loads(memory.read_resource(fixed.read_review(scope)))
            packet["view_sha256"] = provider.view_sha256
            shifts = (2, 0, -5, 8)
            if runs:
                frames = packet["frames"]
                frames[2:3] = [dict(frames[2], exposure_ns=200+j*250_000_000) for j in (1, 2, 3)]
                shifts = (2, 0, -2, -5, 3, 8)
            for i, (row, dx) in enumerate(zip(packet["frames"], shifts)):
                # At the intermediate sample, a slide exactly cancels camera motion.
                slide = expected_dx if i == 2 else 0
                missing = (i == 2 and case == "lost_right") or (i == 1 and case == "missing_reference")
                hidden = i == 2 and case == "occluded"
                image = np.repeat(background, 3, axis=2)
                if i == 1 and case == "untextured_reference":
                    image[:] = 220
                if case == "run_return" and i == 3:
                    slide = 5
                patch = scene(slide)
                if runs and 2 <= i <= 4:
                    patch[92:117, 36:80] = 185
                if i == 2 and case.startswith("partial_"):
                    patch[73:98, 36:72] = 185
                if i == 2 and case == "cover":
                    patch[75:87, 36:72] = 185
                if i == 2 and case == "edge_spot":
                    y, x = np.indices(patch.shape[:2])
                    patch[(patch[..., 0] == 222) & ((x-56)**2+(y-65)**2 < 64)] = 240
                image[75:245, 80:320] = patch
                if missing:
                    image[75:245, 210:320] = 160
                left = [155, 140, 175, 175] if i == 0 or hidden else [35, 120, 55, 160]
                image[left[1]:left[3], left[0]:left[2]] = 240
                buf = BytesIO()
                Image.fromarray(np.roll(image, dx, axis=1)).save(buf, "PNG")
                data = buf.getvalue()
                row.update(resource_id=memory.put_resource(data, "image/png").id,
                           image_sha256=sha256(data).hexdigest(), grasp="unknown" if hidden else row["grasp"],
                           target_xyxy=[130+slide+dx, 115, (190 if missing else 271+slide)+dx, 206],
                           hands=dict(left=[left[0]+dx, left[1], left[2]+dx, left[3]],
                                      right=[335+dx, 120, 355+dx, 160]))
            return memory.put_resource(json.dumps(packet).encode(), "application/json").id

        class Capture(ShelfBowlEffect):
            async def execute(self, identity, context):
                result = await super().execute(identity, context)
                reviews.append(json.loads(memory.read_resource(result.payload["review_resource_id"])))
                return result

        provider = Capture(chain, memory, view=view, detect=detect, read_review=read)
        return provider, control

    run_first_chain(tmp_path, "none", "effect_unknown", shelf_factory=build)
    review = reviews[0]
    assert review["checks"] == dict(stable=None, released=None, in_goal_zone=None)
    measures = review["moving_view"]
    assert ("smooth_rim_runs" in measures) == runs
    assert ("adaptive_rim_runs" in measures) == runs
    assert measures["rim_motion"]["status"] == status
    if case == "missing_reference":
        # Both later views are complete. Neither may replace the failed reference.
        assert measures["rim_selection"]["windows_xyxy"] is None
        assert measures["rim_motion"]["paired"] == 0
        return
    if mode == "audit":
        assert measures["soft_rim_motion"]["status"] == status
        shadow = measures["terminal_frames"][1]["soft_rim"]
        if case in ("occluded", "untextured_reference"):
            assert shadow["reason"] == "primary_unavailable" and shadow["offset_xy_px"] is None
        else:
            assert shadow["offset_xy_px"] == pytest.approx([5 if case == "slide_return" else 0, 0], abs=1)
        middle = measures["terminal_frames"][1]["rim_registration"]
        if case in ("occluded", "untextured_reference"):
            assert middle["reason"] == "primary_unavailable"
        else:
            assert measures["control_anchor_selection"]["anchors_xy"]
            assert middle["control"]["reason"] == "paired"
            assert middle["control_decision"] == middle["sampling_decision"] == "unchanged"
            assert len(middle["probes"]) == 4
            assert all(p["coordinate_bound_xy_px"] == [0, 0] for p in middle["probes"])
    elif limited:
        assert measures["soft_rim_motion"]["status"] == "motion_2d"
        shadow = measures["terminal_frames"][1]["soft_rim"]
        assert shadow["offset_xy_px"] == pytest.approx([expected_dx, 0], abs=1)
        assert shadow["left"]["score"] >= .85
    else:
        assert "soft_rim_motion" not in measures
        assert all("soft_rim" not in row for row in measures["terminal_frames"])
        assert "control_anchor_selection" not in measures
        assert all("rim_registration" not in row for row in measures["terminal_frames"])
    if mode in ("anchors", "audit"):
        anchors = measures["anchor_selection"]["anchors_xy"]
        if case == "untextured_reference":
            assert anchors is None and measures["registered"] == 0
            assert measures["rim_motion"]["paired"] == 0
            return
        assert anchors and "moving_shelf_anchors_xy" not in review["view"]
    else:
        assert "anchor_selection" not in measures
    if mode != "manual":
        left, right = measures["rim_selection"]["windows_xyxy"]
        assert 0 <= left[0] < 50 < left[2] <= 110 and 130 <= right[0] < 190 < right[2] <= 240
    else:
        assert "rim_selection" not in measures
    middle = measures["terminal_frames"][1]["rim"]
    if temporal:
        evidence = measures["temporal_rims"]
        if runs:
            adaptive = measures["adaptive_rim_runs"]
            assert adaptive["status"] == evidence["status"] and adaptive["recovered"] == 3
            assert all(a["banks"] == [[0], [4]] for a in adaptive["attempts"])
            smooth = measures["smooth_rim_runs"]
            assert smooth["status"] == evidence["status"] and smooth["recovered"] == 3
            assert all(a["method"] == "smooth_upper" for a in smooth["attempts"])
            assert evidence["direct"] == 2 and evidence["recovered"] == 3
            assert evidence["status"] == ("motion_2d" if case == "run_return" else "unknown")
            assert all(a["method"] == "upper" for a in evidence["attempts"])
            assert all(r["rim"]["reason"] == "missing_side" for r in measures["terminal_frames"][1:4])
            return
        assert evidence["status"] == ("motion_2d" if case == "partial_slide" else "unknown")
        assert evidence["recovered"] == int(case.startswith("partial_"))
    else:
        assert "temporal_rims" not in measures
    if case.startswith("partial_"):
        assert middle["reason"] == "missing_side" and middle["offset_xy_px"] is None
        assert evidence["attempts"][0]["offset_xy_px"] == pytest.approx([expected_dx, 0], abs=1)
    elif case == "lost_right":
        assert middle["reason"] == "missing_side" and middle["left"]["reason"] == "matched"
    elif case == "occluded":
        assert middle["reason"] == "hand_not_cleared"
    else:
        assert middle["offset_xy_px"] == pytest.approx([expected_dx, 0], abs=1)
