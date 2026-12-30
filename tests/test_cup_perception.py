"""Controlled pairs without any operator ROI, camera, model or skill calls."""
import numpy as np
import pytest

from scene_memory.cup_perception import locate_cup
from test_single_cup_vision import pixel_case


def _view(*, cx=350, held=False, finger=True, change=None):
    def scene(rgb, depth):
        rgb[:] = [151, 92, 63]
        depth[:] = 670
        top, width, distance = (370, 116, 395) if held else (258, 80, 558)
        yy, xx = np.ogrid[:480, :640]
        inner = ((xx - cx) / (.5 * width)) ** 2 + ((yy - top) / (.30 * width)) ** 2
        body = (abs(xx - cx) <= width // 2) & (yy >= top) & (yy < top + 1.18 * width)
        cup = body | (inner <= 1)
        rgb[cup] = [75, 171, 162]
        rgb[(inner <= 1) & (inner > .70)] = [151, 243, 244]
        depth[cup] = distance
        depth[inner <= 1] += 50
        if held and finger:
            rgb[415:, cx + 60:cx + 87] = [235, 243, 245]
            depth[415:, cx + 60:cx + 87] = 377
        if change:
            change(rgb, depth)

    view = pixel_case(change=scene)["view"]
    for key in ("dexhand", "baseline_dexhand"):
        view["capture"][key]["meta"]["intrinsics"].update(fx=605., fy=605.)
    return {k: view[k] for k in ("jpeg", "depth", "capture")}


@pytest.mark.parametrize("cx", [140, 350, 515])
def test_point_follows_pixels_without_annotations(cx):
    view = _view(cx=cx)
    row = locate_cup(view)
    assert row["decision"] == "candidate", row
    assert abs(row["x"] - cx) < 10 and 285 < row["y"] < 345
    assert row["depth_m"] == pytest.approx(.558)
    assert row["bbox_xyxy"][0] < cx < row["bbox_xyxy"][2]
    assert row["method"] == "side" and row["hand"] == "right"
    assert row["frame"] == view["capture"]["web_frame_id"] and row["recorded_time_only"]
    assert not row["execution_authorized"] and not row["physical_result_verified"] and not row["sent"]
    view.update(selection={"x": 1, "y": 2}, observation={"objects": {}}, request={"method": "auto"})
    assert locate_cup(view) == row
    assert locate_cup(view, held=True)["decision"] == "pause"


def test_held_is_only_a_visible_surface_with_hand_context():
    view = _view(held=True)
    result = locate_cup(view, held=True)
    assert result["decision"] == "candidate" and result["held"], result
    assert not result["fully_visible"] and not result["stable_verified"]
    assert result["reason"] == "held_surface_only" and not result["allows_motion"]
    assert locate_cup(view)["decision"] == "pause"
    assert locate_cup(_view(held=True, finger=False), held=True)["decision"] == "pause"


@pytest.mark.parametrize("problem", ["two", "other", "blocked", "colour", "no_rim",
                                     "bright_block", "flat_print", "missing_depth", "truncated"])
def test_ambiguous_or_unmeasured_scene_pauses(problem):
    def change(rgb, depth):
        if problem == "two":
            rgb[:, 50:150] = rgb[:, 300:400]
            depth[:, 50:150] = depth[:, 300:400]
        elif problem == "other":
            rgb[300:390, 105:180] = [220, 210, 230]
            depth[300:390, 105:180] = 554
        elif problem == "blocked":
            rgb[290:320, 290:365] = [235, 215, 210]
        elif problem == "colour":
            rgb[:] = [180, 90, 110]
        elif problem == "no_rim":
            rgb[rgb[:, :, 1] > 220] = [75, 171, 162]
        elif problem == "bright_block":
            rgb[224:358, 310:391] = [150, 235, 235]
            depth[224:358, 310:391] = 550
        elif problem == "flat_print":
            depth[:] = 660
        elif problem == "missing_depth":
            depth[284:344, 320:389] = 0

    result = locate_cup(_view(change=change, cx=28 if problem == "truncated" else 350))
    assert result["decision"] == "pause" and "x" not in result, result


@pytest.mark.parametrize("problem", ["jpeg", "depth", "frame", "age", "session", "stale", "regressed"])
def test_original_pair_and_age_required(problem):
    view = _view()
    cap = view["capture"]
    start = cap["dexhand"]["stamp"] + cap["producer_age_s"]
    now = start
    if problem in ("jpeg", "depth"):
        view[problem] = _view(cx=220)[problem]
    elif problem == "frame":
        cap["web_frame_id"] += 1
    elif problem == "age":
        cap["producer_age_s"] = float("nan")
    elif problem == "session":
        cap["baseline_dexhand"]["meta"]["stream_epoch"] = "elsewhere"
    elif problem == "stale":
        now = iter([start, start + .201]).__next__
    elif problem == "regressed":
        now = iter([start, start - .01]).__next__
    result = locate_cup(view, now_s=now)
    assert result["decision"] == "pause" and not result["sent"], result
