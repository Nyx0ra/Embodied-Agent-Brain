"""Measured camera pairs or in-memory fixtures. No plan, clicked pixel or skill."""
import json
from pathlib import Path

import numpy as np
import pytest

from scene_memory.cup_placement import propose_landing
from test_single_cup_vision import pixel_case


ZONE = (470, 310, 580, 420)


def desk(fault=None):
    def paint(rgb, z):
        z[:] = np.rint(1000 / (1.45 + .0025 * (np.arange(480)[:, None] - 365)))
        if fault == "wall":
            z[:] = 680
        elif fault == "drop":
            z[416:] = 0  # just beyond the footprint
        elif fault == "paper":
            rgb[367:374, 524:542] = 250
        elif fault == "void":
            z[376:382, 541:546] = 0
        elif fault == "bump":
            z[374:379, 525:532] -= 18
    view = pixel_case("place", change=paint)["view"]
    if fault == "overlap":
        view["observation"]["data"]["objects"]["a"] = dict(noun="cup", bbox_xyxy=[526, 361, 552, 387])
    if fault == "stale":
        view["capture"]["producer_age_s"] = .251
    if fault == "unbound":
        view["capture"]["after_call_id"] = None
    if fault in ("estimated_depth", "estimated_object", "occluded"):
        view["capture"][fault] = True
    if fault in ("jpeg", "depth"):
        view[fault] = b"?" + view[fault][1:]
    return view


def test_zone_only_constrains_centres_and_uses_full_measured_patch():
    view = desk()
    row = propose_landing(view, zone=[525, 365, 526, 366], footprint_px=84)
    assert row["decision"] == "candidate", row
    assert (row["x"], row["y"]) == (525, 365)
    assert row["bbox_xyxy"] == [480, 320, 571, 411] and row["measured_pixels"] == 841
    assert row["recorded_time_only"] and row["frame"] == view["capture"]["web_frame_id"]
    start = view["capture"]["dexhand"]["stamp"] + .05
    expired = propose_landing(view, zone=ZONE, footprint_px=84, now_s=iter([start, start + .21]).__next__)
    assert expired["reason"] == "stale_frame" and "x" not in expired
    # A shift is allowed only within the given target zone.
    shifted = propose_landing(desk("overlap"), zone=[410, 320, 526, 366], footprint_px=84)
    assert shifted["decision"] == "candidate" and shifted["bbox_xyxy"][2] <= 526


@pytest.mark.parametrize("fault", ["wall", "drop", "paper", "void", "bump", "overlap", "stale", "unbound",
                                   "estimated_depth", "estimated_object", "occluded", "jpeg", "depth"])
def test_pause_instead_of_falling_back_or_shifting_outside_zone(fault):
    row = propose_landing(desk(fault), zone=(525, 365, 526, 366), footprint_px=84)
    assert row["decision"] == "pause" and "x" not in row and not row["sent"]


@pytest.mark.parametrize("fault", [dict(footprint_px=True), dict(footprint_px=-10), dict(hand="left"),
                                   dict(side="right"), dict(zone=(50, 20, 200, 300)),
                                   dict(zone=(610, 300, 641, 340)), dict(zone=(620, 320, 640, 380))])
def test_no_other_side_or_truncated_support(fault):
    args = dict(zone=ZONE, footprint_px=84)
    assert propose_landing(desk(), **{**args, **fault})["decision"] == "pause"


@pytest.mark.parametrize("number", [25, 27, 29])
def test_retained_view_without_manual_selection(number):
    root = Path(__file__).resolve().parents[1] / "data/cup-review" / f"window-{number:08d}"
    if not root.is_dir():
        pytest.skip("local retained window unavailable")
    folder, = root.glob("transfer-*/view2")
    cap = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
    view = dict(capture=cap, jpeg=(folder / "color.jpg").read_bytes(),
                depth=(folder / "depth-002.png").read_bytes())
    row = propose_landing(view, zone=ZONE, footprint_px=84)
    assert row["decision"] == "candidate", row
    assert row["image_sha256"] == cap["sha256"] and row["depth_sha256"] == cap["depth_sha256"]
    assert ZONE[0] <= row["x"] < ZONE[2] and ZONE[1] <= row["y"] < ZONE[3]
    assert .18 < row["depth_m"] < 1.1 and row["measured_pixels"] >= 40
    assert not any(row[k] for k in ("sent", "execution_authorized", "physical_result_verified",
                                    "reach_verified", "collision_free_verified"))
