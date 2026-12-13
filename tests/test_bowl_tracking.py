"""Synthetic motion and colour tests. No real recording or object identity."""
from fractions import Fraction

import numpy as np
import pytest

from scene_memory.bowl_appearance import BowlAppearance
from scene_memory.bowl_tracking import PropTracker, prop_regions


PROFILE = BowlAppearance("a"*64, (0, 0, 12, 12), (204, 136, 166))
BOX = (20, 28, 50, 52)
FAR = (104, 28, 134, 52)
NEAR = (25, 25, 55, 49)


def image(*regions):
    y, x = np.mgrid[:80, :160]
    rgb = np.zeros((80, 160, 3), dtype=np.uint8)
    for u, v, r, b in regions:
        mask = ((x-(u+r)/2)/((r-u)/2))**2 + ((y-(v+b)/2)/((b-v)/2))**2 < 1
        rgb[mask] = np.array(PROFILE.color_rgb) + (y[mask, None] - 35)*2
    return rgb


def push(tracker, t, *boxes, value=None):
    frame = image(*boxes)
    frame[0, 0, 0] = t if value is None else value
    return tracker.update(source="a", pts=t, rgb=frame, boxes=list(boxes))


def started():
    tracker = PropTracker("a", Fraction(1, 30))
    assert push(tracker, 1, BOX).observed_box is None
    assert push(tracker, 2, BOX).observed_box is None
    assert push(tracker, 3, BOX).track == 1
    return tracker


def test_real_region_extraction_through_track_midsequence_occlusion():
    tracker = PropTracker("a", Fraction(1, 30))
    seen = []
    for t in range(1, 10):
        frame = image(BOX, FAR) if t == 4 else image() if t in (5, 6) else image(BOX)
        frame[0, 0, 0] = t
        boxes = prop_regions(frame, PROFILE)
        seen.append(tracker.update(source="a", pts=t, rgb=frame, boxes=boxes))
    assert [r.state for r in seen] == ["pending", "pending", "observed", "observed", "gap", "gap",
                                       "pending", "pending", "resumed"]
    assert seen[3].observed_box == seen[8].observed_box == (21, 29, 50, 52)
    assert all(not r.observed_box and not r.track for r in seen[4:8])
    assert seen[8].track == 1


def test_initial_and_local_competition_retire_the_hypothesis():
    tracker = started()
    assert push(tracker, 4, BOX, NEAR).state == "ambiguous"
    assert push(tracker, 5, BOX, FAR).state == "ambiguous"
    assert [push(tracker, i, NEAR).track for i in range(6, 9)] == [None, None, 2]


@pytest.mark.parametrize("other", [FAR, (20, 28, 32, 39)])
def test_no_jump_on_scale_or_position_change(other):
    tracker = started()
    assert push(tracker, 4, other).state == "gap"
    assert push(tracker, 5, other).observed_box is None
    assert push(tracker, 6, other).observed_box is None


def test_occlusion_timeout_or_missing_stream_restarts_from_scratch():
    tracker = started()
    for i in range(4, 17):
        assert push(tracker, i).observed_box is None
    assert [push(tracker, i, BOX).track for i in (17, 18, 19, 26, 27, 28)] == [None, None, 2, None, None, 3]


def test_replay_does_not_count_toward_confirmation():
    tracker = started()
    assert push(tracker, 4, BOX, value=1).state == "repeat"
    assert [push(tracker, i, BOX).track for i in range(5, 8)] == [None, None, 2]


@pytest.mark.parametrize("bad", [dict(source="b"), dict(pts=3), dict(pts=2), dict(pts=True),
                                 dict(boxes=[(0, 1, 20, 30)]), dict(boxes=[(20, 5, 19, 7)]),
                                 dict(boxes=[(20, 5, 21, np.nan)]), dict(rgb=image()[:64]),
                                 dict(rgb=image().astype(float))])
def test_bad_stream_input(bad):
    with pytest.raises(ValueError):
        started().update(**(dict(source="a", pts=4, rgb=image(), boxes=[]) | bad))


def test_no_region_on_blank_clipped_or_flat_patch():
    assert prop_regions(image(), PROFILE) == []
    assert prop_regions(image((-3, 12, 20, 35)), PROFILE) == []
    frame = image()
    frame[20:40, 20:40] = PROFILE.color_rgb
    assert prop_regions(frame, PROFILE) == []
    with pytest.raises(ValueError):
        prop_regions(frame[:, :, 0], PROFILE)


def test_spot_scoring_requires_same_pts_and_keeps_unclear_separate():
    from scripts.score_619_prop_track import VIDEO_SHA, _score

    stream = dict(time_base="1/600", width=320, height=160)
    rows = [dict(pts=i, state="pending", regions=[BOX], observed_box=None, track=None) for i in (10, 20)]
    data = dict(video_sha256=VIDEO_SHA, stream=stream, scale_to_original=2, frames=rows)
    marked = [dict(group="followup", pts=10, visibility="partial", bbox_xyxy=[40, 56, 100, 104]),
              dict(group="followup", pts=20, visibility="unclear", bbox_xyxy=None)]
    ref = dict(video_sha256=VIDEO_SHA, time_base="1/600", resolution=[320, 160], frames=marked)
    report = _score(data, ref, stream, [10, 20])
    assert report["counts"]["disagreement"]["single"] == {"match": 1, "unscored_box": 1}
    assert report["counts"]["followup"]["track"] == {"abstain": 1, "unscored_abstain": 1}
    for bad in (marked[:1], marked*2, [marked[0], dict(marked[1], pts=21)]):
        with pytest.raises(ValueError):
            _score(data, dict(ref, frames=bad), stream, [10, 20])


def test_pixel_span_is_unknown_if_track_breaks_even_between_matching_endpoints():
    from scripts.score_619_prop_track import _window

    data = [dict(pts=t, track=1, observed_box=b, regions=[b]) for t, b in ((0, BOX), (300, NEAR), (600, BOX))]
    assert _window(data, 0, 1)["center_span_px"] == [10, 6]
    data[1].update(observed_box=None)
    assert _window(data, 0, 1)["center_span_px"] is None
    data[1].update(track=2, observed_box=BOX)
    assert _window(data, 0, 1)["center_span_px"] is None
