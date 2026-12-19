"""Offline slot reading rejects missing evidence and motion in the 04 phone view."""
import numpy as np
import pytest

from scene_memory.cup_rgb_trial import _slots, consensus


def scene():
    image = np.full((180, 320, 3), [154, 115, 86], dtype=np.uint8)
    image[40:110, 100:170] = (245, 164, 207)

    def proposal(box):
        return dict(bbox_xyxy=box, reflected_box=box, scores=[.97, .92], competing_ids=[],
                    needs_context=False, clipped=False)

    observations = dict(
        bowl=dict(candidate_count=1, candidates=[proposal([100, 40, 170, 110])]),
        bottle=dict(candidate_count=0),
        cup=dict(candidate_count=1, weak_proposals=[], candidates=[proposal([20, 50, 60, 95])]))
    return image, observations, [dict(status="candidate", color_hint="white")]


def test_no_colour_prior_or_negatives_from_missing_detections():
    rgb, detections, profiles = scene()
    rgb[40:110, 170:272] = [164, 142, 145]  # warm glare with B slightly above G
    assert _slots(rgb, detections, profiles)[0] == "W0"
    rgb[55:100, 200:240] = (200, 220, 242)
    assert _slots(rgb, detections, profiles) == ("?", "vacancy_unconfirmed")
    rgb[55:100, 200:240] = (70, 53, 35)
    assert _slots(rgb, detections, profiles)[0] == "?"
    cup = detections["cup"]
    cup["candidates"].append(dict(cup["candidates"][0], bbox_xyxy=[200, 55, 240, 100],
                                   reflected_box=[200, 55, 240, 100]))
    cup["candidate_count"] = 2
    profiles.append(dict(status="candidate", color_hint="blue"))
    assert _slots(rgb, detections, profiles)[0] == "WB"
    profiles[1]["color_hint"] = "white"
    assert _slots(rgb, detections, profiles)[0] == "?"


@pytest.mark.parametrize("fault", ["missing_reflection", "weak_extra", "no_anchor", "cyan",
                                   "suspect", "low_score", "competing_class", "duplicate"])
def test_uncertain_readings_abstain(fault):
    rgb, det, profiles = scene()
    item = det["cup"]["candidates"][0]
    if fault == "missing_reflection":
        del item["reflected_box"]
    elif fault == "weak_extra":
        det["cup"]["weak_proposals"].append({"bbox_xyxy": [200, 55, 240, 100]})
    elif fault == "no_anchor":
        rgb[:] = [154, 115, 86]
    elif fault == "cyan":
        profiles[0]["color_hint"] = "cyan"
    elif fault == "suspect":
        profiles[0]["status"] = "suspect"
    elif fault == "low_score":
        item["scores"][1] = .51
    elif fault == "competing_class":
        item["competing_ids"] = [45]
    elif fault == "duplicate":
        det["cup"].update(candidate_count=2, candidates=[item, item])
        profiles.append(dict(status="candidate", color_hint="blue"))
    assert _slots(rgb, det, profiles)[0] == "?"


def test_window_needs_stability_and_no_contradiction():
    frames = np.zeros((5, 90, 160, 3), dtype=np.uint8)
    rows = [dict(index=i, view=v) for i, v in enumerate(["?", "B0", "?", "B0", "B0"])]
    assert consensus(rows, frames) == "B0"
    rows[0]["view"] = "BW"
    assert consensus(rows, frames) == "?"
    rows[0]["view"] = "?"
    frames[1, :30, :30] = 220
    assert consensus(rows, frames) == "?"
    rows[0]["index"] = 1
    with pytest.raises(ValueError):
        consensus(rows, frames)
