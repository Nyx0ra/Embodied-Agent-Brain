from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from scene_memory.recognition_history import Peak, Reading, diagnose, reading
from scene_memory.tabletop_semantics import MODEL_SHA


def frame(i, w=.1, h=.1, score=.4, rival=.1, second=.1):
    peak = Peak(score, second, rival, 41, (.5-w/2, .5-h/2, .5+w/2, .5+h/2))
    return Reading("session", i, str(i), "bowl", (640, 480), "poor_quality",
                   "weak_only", "detail", (peak, peak))


def test_recovering_vs_obstructed():
    old = frame(1, score=.28)
    bigger = frame(2, .2, .2, .43)
    assert diagnose([old, bigger], [2])["hypothesis"] == "detail_sensitive"
    assert diagnose([old, bigger])["hypothesis"] == "unknown"
    stalled = frame(2, .2, .2, .28, .4)
    assert diagnose([old, stalled], [2])["preference"] == "change_side"
    assert diagnose([old, stalled], [2], omit="competition")["hypothesis"] == "unknown"
    cropped = frame(2, .2, .14, .26)
    assert diagnose([old, cropped], [2])["hypothesis"] == "visibility_sensitive"
    assert diagnose([old, cropped], [2], omit="shape")["hypothesis"] == "unknown"
    assert diagnose([old, cropped], [2], omit="memory")["preference"] == "enlarge"


def test_three_frame_stall_needs_corroboration():
    seq = [frame(1), frame(2, .2, .2), frame(3, .4, .4, .41, second=.37)]
    assert diagnose(seq, [2, 2])["preference"] == "change_side"
    assert diagnose(seq[1:], [2])["preference"] == "enlarge"
    assert diagnose(seq, [2, 2], omit="distribution")["preference"] == "enlarge"
    assert not diagnose(seq, [2, 2])["allows_motion"]


@pytest.mark.parametrize("need", ["verify_support", "clarify_target", "context"])
def test_terminal_or_review_breaks_chain(need):
    stopped = replace(frame(2), need=need)
    assert diagnose([frame(1), stopped])["preference"] is None
    assert diagnose([frame(1), stopped, frame(3)])["matched_steps"] == 0


def test_unmatched_and_missing_are_not_causes():
    old = frame(1)
    new = frame(2, .2, .14, .26)
    moved = replace(new.peaks[0], box=(0, 0, .2, .2))
    for peaks in [(moved, moved), (moved, new.peaks[1])]:
        assert diagnose([old, replace(new, peaks=peaks)], [2])["matched_steps"] == 0
    miss = replace(new, status="not_detected", need="coverage")
    assert diagnose([old, miss], [2])["hypothesis"] == "unknown"
    assert diagnose([frame(1, score=.04), new], [2])["matched_steps"] == 0


def test_scope_and_scale_guards():
    for update in [dict(index=1), dict(stream="other"), dict(image="1"),
                   dict(target="cup"), dict(size=(600, 500))]:
        with pytest.raises(ValueError):
            diagnose([frame(1), replace(frame(2), **update)])
    for zoom in [[], [True], [np.nan], [0], [np.inf]]:
        with pytest.raises(ValueError):
            diagnose([frame(1), frame(2)], zoom)


def test_raw_competition_distribution_and_binding():
    logits = np.full((1, 300, 80), -15., dtype=np.float32)
    boxes = np.full((1, 300, 4), .1, dtype=np.float32)
    boxes[0, 0, :2] = [.3, .5]
    logits[0, 0, [45, 41]] = [-.5, -.8]
    logits[0, 1, [45, 41]] = [-1.5, 3.]
    mirrored = boxes.copy()
    mirrored[:, :, 0] = 1-boxes[:, :, 0]
    tensors = [(logits, boxes), (logits, mirrored)]
    hashes = [sha256(a.tobytes()+b.tobytes()).hexdigest() for a, b in tensors]
    result = dict(target_label="bowl", width=640, height=480, image_sha256="a"*64,
                  status="poor_quality", reason="weak_only", model_sha256=MODEL_SHA, output_sha256=hashes)
    record = reading("stream", 1, result, tensors)
    a, b = record.peaks
    assert .30 < a.rival < .32 and a.rival_id == 41
    assert .18 < a.second < .19 and a.box == pytest.approx(b.box)
    with pytest.raises(ValueError, match="decoder"):
        reading("stream", 1, dict(result, status="unique"), tensors)
    with pytest.raises(ValueError, match="mismatch"):
        reading("stream", 1, result, tensors[::-1])


def test_fixed_view_loss_is_separate_from_search():
    from scene_memory.recognition_history import degradation

    anchor = replace(frame(1, score=.8), status="unique", need="verify_support")
    current = frame(2)
    assert degradation(anchor, current)["hypothesis"] == "detail_sensitive"
    assert degradation(anchor, frame(2, rival=.5))["hypothesis"] == "unknown"
    assert degradation(anchor, frame(2, h=.06))["hypothesis"] == "visibility_sensitive"
    assert degradation(anchor, frame(2, h=.02))["hypothesis"] == "unknown"
    assert diagnose([anchor, current])["hypothesis"] == "unknown"
    with pytest.raises(ValueError):
        degradation(anchor, replace(current, stream="elsewhere"))


def test_collapsed_class_on_same_region_is_only_a_diagnostic():
    from scene_memory.recognition_history import degradation

    anchor = replace(frame(1, score=.85), status="unique", need="verify_support")
    current = frame(2, score=.3, rival=.7)
    result = degradation(anchor, current)
    assert result["hypothesis"] == "detail_sensitive" and result["conservative"] == "unknown"
    assert diagnose([anchor, current])["hypothesis"] == "unknown"
    assert degradation(anchor, frame(2, h=.06, score=.3, rival=.7))["hypothesis"] == "visibility_sensitive"


def test_competition_cannot_combine_thresholds_across_views():
    current = frame(2, .2, .2, .28, rival=.20)
    other = replace(current.peaks[0], score=.62, rival=.29)
    current = replace(current, peaks=(current.peaks[0], other))
    result = diagnose([frame(1), current], [2])
    assert not result["evidence"]["competing"]
    assert result["preference"] == "enlarge"
