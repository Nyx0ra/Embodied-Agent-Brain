"""Passive effect checks. Retained workcell originals are never changed."""
from pathlib import Path

import numpy as np
import pytest

from scene_memory import cup_outcome as outcome


def test_absent_records_and_unknown_targets_never_verify(tmp_path):
    for target in ("left", "center", None):
        result = outcome.review_outcome(tmp_path, target=target)
        assert result["decision"] == "pause"
        assert not result["sent"] and not result["physical_result_verified"]
        assert not result["retry_allowed"] and not result["execution_authorized"]


def test_local_depth_change_requires_direct_measurement_in_both_frames():
    a = np.full((30, 30), .55)
    b = np.full_like(a, .65)
    row = dict(x=14, y=14)
    assert outcome._change(a, b, row) == pytest.approx(.10)
    for end in (a, a + .02, a - .08):
        with pytest.raises(ValueError, match="missing_depth_change"):
            outcome._change(a, end, row)
    b[10:20, 10:20] = np.nan
    with pytest.raises(ValueError, match="insufficient_outcome_depth"):
        outcome._change(a, b, row)


@pytest.fixture(scope="module")
def recorded():
    folder = Path(__file__).resolve().parents[1] / "data/cup-review/window-00000029"
    if not folder.is_dir():
        pytest.skip("restricted 619 window not available")
    pytest.importorskip("agent_v1.scene_bridge.continuation")
    return folder


def test_recorded_views_supply_slots_and_depth_not_a_physical_verdict(recorded):
    result = outcome.review_outcome(recorded)
    assert result["decision"] == "consistent", result
    assert result["before"]["slot"] == "center" and result["after"]["slot"] == "left"
    assert result["held"]["held"] and not result["held"]["stable_verified"]
    assert result["source_cleared_delta_m"] == pytest.approx(.097, abs=.003)
    assert result["target_filled_delta_m"] == pytest.approx(.088, abs=.003)
    assert result["receiver_guard"] == "handback_recorded" and result["control_returned"]
    assert len(set(result["native_reply_sha256"])) == 2
    for key in ("physical_result_verified", "independent_witness_verified", "continuous_hold_verified",
                "station_exclusion_verified", "sent", "retry_allowed", "execution_authorized"):
        assert result[key] is False
    assert outcome.review_outcome(recorded, target="right")["reason"] == "different_approved_target"


@pytest.mark.parametrize("name", ["closed.json", "exit.json", "guard-checked.json", "handback.json",
                                  "station-release.json", "view3/color.jpg", "view2/capture.json"])
def test_missing_record_is_not_a_positive_outcome(recorded, name, monkeypatch):
    original = outcome._load
    original_read = outcome._read

    def omit(reader):
        def read(folder, key):
            if (folder / key).as_posix().endswith("/" + name):
                raise FileNotFoundError(name)
            return reader(folder, key)
        return read

    monkeypatch.setattr(outcome, "_load", omit(original))
    monkeypatch.setattr(outcome, "_read", omit(original_read))
    row = outcome.review_outcome(recorded)
    assert row["decision"] == "pause" and not row["physical_result_verified"]
