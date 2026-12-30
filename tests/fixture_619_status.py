"""Offline status input shared with the isolated fixed client checks."""
import pytest


@pytest.fixture
def snapshot():
    return dict(
        source="g1config.dashboard.sample", clock_id="c" * 16,
        started_s=30.03, sampled_s=30.08, observed_unix_ns=1,
        rows=[
            ["G1 本体", True, "4 ms"], ["双臂反馈", True, "4 ms"],
            ["Inspire", True, "6 ms"], ["D435i", True, "RGB-D"],
            ["MID-360", True, "2 ms"], ["雷达点云", True, "发布端"],
            ["FAST-LIO", True, "26 ms"], ["手臂桥", None, "未监听"],
            ["DexHand", None, "未监听"],
        ],
        channels=dict(body="not_observed", arm="not_observed", nav="not_observed",
                      handoff_session=False, interlock=False, field_pending=False))
