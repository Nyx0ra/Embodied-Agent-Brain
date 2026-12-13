"""Synthetic moving-view diagnostics through HouseholdChain. No skill or device calls."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest
from PIL import Image

from scene_memory.shelf_placement import ShelfBowlEffect
from test_household_first_chain import run_first_chain
from test_shelf_placement import setup_review


@pytest.mark.parametrize("fault,hand,level,motion", [
    (None, True, 2, "consistent_visible_patch"),
    ("static", True, 2, "consistent_visible_patch"),
    ("covered", False, None, "unknown"),
    ("replacement", False, 2, "consistent_visible_patch"),
    ("local_motion", True, 2, "change_or_jitter"),
    ("no_grasp", False, 2, "consistent_visible_patch"),
    ("missing_hand", False, 2, "consistent_visible_patch"),
    ("hand_jump", False, 2, "consistent_visible_patch"),
    ("held", False, None, "consistent_visible_patch"),
    ("no_support", True, None, "consistent_visible_patch"),
    ("wrong_layer_claim", True, None, "consistent_visible_patch"),
    ("wrong_level", True, 1, "consistent_visible_patch"),
    ("slide", True, 2, "change_or_jitter"),
    ("moving_view", False, None, "unknown"),
    ("sparse", True, 2, "unknown"),
])
def test_moving_shelf_never_approves_placement(tmp_path, fault, hand, level, motion):
    reviews = []

    def build(chain, memory):
        fixed, control = setup_review(chain, memory, fault)
        view = json.loads(fixed._view)
        view["moving_shelf_anchors_xy"] = [[x, y] for y in (22, 103) for x in (32, 82, 138)]

        def read(scope):
            packet = json.loads(memory.read_resource(fixed.read_review(scope)))
            packet["view_sha256"] = provider.view_sha256
            if fault != "static":
                for row, dx in zip(packet["frames"][2:], (4, -1)):
                    with Image.open(BytesIO(memory.read_resource(row["resource_id"]))) as im:
                        moved = Image.fromarray(np.roll(np.asarray(im), dx, axis=1))
                    buf = BytesIO()
                    moved.save(buf, "PNG")
                    data = buf.getvalue()
                    row.update(resource_id=memory.put_resource(data, "image/png").id,
                               image_sha256=sha256(data).hexdigest())
                    for box in (row["target_xyxy"], *row["hands"].values()):
                        box[0] += dx
                        box[2] += dx
            return memory.put_resource(json.dumps(packet).encode(), "application/json").id

        class Capture(ShelfBowlEffect):
            async def execute(self, identity, context):
                result = await super().execute(identity, context)
                assert result.payload["evidence_mode"] == "moving_shelf_2d"
                reviews.append(json.loads(memory.read_resource(result.payload["review_resource_id"])))
                return result

        provider = Capture(chain, memory, view=view, detect=fixed.detect, read_review=read)
        return provider, control

    run_first_chain(tmp_path, "none", "effect_unknown", shelf_factory=build)
    review = reviews[0]
    assert review["checks"] == dict(stable=None, released=None, in_goal_zone=None)
    measures = review["moving_view"]
    hand_trace = "held_samples" if fault == "held" else "unknown"
    assert measures["hand_trace"] == ("held_then_clear_samples" if hand else hand_trace)
    assert measures["support_trace"] == {None: "unknown", 1: "outside_second_level",
                                         2: "matches_second_level"}[level]
    assert measures["motion_2d"] == motion
    assert measures["reference_rgb_sha256"] == review["observations"][1]["rgb_sha256"]
    if fault is None:
        assert measures["raw"]["max_edge_span_px"] == 5
        assert measures["relative"]["max_edge_span_px"] == pytest.approx(0)
