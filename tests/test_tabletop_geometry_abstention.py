"""Exercise the RGB-only Agent path with synthetic JPEGs and controlled logits.

Extra camera fields below are untrusted claims, not a depth provider. The
fixtures do not establish metric sizes, calibration or detector accuracy.
"""
import asyncio
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image, ImageDraw
import pytest
from primitive_vla.contracts import Domain
from primitive_vla.planning import Decision

from scene_memory.host_bridge import build_task_service
from scene_memory.table_search import TOOL
from test_bowl_appearance import setup
from test_semantic_table_search import ControlledOutputs, detector
from test_table_search import QUERY, visit


class CenteredCandidate(ControlledOutputs):
    def __init__(self, width, height, logit):
        super().__init__([("bowl", 120, logit, logit)])
        self.box = (.5, .5, width / 240, height / 180)

    def run(self, names, feeds):
        logits, boxes = super().run(names, feeds)
        boxes[0, 0] = self.box  # Centred on the optical image in both views.
        return logits, boxes


def synthetic_image(shape, width, height):
    image = Image.new("RGB", (240, 180), "#647078")
    draw = ImageDraw.Draw(image)
    x, y = (240 - width) // 2, (180 - height) // 2
    region = (x, y, x + width - 1, y + height - 1)
    if shape == "table":
        draw.rectangle((95, 90, 145, 168), fill="brown")
        draw.ellipse(region, fill="white")
    else:
        draw.ellipse(region, fill="teal", outline="white", width=4)
        if shape == "occluded":
            draw.rectangle((0, 0, 135, 105), fill="#d0d0d0")
    out = BytesIO()
    image.save(out, format="JPEG")
    return out.getvalue()


@pytest.mark.parametrize("depth", [
    pytest.param(None, id="missing"),
    pytest.param({"depth_mm": 0, "source": 0}, id="invalid"),
    pytest.param({"depth_mm": 1350, "source": 2, "measured": True}, id="filled-claimed-measured"),
    pytest.param({"frame_id": 77, "depth_mm": 420, "source": 1, "supported_on_table": True,
                  "image_sha256": "0" * 64, "verdict": "present"}, id="foreign-claim"),
])
@pytest.mark.parametrize("shape,width,height,logit,status,action", [
    ("table", 160, 100, 6, "poor_quality", "request_wider_view"),
    ("close_bowl", 160, 100, 6, "poor_quality", "request_wider_view"),
    ("occluded", 80, 60, -8, "not_detected", "request_full_coverage"),
    ("occluded", 80, 60, 0, "poor_quality", "request_clear_view"),
    ("small_bowl", 80, 60, 6, "unique", "verify_table"),
])
def test_rgb_advice_survives_missing_or_untrusted_depth(tmp_path, depth, shape, width, height, logit, status, action):
    agent = build_task_service(None, tmp_path).agent
    model = detector()
    model.session = CenteredCandidate(width, height, logit)
    search = setup(agent, model, with_edge=False)
    session = agent.create_session(QUERY, "g1", "fixture")
    args = visit(search, session, coverage="full")
    args["judgment"] = None
    args["rgb"] = synthetic_image(shape, width, height)
    capture = args["capture"]
    digest = sha256(args["rgb"]).hexdigest()
    for source in (capture, capture["exposure"], capture["coverage_check"]):
        source["image_sha256"] = digest
    if depth is not None:
        capture["depth"] = depth
    search.record_visit(session, **args)

    call = Decision("call_tool", {"name": TOOL, "arguments": {}})
    output = asyncio.run(agent._dispatch(session, call, 0, 5))
    assert output["status"] == "completed" and model.session.calls == 2
    progress = output["result"]["payload"]
    review = progress["latest_review"]
    assert review["checks"]["freshness_verified_post_settled"] is True
    assert review["visual"]["image_sha256"] == digest
    assert review["visual"]["status"] == status and review["visual"]["association"] is None
    assert review["verdict"] == review["hume_status"] == "uncertain"
    assert review["checks"]["target_visible_on_table"] == "unknown"
    assert not progress["allows_3d_object_binding"] and progress["search_status"] == "observation_required"
    assert progress["candidates"][0]["can_review"] and progress["next_observation"]["action"] == action
    if action == "request_wider_view":
        assert review["visual"]["reason"] == "insufficient_context"
        assert review["visual"]["candidates"][0]["bbox_xyxy"] == [40, 40, 200, 140]
    replies = json.loads(agent.memory.read_resource(review["evidence_refs"]["replies_id"]))
    assert replies["capture"].get("depth") == depth
    assert not agent.ledgers
    assert all(agent.memory.evidence(p.stem).domain != Domain.EXECUTION for p in agent.memory.journal.glob("*.json"))
