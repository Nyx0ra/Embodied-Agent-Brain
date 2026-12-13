"""Synthetic annotated RGB sequences. No device, learned-model or physical claims."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from primitive_vla.memory import Memory

from scene_memory.shelf_placement import ShelfBowlEffect
from test_household_first_chain import run_first_chain
from test_household_placement_review import CHAIN, placement


def image(box, n, fault):
    pixels = np.random.default_rng(19 if fault == "moving_view" and n == 3 else 7).integers(
        0, 140, size=(120, 180, 3), dtype=np.uint8)
    pixels[0, 0] = n
    x, y, r, b = box
    if fault == "shifted_shelf":
        pixels[42:87, 25:146] = np.roll(pixels[42:87, 25:146], 8, axis=1)
    pixels[y:b, x:r] = (240, 200 if n == 3 and fault == "changed" else 10, 40)
    if fault in ("replacement", "same_luma"):
        pixels[y:b, x:r] = (237, 0, 100)  # Same grey level, different chroma.
    if fault == "local_motion":
        pixels[y:y+5, x:x+5] = (240, 160, 40)
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="PNG", compress_level=1 if fault == "repeat" else 6)
    return out.getvalue()


def detect(data):
    # Read pixels only. Synthetic red rectangles stand in for the detector, not the shelf annotation.
    with Image.open(BytesIO(data)) as im:
        pixels = np.asarray(im)
    y, x = np.where(pixels[:, :, 0] > 230)
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    return dict(target_label="bowl", status="unique", profile_id="synthetic", scope="semantic_2d_only",
                image_sha256=sha256(data).hexdigest(), width=180, height=120, candidate_count=1,
                candidates=[dict(bbox_xyxy=box, clipped=False, competing_ids=[], needs_context=False)])


def setup_review(chain, memory, fault=None):
    view = dict(level=2, level_basis="fixture bottom to top", scene_version=chain.scene_version,
                width=180, height=120, bbox_xyxy=[25, 42, 146, 87], zone_id=chain.zone_id,
                camera_session="cam-A", source_ref="pre-declared-view")
    control = dict(status="completed", provider_dispatched=True, control_ended=True, stop_confirmed=True,
                   control_released=True, source_ref="controller", camera_session="cam-A",
                   operation_start_ns=1, control_release_ns=100, standstill_ns=150, clock_id="test-clock",
                   stop_record_id="s")
    if fault in ("control_released", "provider_dispatched", "status"):
        del control[fault]
    if fault == "long_operation":
        control["control_release_ns"] += 5_000_000_000
        control["standstill_ns"] += 5_000_000_000

    def read(scope):
        frames = []
        for i, ns in enumerate([30, 200, 500000200, 1000000200]):
            x, y = (44, 16) if not i else (53, 52)
            if i and fault == "wrong_level":
                y = 13
            if i and fault == "cross_border":
                x = 25
            if i and fault == "touching":
                x = 26
            if i == 3 and fault == "slide":
                x = 105
            if i == 3 and fault == "edge":
                y = 80
            if i == 3 and fault == "jitter":
                x += 4
            box = [x, y, x+24, y+17]
            change = fault if i == 3 or (i and fault == "replacement") else None
            data = image(box, 2 if fault == "repeat" and i == 3 else i, change)
            ref = memory.put_resource(data, "image/png")
            held = i == 0 or fault == "held"
            frames.append(dict(role="grasp" if not i else "terminal", scope=dict(scope),
                               resource_id=ref.id, image_sha256=sha256(data).hexdigest(), target_xyxy=box,
                               timestamp_source="exposure", camera_session="cam-A", clock_id="test-clock",
                               exposure_ns=ns, grasp="held" if held else "clear", visible=True, identity_verified=True,
                               hands=dict(left=[x-4, y, x+6, y+11] if held else [2, 40, 14, 70], right=[160, 40, 175, 62]),
                               support_visible=not held, supported_on_level=1 if fault == "wrong_level" else 2))
        packet = dict(scope=scope, independent_of_executor=True, reviewer="annotator", source_ref="video-log",
                      view_sha256=provider.view_sha256, frames=frames, reviewed_ns=2000001000, clock_id="test-clock")
        edits = {
            "stale": dict(exposure_ns=125), "duplicate_time": dict(exposure_ns=500000200),
            "receipt": dict(timestamp_source="g1_receipt_seconds"), "wrong_clock": dict(clock_id="other"),
            "reconnect": dict(camera_session="cam-B"), "no_grasp": dict(grasp="unknown"),
            "wrong_box": dict(target_xyxy=[23, 16, 69, 55]), "wrong_layer_claim": dict(supported_on_level=1),
            "identity": dict(identity_verified=False), "covered": dict(visible=False),
            "missing_hand": dict(hands=dict(left=[1, 1, 10, 10])),
            "cross_border": dict(target_xyxy=[22, 52, 46, 69]),
            "marked_motion": dict(target_xyxy=[50, 52, 74, 69]),
            "hand_conflict": dict(target_xyxy=[50, 52, 74, 69],
                                  hands=dict(left=[15, 50, 50, 70], right=[160, 40, 175, 62])),
            "hands_overlap": dict(hands=dict(left=[56, 50, 64, 80], right=[160, 40, 175, 62])),
            "no_support": dict(support_visible=False), "short": dict(exposure_ns=600000200),
            "sparse": dict(exposure_ns=1400000200), "bad_image": dict(image_sha256="0"*64),
        }
        if fault in edits:
            frames[{"stale": 1, "no_grasp": 0}.get(fault, -1)].update(edits[fault])
        if fault == "initial_gap":
            for row in frames[1:]:
                row["exposure_ns"] += 900_000_000
        if fault == "long_operation":
            for row in frames[1:]:
                row["exposure_ns"] += 5_000_000_000
            packet["reviewed_ns"] += 5_000_000_000
        if fault == "occlusion_then_clear":
            frames[2]["visible"] = False
        if fault == "hand_jump":
            frames[2]["hands"]["left"] = [115, 40, 135, 70]
        if fault == "one_pixel_hand":
            frames[2]["hands"]["left"] = [1, 1, 2, 2]
        if fault in scope:
            frames[2]["scope"][fault] = "foreign"
        if fault == "one_post":
            del frames[2:]
        if fault == "executor":
            packet["independent_of_executor"] = False
        if fault == "wrong_view":
            packet["view_sha256"] = "0"*64
        if fault == "premature":
            packet["reviewed_ns"] = 201
        return memory.put_resource(json.dumps(packet).encode(), "application/json").id

    def detector(data):
        response = detect(data)
        if fault in ("poor_quality", "ambiguous", "not_detected"):
            response.update(status=fault)
        if fault == "cup":
            response.update(target_label="cup")
        if fault == "bad_profile":
            response.update(profile_id=sha256(data).hexdigest())
        if fault == "wrong_digest":
            response.update(image_sha256="0"*64)
        return response

    provider = ShelfBowlEffect(chain, memory, view=view, detect=detector, read_review=read)
    return provider, control


def effect(tmp_path, fault):
    memory = Memory(tmp_path)
    provider, control = setup_review(CHAIN, memory, fault)
    placement(memory, **control)
    identity = dict(execution_call_id="op", robot_id="g1", item_id=CHAIN.item_id, zone_id=CHAIN.zone_id,
                    skill_version=CHAIN.skill_version, scene_version=CHAIN.scene_version)
    context = SimpleNamespace(session_id="s", task_id="task", robot_id="g1")
    return asyncio.run(provider.execute(identity, context)).payload


@pytest.mark.parametrize(("fault", "checks"), [
    (None, (True, True, True)), ("wrong_level", (True, False, True)), ("held", (False, None, None)),
    ("slide", (True, True, False)), ("no_support", (True, None, None)),
    ("missing_hand", (None, True, None)), ("hands_overlap", (None, True, None)),
    ("cross_border", (True, None, None)), ("marked_motion", (True, True, None)),
    ("hand_conflict", (None, True, None)),
    ("wrong_layer_claim", (True, None, None)), ("edge", (True, None, None)),
    ("short", (True, True, None)), ("sparse", (True, True, None)), ("jitter", (True, True, None)),
    ("changed", (True, True, None)), ("moving_view", (None, None, None)),
    ("same_luma", (True, True, None)), ("local_motion", (True, True, None)),
    ("shifted_shelf", (None, None, None)), ("replacement", (None, None, None)),
    ("touching", (True, None, None)), ("initial_gap", (None, None, None)),
    ("hand_jump", (None, True, None)), ("one_pixel_hand", (None, True, None)),
    ("occlusion_then_clear", (None, None, None)),
    ("long_operation", (True, True, True)),
    ("identity", (None, None, None)), ("covered", (None, None, None)),
    ("no_grasp", (None, None, None)), ("not_detected", (None, None, None)),
    ("poor_quality", (None, None, None)), ("ambiguous", (None, None, None)),
])
def test_three_independent_checks(tmp_path, fault, checks):
    result = effect(tmp_path, fault)
    assert tuple(result[k] for k in ("released", "in_goal_zone", "stable")) == checks


@pytest.mark.parametrize("fault", [
    "session_id", "task_id", "robot_id", "execution_call_id", "item_id", "zone_id", "scene_version",
    "skill_version", "end_record_id", "stop_record_id", "receipt", "reconnect", "stale", "duplicate_time",
    "control_released", "status", "provider_dispatched", "wrong_clock", "wrong_box", "bad_image", "repeat",
    "bad_profile", "wrong_digest", "cup", "one_post", "wrong_view", "executor", "premature",
])
def test_unbound_or_invalid_evidence_never_publishes(tmp_path, fault):
    with pytest.raises(ValueError):
        effect(tmp_path, fault)


@pytest.mark.parametrize(("fault", "expected"), [
    (None, "success"), ("held", "failure"), ("wrong_level", "failure"), ("slide", "failure"),
    ("receipt", "effect_unknown"), ("poor_quality", "effect_unknown"), ("repeat", "effect_unknown"),
    ("missing_hand", "effect_unknown"), ("control_released", "effect_unknown"), ("edge", "effect_unknown"),
    ("replacement", "effect_unknown"), ("shifted_shelf", "effect_unknown"),
    ("occlusion_then_clear", "effect_unknown"), ("local_motion", "effect_unknown"),
])
def test_through_agent(tmp_path, fault, expected):
    run_first_chain(tmp_path, "none", expected, shelf_factory=lambda c, m: setup_review(c, m, fault))


@pytest.mark.parametrize("fault", ["occluded", "retimed", "grasp_changed", "gap", "conflict", "continuous",
                                   "shelf_jump", "bowl_jump", "missing_hand", "bad_hand", "support", "held"])
def test_same_call_windows_cannot_restore_success_across_a_break(tmp_path, fault):
    from primitive_vla.events import EventBus
    from primitive_vla.tools.execution import ResourceManager
    from primitive_vla.tools.hooks import Hooks
    from primitive_vla.tools.registry import ToolRegistry
    from primitive_vla.tools.router import ToolRouter

    memory = Memory(tmp_path)
    provider, control = setup_review(CHAIN, memory)
    placement(memory, **control)
    original = provider.read_review
    packets = []

    def advance(first, step):
        later = json.loads(memory.read_resource(first))
        offset = 1_500_000_000 * step
        if fault == "gap":
            offset += 500_000_000
        if fault == "conflict" and step == 1:
            offset = 0
        for i, f in enumerate(later["frames"][1:], 1):
            f["exposure_ns"] += offset
            repeated = fault == "retimed" and step == 1
            encoding = "repeat" if repeated else "shifted_shelf" if fault == "shelf_jump" else None
            if fault == "bowl_jump":
                f["target_xyxy"] = [85, 52, 109, 69]
            data = image(f["target_xyxy"], i if repeated else i+5*step, encoding)
            f.update(resource_id=memory.put_resource(data, "image/png").id, image_sha256=sha256(data).hexdigest())
        later["reviewed_ns"] += offset
        if fault == "occluded" and step == 1:
            later["frames"][-1]["visible"] = False
        if fault == "missing_hand" and step == 1:
            del later["frames"][1]["hands"]["left"]
        if fault == "bad_hand" and step == 1:
            later["frames"][1]["hands"]["left"] = [0, 1]
        if fault == "support" and step == 1:
            later["frames"][2]["support_visible"] = False
        if fault == "held" and step == 1:
            for frame in later["frames"][1:]:
                frame.update(grasp="held", support_visible=False)
                frame["hands"]["left"] = [49, 52, 59, 63]
        if fault == "grasp_changed" and step == 1:
            later["frames"][0]["exposure_ns"] += 1
        return memory.put_resource(json.dumps(later).encode(), "application/json").id

    def observe(scope):
        if not packets:
            first = original(scope)
            packets.extend((first, first, advance(first, 1), advance(first, 2), first))
        return packets.pop(0)

    async def invoke():
        provider.read_review = observe
        registry = ToolRegistry()
        CHAIN.register(registry, memory, navigation=object(), standstill=object(),
                       camera=object(), whole_body=object(), effect=provider)
        router = ToolRouter(registry, ResourceManager(), Hooks(memory, EventBus()))
        try:
            update = "success" if fault == "continuous" else "uncertain"
            intermediate = "failure" if fault == "held" else update
            for expected in ("success", "success", intermediate, update, "uncertain"):
                invocation = await router.invoke(CHAIN.verifier_tool, {"execution_call_id": "op"},
                                                 session_id="s", task_id="task", robot_id="g1", robot_type="fixture")
                assert invocation.result.verification.conclusion == expected
                if len(packets) in (1, 2) and expected == "uncertain":
                    assert invocation.result.payload["effect"]["value"] is None
            assert "stale" in invocation.result.verification.reason
            assert "effect" not in invocation.result.payload
        finally:
            await router.close()

    asyncio.run(invoke())
