from dataclasses import replace
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from scene_memory.local_recheck import Target, Trace, mapped, prepare, review, window
from scene_memory.bowl_appearance import BowlAppearance
from scene_memory.tabletop_semantics import MODEL_SHA


def image(*boxes):
    im = Image.new("RGB", (320, 240), "grey")
    draw = ImageDraw.Draw(im)
    for box in boxes:
        draw.rectangle(box, fill=(205, 120, 145))
    data = BytesIO()
    im.save(data, format="PNG")
    return data.getvalue()


A = (40, 50, 93, 92)
B = (204, 125, 257, 167)
REF = BowlAppearance.from_reference(image((0, 0, 60, 60)), (10, 10, 40, 40))
TARGET = Target("task", "view", REF)


def semantic(data, boxes=()):
    w, h = Image.open(BytesIO(data)).size
    return dict(width=w, height=h, status=("unique" if len(boxes) == 1 else
                                         "ambiguous" if boxes else "not_detected"),
                scope="semantic_2d_only", image_sha256=sha256(data).hexdigest(),
                profile_id="test", output_sha256=["a", "b"], model_sha256=MODEL_SHA, target_label="bowl",
                candidates=[dict(bbox_xyxy=b, reflected_box=b) for b in boxes], weak_proposals=[])


def test_one_crop_ignores_unrelated_peak_and_restores_coordinates():
    data = image(A)
    full = semantic(data, [B])
    trace, (x, y, r, d), source = prepare(TARGET, 0, data, full)
    assert source == "appearance" and trace.region[0] == 40
    calls = []

    def inspect(tile):
        calls.append(tile)
        return semantic(tile, [(40-x, 50-y, 93-x, 92-y)])

    _, result = review(TARGET, 0, data, full, inspect)
    assert len(calls) == 1 and result["boxes"] == [A, A]
    assert result["status"] == "candidate" and not result["allows_3d_object_binding"]
    assert full == semantic(data, [B]) and not result["allows_motion"]


@pytest.mark.parametrize("boxes", [(), (A, B)])
def test_missing_or_duplicate_appearance_never_uses_old_target(boxes):
    old = Trace(TARGET, 0, "previous", (320, 240), A)
    data = image(*boxes)
    _, result = review(TARGET, .25, data, semantic(data, [B]), pytest.fail, [old])
    assert result["status"] == "unknown" and result["rect"] is None


def test_generic_task_preserves_ambiguity():
    data = image(A)
    assert prepare(replace(TARGET, reference=None), 0, data, semantic(data, [A, B]))[1] is None


def test_history_blocks_jump_and_expires():
    data = image(B)
    old = Trace(TARGET, 0., "old", (320, 240), A)
    new, rect, why = prepare(TARGET, .2, data, semantic(data, [B]), [old])
    assert why == "location_break" and rect is None
    assert prepare(TARGET, 1., data, semantic(data, [B]), [old])[1]
    for changed in [replace(old, seconds=.3), replace(old, digest=new.digest),
                    replace(old, target=Target("foreign", "view", REF)), replace(old, seconds=float("nan")),
                    replace(old, target=Target("task", "other", REF)), replace(old, size=(100, 100))]:
        with pytest.raises(ValueError):
            prepare(TARGET, .2, data, semantic(data, [B]), [changed])


def test_incompatible_or_unbound_crop_abstains():
    data = image(A)
    _, result = review(TARGET, 0, data, semantic(data), lambda b: semantic(b, [(2, 2, 31, 22)]))
    assert result["reason"] == "local_mismatch" and result["status"] == "unknown"
    with pytest.raises(ValueError):
        review(TARGET, 0, data, semantic(data), lambda _: semantic(data))
    with pytest.raises(ValueError):
        prepare(TARGET, 0, data, semantic(image(B)))
    with pytest.raises(ValueError):
        mapped(semantic(data, [A]), (1, 2, 80, 90))


def test_window_adapts_preserves_context_and_bounds():
    size = 640, 480
    small = (0, 0, 20, 20)
    assert window(size, small) == (0, 0, 160, 120)
    assert window(size, small, fixed=True) == (0, 0, 320, 240)
    assert window(size, (5, 6, 500, 405)) == (0, 0, *size)
    assert window(size, (550, 400, 640, 480), partial=True)[2:] == size
    with pytest.raises(ValueError):
        window(size, (0, 1, 641, 5))


def test_native_task_resource_and_inflight_handover(tmp_path):
    import asyncio
    import json

    from scene_memory.host_bridge import build_task_service
    from scene_memory.household_grounding import TableScene
    from scene_memory.local_recheck import review_latest
    from scene_memory.table_search import TableSearch, TableStation
    from scene_memory.tabletop_semantics import TabletopDetector
    from scripts.replay_619_adaptive_feedback import fixture

    async def run():
        service = build_task_service(None, tmp_path)
        try:
            agent = service.agent
            node = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
            meta = dict(scene_id="fixture", coordinate_frame="map", up_axis="z", unit="metre")
            scene = TableScene.from_json(json.dumps([node]).encode(), b"[]", json.dumps(meta).encode(),
                                         floor_z_m=0, min_table_height_m=.3)
            station = TableStation(9, (1, 2, 0), .05, .1, "fixture", scene.digest, "grid", "map", "coverage/1")
            model = TabletopDetector.__new__(TabletopDetector)
            model.inspect = lambda data: {"bowl": dict(semantic(data), reason="no_semantic_proposal")}
            search = TableSearch(agent, scene, max_visits=2, map_version="grid", stations=[station],
                                 control_session=lambda _: "fixture", appearance=model)
            session = agent.create_session("帮我找一个在桌子上的碗", "fixture-g1", "fixture")
            target = Target(session.task_id, "fixture-cam", REF)
            assert review_latest(search, session, target, pytest.fail) is None
            buffer = BytesIO()
            Image.open(BytesIO(image(A))).save(buffer, format="JPEG", quality=95)
            report = search.record_visit(session, **fixture(search, session, buffer.getvalue()))
            before = search.progress(session)
            with pytest.raises(ValueError):
                review_latest(search, session, replace(target, task="other"), pytest.fail)
            assert review_latest(search, session, replace(target, stream="other"), pytest.fail) is None
            result = review_latest(search, session, target, semantic)
            assert result["resource_id"] == report["evidence_refs"]["resource_id"]
            assert result["status"] == "unknown" and before == search.progress(session)

            def invalidate(data):
                search.control_session = lambda _: "changed"
                return semantic(data)

            assert review_latest(search, session, target, invalidate) is None
            assert review_latest(search, session, target, pytest.fail) is None
        finally:
            await service.close()

    asyncio.run(run())


def test_keep_compatible_unique_and_stabilise_only_the_window():
    data = image(A)
    _, result = review(TARGET, 0., data, semantic(data, [A]), pytest.fail)
    assert result["reason"] == "retain_full" and result["boxes"] == [A, A]
    prior = Trace(TARGET, 0., "prior", (320, 240), (42, 51, 96, 94))
    trace, rect, why = prepare(TARGET, .3, data, semantic(data, [A]), [prior])
    assert why == "stable_window" and rect == window(trace.size, prior.region)
    assert trace.digest == sha256(data).hexdigest()
