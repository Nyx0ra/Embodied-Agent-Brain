"""Controlled 619-format RGB-D patches. Never open a sensor or a skill socket."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scene_memory.dexhand_camera import parse_dexhand_info
from scene_memory.single_cup_vision import associate_cup, confirm_cup, propose_pixel
from scene_memory.topagent_readonly import _capture_result
from test_dexhand_camera import _header


def _encoded(image, fmt):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, fmt)
    return buffer.getvalue()


def pixel_case(action="grasp", *, change=None, refresh=False):
    """One already-bound ROI and a deterministic producer clock, without camera I/O."""
    grasp = action == "grasp"
    rgb = np.full((480, 640, 3), [182, 152, 108], dtype=np.uint8)
    depth = np.full((480, 640), 630, dtype=np.uint16)
    if grasp:
        rgb[125:210, 185:250] = [50, 90, 180]
        depth[125:210, 185:250] = 540
    if change:
        change(rgb, depth)
    jpeg, png = _encoded(rgb, "JPEG"), _encoded(depth, "PNG")
    i = 1 if grasp else 2
    n = 2*i + (2 if refresh else 0)
    base, header = _header(n), _header(n+1)
    base["meta"]["host_received_utc"] = "2026-12-22T07:11:14.010000+00:00"
    header.update(jpg=len(jpeg), png=len(png))
    now = header["stamp"] + .05
    scope = dict(run_id="r", task_id="fixed", observation_call_id=f"view{i}",
                 after_call_id=None if grasp else "pick", map_version="local")
    capture = dict(parse_dexhand_info(header, now=now), **scope, dexhand=header, baseline_dexhand=base,
                   baseline_frame_id=base["meta"]["color"]["frame_number"],
                   baseline_timestamp_ms=base["meta"]["color"]["timestamp_ms"],
                   baseline_web_frame_id=base["number"], image_size=[640, 480], source_kind="dexhand",
                   sha256=sha256(jpeg).hexdigest(), depth_sha256=sha256(png).hexdigest())
    data = dict(scope, synthetic=False, objects={}, scene_version=i)
    obs = _capture_result(data, capture, jpeg, None, None, None)["observations"][0]
    obs.update(after_call=scope["observation_call_id"], target_call_id=scope["after_call_id"],
               scene_version=i, observation_id=f"view-{i}")
    view = dict(jpeg=jpeg, depth=png, capture=capture, observation=obs)
    region = dict(instance_id="cup-A", slot_id="left" if grasp else "center",
                  bbox_xyxy=[180, 120, 255, 215] if grasp else [300, 180, 380, 260],
                  image_sha256=capture["sha256"], depth_sha256=capture["depth_sha256"],
                  web_frame_id=capture["web_frame_id"], fully_visible=True, conflicts=[],
                  noun="cup" if grasp else "table", bound=True)
    if not grasp:
        region.update(clear_support=True, footprint_px=30)
    return dict(view=view, region=region, action=action, now_s=now)


@pytest.mark.parametrize("action", ["grasp", "place"])
def test_direct_patch_only_no_permission(action):
    case = pixel_case(action)
    row = propose_pixel(**case)
    assert row["decision"] == "proposal", row
    assert not row["sent"] and not row["execution_authorized"] and not row["physical_result_verified"]
    assert row["frame"] == case["view"]["capture"]["web_frame_id"]
    if action == "grasp":
        assert 210 <= row["x"] <= 225 and 150 <= row["y"] <= 175 and row["depth_m"] == pytest.approx(.54)
    else:
        assert (row["x"], row["y"]) == (340, 220) and row["depth_m"] == pytest.approx(.63)
    start = case["now_s"]
    case["now_s"] = iter((start, start + .201)).__next__
    assert propose_pixel(**case)["reason"] == "stale_frame"


@pytest.mark.parametrize("fault", ["wrong_frame", "depth", "session", "alignment", "conflict", "clipped",
                                   "competing", "future", "unbound", "outside_mask"])
def test_unknown_or_conflicting_input_never_produces_a_pixel(fault):
    case = pixel_case()
    view, region = case["view"], case["region"]
    if fault == "wrong_frame":
        region["web_frame_id"] += 1
    elif fault == "depth":
        view["depth"] = view["depth"][:-1]
    elif fault == "session":
        view["observation"]["data"]["camera_session"] = "foreign"
    elif fault == "alignment":
        view["capture"]["dexhand"]["meta"]["aligned_to_color"] = False
    elif fault == "conflict":
        region["conflicts"] = ["other cup"]
    elif fault == "clipped":
        region["bbox_xyxy"][0] = 0
    elif fault == "competing":
        view["observation"]["data"]["objects"]["other"] = dict(noun="bowl")
    elif fault == "future":
        case["now_s"] -= .1
    elif fault == "unbound":
        region["bound"] = False
    else:
        case["mask"] = np.ones((480, 640), bool)
    row = propose_pixel(**case)
    assert row["decision"] == "pause" and "x" not in row


def test_registered_mask_excludes_cavity_and_missing_pixels():
    mask = np.zeros((480, 640), bool)
    mask[127:208, 186:248] = True
    mask[149:184, 203:232] = False
    row = propose_pixel(**pixel_case(), mask=mask)
    assert row["decision"] == "proposal" and mask[row["y"], row["x"]]
    mask[155:172] = False
    assert propose_pixel(**pixel_case(), mask=mask)["decision"] == "pause"


@pytest.mark.parametrize("fault", ["object", "depth_hole", "flat_dish", "mask", "size", "not_clear", "paper"])
def test_blocked_center_must_not_move_to_a_different_slot(fault):
    def alter(rgb, depth):
        if fault == "object":
            depth[217:226, 335:341] -= 40
        elif fault == "depth_hole":
            depth[220, 340] = 0
        elif fault == "flat_dish":
            depth[176:262, 298:382] -= 50
        elif fault == "paper":
            rgb[222:230, 339:349] = 250
    case = pixel_case("place", change=alter)
    if fault == "mask":
        case["mask"] = np.zeros((480, 640), bool)
        case["mask"][190:240, 330:375] = True
    elif fault == "size":
        case["region"]["footprint_px"] = 80
    elif fault == "not_clear":
        case["region"]["clear_support"] = False
    assert propose_pixel(**case)["decision"] == "pause"


def refreshed_case(dx=5, fault=None):
    def changed(rgb, depth):
        rgb[:] = np.roll(rgb, dx, axis=1)
        depth[:] = np.roll(depth, dx, axis=1)
        if fault == "changed":
            depth[125:210, 185+dx:250+dx] += 25
        elif fault == "competitor":
            rgb[130:200, 160:176] = [50, 90, 180]
            depth[130:200, 160:176] = 540
    return pixel_case(change=changed, refresh=True)


def test_fresh_association_requires_separate_identity_and_age_checks():
    prior, latest = pixel_case(), refreshed_case()
    prior["region"].update(table_ref="table-A", observation_sha256="a"*64, direction_verified=True)
    candidate = associate_cup(prior["view"], latest["view"], region=prior["region"], now_s=latest["now_s"])
    assert candidate["decision"] == "candidate", candidate
    assert abs(candidate["region"]["bbox_xyxy"][0] - 185) <= 1
    latest.update(region=candidate["region"])
    assert propose_pixel(**latest)["decision"] == "pause"
    review = dict(instance_id="cup-A", independent_of_executor=True, same_instance=True, review_ref="tag:99",
                  association_sha256=candidate["association_sha256"])
    for fault in (dict(instance_id="other"), dict(independent_of_executor=False), dict(same_instance=False),
                  dict(association_sha256="changed")):
        with pytest.raises(ValueError):
            confirm_cup(candidate, dict(review, **fault))
    assert not confirm_cup(candidate, review)["direction_verified"]
    latest.update(region=confirm_cup(candidate, dict(review, direction_verified=True)))
    assert latest["region"]["table_ref"] == "table-A" and latest["region"]["direction_verified"]
    assert propose_pixel(**latest)["decision"] == "proposal"
    latest["now_s"] += .25
    assert propose_pixel(**latest)["decision"] == "pause"


@pytest.mark.parametrize("fault", ["competitor", "changed", "moved", "old", "session", "after_action"])
def test_local_match_is_bounded_and_unique(fault):
    prior = pixel_case()
    latest = refreshed_case(45 if fault == "moved" else 5, fault)
    if fault == "old":
        latest = prior
    elif fault == "session":
        latest["view"]["capture"]["dexhand"]["meta"]["stream_epoch"] = "other"
    elif fault == "after_action":
        latest["view"]["capture"]["after_call_id"] = "move"
    result = associate_cup(prior["view"], latest["view"], region=prior["region"], now_s=latest["now_s"])
    assert result["decision"] == "pause" and "region" not in result, result
