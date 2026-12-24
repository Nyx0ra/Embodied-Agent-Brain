"""Offline protocol tests. The test camera and CPU records never query hardware or a model."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import pytest

from scene_memory.fixed_pixel import _cpu_veto, _depth as pixel_depth, fixed_selection, review_fixed_pixel
from scene_memory.tabletop_semantics import MODEL_SHA
from scene_memory.topagent_inventory import _context
from scene_memory.topagent_readonly import first_observation
from scene_memory.topagent_relations import review_relations
from scene_memory.topagent_shelf import semantic_inventory
from scene_memory.v6_log import digest
from test_dexhand_camera import fake
from test_g1config_dexhand import frame_case, offline


def _depth(view, z):
    out = BytesIO()
    image = Image.new("I;16", (640, 480), 660)
    image.putpixel((250, 180), z)
    image.save(out, "PNG")
    view["depth"] = out.getvalue()
    view["capture"]["depth_sha256"] = sha256(view["depth"]).hexdigest()
    view["capture"]["dexhand"]["png"] = len(view["depth"])


def _case(frame_case, noun="bowl", **updates):
    observation, capture, jpeg, now = frame_case
    data = observation["data"]
    data["objects"] = {}
    view = dict(capture=capture, jpeg=jpeg, observation=observation)
    _depth(view, 725)
    grasp = noun != "table"
    if not grasp:
        observation.update(scene_version=2, target_call_id="previous-grasp")
        data.update(scene_version=2, after_call_id="previous-grasp")
        capture.update(after_call_id="previous-grasp")
    scope = dict(run_id=data["run_id"], task_id=data["task_id"], scene_version=data["scene_version"],
                 call_id="pixel-action", action="grasp" if grasp else "place", hand="right")
    request = dict(scope, x=250, y=180, frame=data["web_frame_id"],
                   observation_id=observation["observation_id"])
    operator = dict(scope, operator="operator-a", source="operator_visual_review", sole_operator=True,
                    standing_confirmed=True, workspace_clear=True, activity="idle", handoff="confirmed",
                    state_ref="check", clock_id="local", observed_monotonic_s=now,
                    hand_state="empty" if grasp else "holding")
    marks = dict(noun=noun, bbox_xyxy=[230, 160, 280, 220], review_ref="click", fully_visible=True)
    if grasp:
        request["method"] = "rim"
        marks.update(point_on_object=True, single_empty_light_container=True)
    else:
        marks.update(clear_support=True)
        operator.update(holding_ref="visual-hold")
    selection = fixed_selection(view, request, operator, **dict(marks, **updates))
    return dict(view=view, request=request, operator=operator, selection=selection, now=now)


def _blocked(case):
    result = review_fixed_pixel(**case)
    offline(result)
    assert result["status"] == "blocked" and result["preview"] is None and result["reason"]
    return result["reason"]


@pytest.mark.parametrize("noun", ["bowl", "cup", "table"])
def test_native_preview_without_mutating_the_world(frame_case, noun):
    case = _case(frame_case, noun)
    mark = case["selection"]
    assert mark["depth_m"] == pytest.approx(.725)
    assert mark["depth_sha256"] == sha256(case["view"]["depth"]).hexdigest()
    result = review_fixed_pixel(**case)
    offline(result)
    assert result["status"] == "preview" and result["object_id"] == mark["object_id"]
    assert result["image_sha256"] == mark["image_sha256"] and result["web_frame_id"] == 80001
    assert result["preview"]["frame"] == mark["web_frame_id"]
    assert ("method" in result["preview"]) == (noun != "table")
    assert frame_case[0]["data"]["objects"] == {}


@pytest.mark.parametrize("noun,change", [
    ("bottle", {}), ("bowl", {"point_on_object": None}), ("cup", {"fully_visible": False}),
    ("bowl", {"single_empty_light_container": 1}), ("table", {"clear_support": False}),
    ("cup", {"bbox_xyxy": [0, 5, 400, 200]}), ("bowl", {"bbox_xyxy": [250, 140, 280, 210]}),
    ("table", {"bbox_xyxy": [100.5, 120, 420, 230]}),
])
def test_box_alone_never_confirms_a_pixel(frame_case, noun, change):
    _blocked(_case(frame_case, noun, **change))


@pytest.mark.parametrize("name,key,value", [
    ("selection", "operator", "operator-b"), ("selection", "review_ref", "another"),
    ("selection", "image_sha256", "foreign"), ("selection", "web_frame_id", 9),
    ("selection", "observation_call_id", "foreign"), ("selection", "estimated_object", True),
    ("selection", "simulated", True), ("selection", "source_kind", "manual_reference"),
    ("selection", "depth_m", .8), ("selection", "noun", "cup"),
    ("operator", "observed_monotonic_s", 29), ("operator", "source", "estimate"),
    ("operator", "activity", "busy"), ("operator", "handoff", "unknown"),
    ("operator", "standing_confirmed", 1), ("operator", "call_id", "other"),
    ("request", "x", 249), ("request", "method", "auto"), ("request", "frame", 23),
    ("view", "jpeg", b"modified"), ("view", "depth", b"modified"),
])
def test_no_cross_frame_or_forged_evidence(frame_case, name, key, value):
    case = _case(frame_case)
    case[name][key] = value
    _blocked(case)


def test_clock_depth_and_holding_are_independent_requirements(frame_case):
    case = _case(frame_case, "table")
    assert _blocked(dict(case, now=case["now"] + .26)) == "stale_frame"
    assert _blocked(dict(case, operator=dict(case["operator"], holding_ref=""))) == "held_object_unconfirmed"
    _depth(case["view"], 0)
    assert _blocked(case) == "missing_pixel_depth"


def test_never_select_a_new_action_in_a_returned_or_populated_view(frame_case):
    case = _case(frame_case)
    obs = case["view"]["observation"]
    obs["scene_version"] = 3
    assert _blocked(case) == "wrong_fixed_view_for_action"
    obs["scene_version"] = 1
    obs["data"]["objects"] = {"other": {"noun": "bowl"}}
    assert _blocked(case) == "unmodified_camera_observation_required"


def _cpu(view, status, *, clipped=False):
    jpeg, data = view["jpeg"], view["observation"]["data"]
    context = _context(jpeg, data, data["frame_id"])
    box = [230, 0 if clipped else 160, 280, 220]
    candidate = dict(bbox_xyxy=box, reflected_box=box, scores=[.9, .9], clipped=clipped)
    row = dict(status=status, scope="semantic_2d_only", model_sha256=MODEL_SHA, target_label="bowl",
               image_sha256=context["image_sha256"], candidates=[candidate] * (2 if status == "ambiguous" else 1))
    semantic = semantic_inventory(jpeg, {"bowl": row})
    receipt = dict(provider="local_cpu", model_sha256=MODEL_SHA, context=context,
                   semantic=semantic, appearance=None)
    return review_relations(dict(context, source_kind="dexhand", synthetic=False, archived=False,
                                 frames=[data["frame_id"]], image_size=[640, 480], objects=deepcopy(semantic["objects"]),
                                 detector_receipt=receipt, receipt_sha256=digest(receipt)))


@pytest.mark.parametrize("status,clipped", [
    ("unique", False), ("ambiguous", False), ("poor_quality", True), ("unique", True),
])
def test_same_frame_cpu_can_veto_not_replace_the_review(frame_case, status, clipped):
    cpu = _cpu(_case(frame_case)["view"], status, clipped=clipped)
    case = _case(frame_case, cpu_inventory=cpu)
    if status != "unique" or clipped:
        assert _blocked(case) == "uncertain_cpu_container"
    else:
        assert review_fixed_pixel(**case)["status"] == "preview"
        _blocked(_case(frame_case, cpu_inventory=cpu, point_on_object=False))
        _blocked(_case(frame_case, cpu_inventory=cpu, noun="cup"))
    manual = _case(frame_case)
    original = review_fixed_pixel(**manual)
    manual["view"]["cpu_inventory"] = cpu
    if status == "unique" and not clipped:
        assert review_fixed_pixel(**manual) == original
    else:
        assert _blocked(manual) == "uncertain_cpu_container"
    _blocked(_case(frame_case, cpu_inventory=dict(cpu, receipt_sha256="changed")))


def test_original_b_clipped_bowl_has_depth_but_requires_a_new_view():
    # B was an observation, with no grasp request or handoff. Exercise only
    # the two evidence checks that this packet can support.
    root = Path(__file__).resolve().parents[1] / "data/619-b"
    run = "observe-B-sample"
    packet, receipt = root / (run + ".zip"), root / (run + "-cpu.json")
    if not packet.is_file() or not receipt.is_file():
        pytest.skip("local 619 B packet and CPU receipt not available")
    with ZipFile(packet) as archive:
        def read(name):
            return archive.read(run + "/" + name)

        obs = first_observation([json.loads(line) for line in read("events.jsonl").splitlines()])
        view = dict(jpeg=read("color.jpg"), depth=read("depth-001.png"), observation=obs,
                    capture=json.loads(read("capture.json")), cpu_inventory=json.loads(receipt.read_bytes()))
        x, y = json.loads(read("operator.json"))["points"][0]
    assert pixel_depth(view, x, y) > 0
    with pytest.raises(ValueError, match="uncertain_cpu_container"):
        _cpu_veto(view, dict(action="grasp", noun="bowl", x=x, y=y, observation_id=obs["observation_id"]))
