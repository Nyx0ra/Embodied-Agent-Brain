"""Bind an operator-reviewed target on one original DexHand view. No device I/O.

The caller checks the live bridge separately. A retrospective check uses the
original workstation clock at the decision, never the time of a later click.
"""
from hashlib import sha256
from io import BytesIO
from struct import Struct
from types import SimpleNamespace

from .action_evidence import _id
from .desk_placement import _number
from .g1config_dexhand import _arguments, _CLOSED, _FRAME, review_dexhand_pixel
from .topagent_binding import query_inventory
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


_CONTAINERS = ("bowl", "cup")
_OP_SCOPE = ("run_id", "task_id", "scene_version", "call_id", "action", "hand")


def _depth(view, x, y, *, support=False):
    from PIL import Image

    raw, capture = view["depth"], view["capture"]
    info = capture["dexhand"]
    scale = info["meta"]["depth_units_m_per_count"]
    _require(type(raw) is bytes and sha256(raw).hexdigest() == capture["depth_sha256"]
             and len(raw) == info["png"] and raw[24:26] == b"\x10\x00"
             and _number(scale) and scale > 0 and info["meta"]["aligned_to_color"] is True,
             "invalid_paired_depth")
    # prepare_view already validates the entire PNG. No nearest-neighbour
    # fallback, interpolation or blind depth estimate for a missing pixel.
    with Image.open(BytesIO(raw), formats=["PNG"]) as depth:
        _require(depth.size == (640, 480) and depth.n_frames == 1, "invalid_paired_depth")
        z = depth.getpixel((x, y)) * scale
        if support:
            # The pinned camera projects Z16 to a float32 depth array.
            # Count only direct readings inside both the physical and the
            # float32 cutoffs used by planning.surface.support. Never infer a plane.
            f32 = Struct("f")

            def single(value):
                return f32.unpack(f32.pack(value))[0]

            unit, low, high = map(single, (scale, .18, 1.1))

            def valid(value):
                return .18 < value * scale < 1.1 and low < single(value * unit) < high

            _require(valid(depth.getpixel((x, y))), "place_depth_out_of_range")
            area = [max(0, x - 14), max(0, y - 14), min(640, x + 15), min(480, y + 15)]
            values = depth.load()
            count = sum(valid(values[u, v]) for v in range(area[1], area[3]) for u in range(area[0], area[2]))
            _require(count >= 40, "insufficient_measured_place_depth")
            return dict(depth_sha256=capture["depth_sha256"], measured_pixels=count, crop_xyxy_exclusive=area)
    _require(_number(z) and z > 0, "missing_pixel_depth")
    return z


def place_depth_evidence(view, request):
    """Necessary measured-depth check only. No estimate of arm reach or surface slope."""
    args = _arguments(request)
    _require(args["action"] == "place" and args["frame"] == view["capture"]["web_frame_id"],
             "different_place_depth_frame")
    return _depth(view, args["x"], args["y"], support=True)


def fixed_selection(view, request, operator, *, noun, bbox_xyxy, review_ref, fully_visible,
                    single_empty_light_container=None, point_on_object=None, clear_support=None,
                    cpu_inventory=None):
    """Record the operator's separate box, point and scene judgements on the original image.

    The box is the full grasp object or a bounded landing patch on the table.
    A saved CPU receipt can veto a choice but cannot supply a human judgement.
    The ID identifies this annotation in this observation, never a persistent
    physical object. Invalid coordinates or missing depth raise ValueError.
    """
    args = _arguments(request)
    obs = view["observation"]
    data = obs["data"]
    row = {k: data[k] for k in ("run_id", "task_id", "scene_version", "camera_session",
                                "source_id", "frame_id", "device_timestamp_ms", *_FRAME)}
    row.update(**args, call_id=request["call_id"], observation_id=obs["observation_id"],
               operator=operator["operator"], state_ref=operator["state_ref"], clock_id=operator["clock_id"],
               observed_monotonic_s=operator["observed_monotonic_s"],
               source=operator["source"], source_kind="visual_review", synthetic=False,
               review_ref=review_ref, image_size=[640, 480], noun=noun, bbox_xyxy=list(bbox_xyxy),
               fully_visible=fully_visible, depth_sha256=view["capture"]["depth_sha256"],
               depth_m=_depth(view, args["x"], args["y"]))
    if args["action"] == "grasp":
        _require(clear_support is None, "unexpected_place_evidence")
        row.update(single_empty_light_container=single_empty_light_container,
                   point_on_object=point_on_object)
    else:
        _require(single_empty_light_container is None and point_on_object is None,
                 "unexpected_grasp_evidence")
        row.update(clear_support=clear_support)
    if cpu_inventory is not None:
        row["cpu_inventory"] = cpu_inventory
    row["object_id"] = f"{noun}_{digest(row)[:24]}"
    return row


def _inside(box, mark):
    left, top, right, bottom = box
    return left < mark["x"] < right and top < mark["y"] < bottom


def _interior(box):
    # Match the original detector's clipped-edge convention.
    left, top, right, bottom = box
    return min(left, top, 640 - right, 480 - bottom) > 1


def _cpu_veto(view, mark):
    # Optional replay only. Never load a model or require its dependencies on G1.
    from .field_rack_review import _check_cpu

    inventory = view.get("cpu_inventory", mark.get("cpu_inventory"))
    if "cpu_inventory" in mark:
        _require(digest(inventory) == digest(mark["cpu_inventory"]), "different_cpu_receipt")
    _require(inventory.get("observation_id", mark["observation_id"]) == mark["observation_id"],
             "foreign_cpu_observation")
    checked = _check_cpu(view["jpeg"], view["observation"]["data"], inventory)
    semantic = checked["detector_receipt"]["semantic"]
    detections = semantic["detections"]
    grasp = mark["action"] == "grasp"
    for label, item in detections.items():
        candidates = item["candidates"]
        if grasp and label in _CONTAINERS:
            if item["status"] == "not_detected" and not candidates:
                continue
            _require(label == mark["noun"] and item["status"] == "unique" and len(candidates) == 1
                     and not candidates[0].get("clipped") and not candidates[0].get("competing_ids")
                     and not candidates[0].get("needs_context")
                     and _interior(candidates[0]["bbox_xyxy"])
                     and any(o["noun"] == label for o in semantic["objects"].values()),
                     "uncertain_cpu_container")
            _require(_inside(candidates[0]["bbox_xyxy"], mark), "cpu_point_mismatch")
        elif label == "table":
            # Only the landing patch has to fit in the frame, not the entire table.
            if not grasp and candidates:
                _require(len(candidates) == 1 and _inside(candidates[0]["bbox_xyxy"], mark),
                         "cpu_table_mismatch")
        elif any(_inside(c["bbox_xyxy"], mark) for c in candidates):
            raise ValueError("cpu_pixel_conflict")


def _check_mark(view, request, operator, mark):
    expected = fixed_selection(
        view, request, operator, noun=mark["noun"], bbox_xyxy=mark["bbox_xyxy"],
        review_ref=mark["review_ref"], fully_visible=mark["fully_visible"],
        single_empty_light_container=mark.get("single_empty_light_container"),
        point_on_object=mark.get("point_on_object"), clear_support=mark.get("clear_support"),
        cpu_inventory=mark.get("cpu_inventory"))
    _require(digest(mark) == digest(expected) and _id(mark["review_ref"]),
             "foreign_or_changed_selection")
    box = mark["bbox_xyxy"]
    _require(isinstance(box, list) and len(box) == 4 and all(type(n) is int for n in box)
             and _interior(box) and _inside(box, mark) and mark["fully_visible"] is True,
             "visible_interior_pixel_required")
    if request["action"] == "grasp":
        _require(mark["noun"] in _CONTAINERS and mark["single_empty_light_container"] is True
                 and mark["point_on_object"] is True, "single_empty_light_container_pixel_required")
    else:
        _require(mark["noun"] == "table" and mark["clear_support"] is True,
                 "clear_table_pixel_required")
    # A later local CPU replay checks the original annotation without
    # changing its identity or claiming that inference ran on the robot.
    if "cpu_inventory" in mark or "cpu_inventory" in view:
        _cpu_veto(view, mark)


def review_fixed_pixel(view, request, operator, selection, *, now):
    """Review one choice after an independent online/idle bridge check. Preview only."""
    blocked = dict(_CLOSED, status="blocked", preview=None)
    try:
        obs = view["observation"]
        data = obs["data"]
        _require(all(_external(row) and row.get("source_kind") not in ("estimated", "manual_reference")
                     and not any(row.get(k) for k in
                     ("estimated", "estimated_object", "estimated_depth")) for row in
                     (view, view["capture"], obs, data, operator, selection))
                 and _matches(data, objects={}, synthetic=False, source_kind="dexhand"),
                 "unmodified_camera_observation_required")
        grasp = request["action"] == "grasp"
        _require(_matches(obs, scene_version=1 if grasp else 2)
                 and (obs["target_call_id"] is None if grasp else _id(obs["target_call_id"])),
                 "wrong_fixed_view_for_action")
        _require(_matches(operator, **{k: request[k] for k in _OP_SCOPE},
                          source="operator_visual_review", sole_operator=True,
                          standing_confirmed=True, workspace_clear=True, activity="idle",
                          handoff="confirmed") and _id(operator.get("operator")) and _id(operator.get("clock_id"))
                 and operator.get("service_status", "online") == "online",
                 "operator_confirmation_required")
        _check_mark(view, request, operator, selection)
        oid = selection["object_id"]
        target = {k: selection[k] for k in ("noun", "bbox_xyxy", "review_ref", "source_kind", *_FRAME)}
        annotated = dict(obs, data=dict(data, objects={oid: target}))
        ctx = SimpleNamespace(run_id=data["run_id"], task_id=data["task_id"],
                              scene_version=data["scene_version"], observations=(annotated,),
                              exclusions=(), clarification=None)
        binding = query_inventory(dict(target_label=target["noun"]), ctx, {})
        link = {k: selection[k] for k in ("observation_id", *_FRAME)}
        _require(all(k not in operator or _matches(operator, **{k: v}) for k, v in link.items()),
                 "foreign_operator_confirmation")
        state = dict(operator, **link, service_status="online")
        return review_dexhand_pixel(request, observation=annotated, capture=view["capture"],
                                    jpeg=view["jpeg"], binding=binding, pixel_evidence=selection,
                                    host_state=state, now=now)
    except ValueError as error:
        return dict(blocked, reason=str(error))
    except (AttributeError, ImportError, IndexError, KeyError, OSError, OverflowError, RecursionError,
            SyntaxError, TypeError):
        return dict(blocked, reason="invalid_fixed_evidence")
