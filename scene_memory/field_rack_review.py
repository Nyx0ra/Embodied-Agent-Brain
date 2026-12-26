"""Read a saved 619 DexHand view, without acquiring a frame or dispatching a skill.

The field B operator is an independent observation source. Three clicks only
locate the signed visual judgements. Neither the depth samples nor the CPU
detector establish table contact, layer number, visibility or vacancy.
"""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
import re
from stat import S_IFMT, S_IFREG
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from core.structured_output import strict_json

from .action_evidence import _id
from .dexhand_camera import _images
from .topagent_effect import _coral
from .topagent_handoff import _before
from .topagent_inventory import _context, cpu_inventory
from .topagent_observation_needs import observation_needs
from .topagent_readonly import first_observation, validate_saved_capture
from .topagent_relations import review_relations
from .topagent_shelf import semantic_inventory
from .v6_log import _matches, _require, digest


# Original 12/21 field/view.py wording and pixel coordinates, before any resizing.
_LABELS = ["桌上唯一粉碗", "碗底与桌面的接触处", "空闲的第二层中央"]
_CONDITIONS = "只有一只碗和一个架子，粉碗直接在桌上。第二层边界清晰、完全可见且空闲。"
_LINK = ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")
_RETURN_NAME = re.compile(r"observe-B-[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
_TERMINAL_FILES = {"result.json", "terminal.log"}
_FRAME_FILES = {"events.jsonl", "camera_diagnostics.jsonl", "capture.json",
                "camera.json", "color.jpg", "depth-001.png"}
_ALLOWED_FILES = _TERMINAL_FILES | _FRAME_FILES | {"operator-status.json", "operator.json"}
_MAX_MEMBER_BYTES = 8 * 1024 * 1024


def _read(path):
    _require(path.is_file() and not path.is_symlink(), "missing_or_linked_" + path.name)
    return path.read_bytes()


def _field_initial(events, scope):
    # field.py writes AgentSession.audit directly. Only the A driver decorates
    # each row with profile and synthetic. Do not manufacture these on replay.
    _require(events and events[0]["event"] == "session_started"
             and all(_matches(e, **scope, seq=i) and e.get("profile", "integration") == "integration"
                     and e.get("synthetic", False) is False and not any(
                         e.get(k) for k in ("simulated", "sent", "sent_to_device", "real_execution"))
                     for i, e in enumerate(events, 1)), "invalid_field_audit")
    cid = scope["task_id"] + ".c0001"
    trace = [e for e in events if e.get("call_id") == cid and e["event"] != "skill_io"]
    _require([e["event"] for e in trace] == ["tool_request", "call_created", "call_settled", "tool_result"]
             and _matches(trace[0], tool="observe", model_args={})
             and _matches(trace[1], skill="observe", role="observe", scene_version=0)
             and _matches(trace[2], status="ok", step_state="done")
             and _matches(trace[3], tool="observe", status="ok", handler_called=True), "invalid_field_observe")
    reply = trace[3]["result"]
    oid = scope["task_id"] + ":o0001"
    _require(_matches(reply, call_id=cid, skill="observe", status="ok", observations=[oid])
             and len(reply["facts"]) == 1 and reply["facts"][0]["subject"] == "world", "missing_field_facts")
    data = reply["facts"][0]["data"]
    _require(_coral(data) and _matches(data, **scope, observation_call_id=cid, source_kind="dexhand",
                                      after_call_id=None, synthetic=False, scene_version=1),
             "invalid_field_frame")
    return dict(subject="world", data=data, observation_id=oid, after_call=cid, target_call_id=None,
                scene_version=data["scene_version"])


def _view(folder, capture, jpeg):
    """A has an observe-only log. B refresh is a host_call, not a second tool_result."""
    field = folder.name in ("view1", "view2")
    log = folder.parent / "events-before.jsonl" if field else folder / "events.jsonl"
    events = [strict_json(line) for line in _read(log).decode("utf-8-sig").splitlines()]
    if not field:
        first = first_observation(events)
        return first["data"], first["observation_id"]
    scope = {k: capture[k] for k in ("run_id", "task_id")}
    first = _field_initial(events, scope)
    if folder.name == "view1":
        return first["data"], first["observation_id"]
    cid = capture["observation_call_id"]
    trace = [e for e in events if e.get("call_id") == cid and e["event"] != "skill_io"]
    _require([e["event"] for e in trace] == ["call_created", "host_call", "call_settled"]
             and _matches(trace[0], role="observe", skill="observe", scene_version=first["scene_version"])
             and _matches(trace[1], skill="observe", purpose="preaction", target=None)
             and _matches(trace[2], status="ok", step_state="done"), "unlinked_preaction_refresh")
    ctx = SimpleNamespace(**scope, skill="observe", call_id=cid, observations=(first,),
                          target=None, scene_version=first["scene_version"])
    return _before(ctx, capture, jpeg)["observations"][0]["data"], None


def _check_cpu(jpeg, data, inventory):
    """Re-project the frozen detector output, never trust appended objects or relations."""
    from .tabletop_semantics import MODEL_SHA

    context = _context(jpeg, data, data["frame_id"])
    receipt = inventory.get("detector_receipt")
    _require(_matches(receipt, provider="local_cpu", model_sha256=MODEL_SHA, context=context)
             and _matches(inventory, **context, source_kind=data["source_kind"], synthetic=False, archived=False,
                          frames=[data["frame_id"]], image_size=[640, 480], receipt_sha256=digest(receipt)),
             "unlinked_cpu_receipt")
    semantic = semantic_inventory(jpeg, receipt["semantic"]["detections"], receipt["appearance"])
    expected = review_relations(dict(context, source_kind=data["source_kind"], synthetic=False, archived=False,
                                     frames=[data["frame_id"]], image_size=[640, 480],
                                     objects=semantic["objects"], detector_receipt=receipt,
                                     receipt_sha256=digest(receipt)))
    _require(semantic == receipt["semantic"] and digest(expected) == digest(
        {k: v for k, v in inventory.items() if k != "observation_id"}), "changed_cpu_inventory")
    return expected


def _marks(verdict, data, depth, units):
    from PIL import Image

    link = {key: data[key] for key in _LINK}
    _require(_matches(verdict, **link, source="operator_visual_review", confirmed=True,
                      automatic_detection=False, labels=_LABELS, conditions=_CONDITIONS)
             and set(verdict) == set(_LINK) | {"source", "confirmed", "automatic_detection", "labels",
                                               "conditions", "points", "recorded_ns", "operator"}
             and _id(verdict["operator"]) and verdict["operator"].isprintable()
             and len(verdict["operator"]) <= 24 and type(verdict["recorded_ns"]) is int
             and verdict["recorded_ns"] > 0, "invalid_or_foreign_operator_review")
    points = verdict["points"]
    _require(isinstance(points, list) and len(points) == 3 and all(
        isinstance(p, list) and len(p) == 2
        and all(type(n) is int and 0 <= n < limit for n, limit in zip(p, (640, 480)))
        and all((x - p[0]) ** 2 + (y - p[1]) ** 2 >= 36 for x, y in points[:i])
        for i, p in enumerate(points)), "invalid_field_clicks")
    marks = []
    with Image.open(BytesIO(depth), formats=["PNG"]) as image:
        for label, xy in zip(_LABELS, points):
            z = image.getpixel(tuple(xy)) * units
            _require(isfinite(z), "invalid_point_depth")
            marks.append(dict(label=label, xy=xy, depth_m=z or None))
    return marks


def _inside(xy, item):
    left, top, right, bottom = item["bbox_xyxy"]
    return left <= xy[0] <= right and top <= xy[1] <= bottom


def _project(data, cpu, verdict):
    """Use explicit field B roles, never invent a rectangle or edit the detector receipt."""
    points = verdict["points"]
    bowl, contact, shelf = points
    if contact[1] <= bowl[1]:
        return None, "review_bowl_contact_points"
    by_noun = {o["noun"]: o for o in cpu["objects"].values()} if cpu else {}
    if any(_inside(shelf, o) for noun, o in by_noun.items() if noun != "table"):
        return None, "review_layer_point_overlap"
    if "screen" in by_noun and any(_inside(p, by_noun["screen"]) for p in points):
        return None, "review_screen_overlap"
    if "bowl" in by_noun:
        left, _, right, _ = by_noun["bowl"]["bbox_xyxy"]
        if not _inside(bowl, by_noun["bowl"]) or not left <= contact[0] <= right:
            return None, "review_bowl_point_disagreement"
    if "table" in by_noun and not _inside(contact, by_noun["table"]):
        return None, "review_table_contact_disagreement"

    review_ref = digest(verdict)
    link = {k: data[k] for k in _LINK}
    # Keep the field inventory separate if the detector did not establish a pink bowl.
    auto = cpu if by_noun.get("bowl", {}).get("color") == "pink" else None
    source = auto or dict(data, objects={}, receipt_sha256=review_ref)
    objects = dict(source["objects"])
    ids = {o["noun"]: oid for oid, o in objects.items()}
    for noun, point in zip(("bowl", "table", "rack"), points):
        if noun not in ids:
            ids[noun] = noun
            objects[noun] = dict(id=noun, noun=noun, point_xy=point, review_ref=review_ref,
                                 source_kind="visual_review", image_sha256=data["image_sha256"])
            if noun == "bowl":
                objects[noun]["color"] = "pink"
    evidence = dict(link, source_kind="visual_review", synthetic=False, receipt_sha256=source["receipt_sha256"],
                    operator_review_sha256=review_ref,
                    support=[dict(object_id=ids["bowl"], table_id=ids["table"], direct=True, contact_visible=True)],
                    layers=[dict(rack_id=ids["rack"], layer=2, boundaries_visible=True,
                                 fully_visible=True, occupancy="free")])
    return review_relations(dict(source, objects=objects, relation_evidence=evidence)), None


def review_rack_frame(run_dir, inventory=None, *, operator=None, model=None, profile=None):
    """Check A or B/view1 or B/view2. Invalid frame links raise ValueError.

    Pass an unreviewed cpu_inventory or local model/profile, or neither for an
    operator-only review. operator defaults to the original operator.json.
    cpu_needs always describes the isolated detector result before human input.
    """
    _require(not (model is not None and inventory is not None) and (profile is None or model is not None),
             "choose_one_cpu_source")
    folder = Path(run_dir)
    capture = strict_json(_read(folder / "capture.json"))
    jpeg = _read(folder / "color.jpg")
    _require(capture.get("source_kind") == "dexhand" and "depth_file" in capture
             and capture.get("after_call_id") is None, "expected_preaction_dexhand_rgbd")
    data, observation_id = _view(folder, capture, jpeg)
    host_review = data.get("receipt_sha256") if data.get("relation_source") == "visual_review" else None
    validate_saved_capture(folder, capture, jpeg, data=data)
    depth = _read(folder / capture["depth_file"])
    _require(sha256(depth).hexdigest() == capture["depth_sha256"], "invalid_paired_depth")
    _images(jpeg, depth)
    # Do not feed the host's own previously assigned labels to the detector.
    empty = dict(data, objects={})
    empty.pop("inventory_scope", None)
    data = dict(_context(jpeg, empty, data["frame_id"]),
                source_kind="dexhand", synthetic=False, objects={})
    if model is not None:
        inventory = cpu_inventory(jpeg, data, model, profile=profile)
    if inventory is not None and "observation_id" in inventory:
        _require(observation_id is not None and inventory["observation_id"] == observation_id,
                 "foreign_cpu_observation")
    cpu = _check_cpu(jpeg, data, inventory) if inventory is not None else None
    if observation_id is not None:
        data["observation_id"] = observation_id
        if cpu is not None:
            cpu["observation_id"] = observation_id
    cpu_needs = observation_needs(cpu, "05") if cpu else None
    marks, result, reason = [], cpu or data, "missing_field_operator_review"
    path = folder / "operator.json"
    if path.exists():
        original = strict_json(_read(path))
        _require(isinstance(original, dict) and (operator is None or digest(operator) == digest(original)),
                 "operator_review_mismatch")
        operator = original
    if operator is not None:
        _require(host_review is None or host_review == digest(operator), "different_host_operator_receipt")
        report = folder.parent / "report.json"
        if folder.name in ("view1", "view2") and report.exists():
            _require(_matches(strict_json(_read(report)), kind="B", run_id=data["run_id"],
                              task_id=data["task_id"], operator=operator["operator"]),
                     "different_field_operator")
        marks = _marks(operator, data, depth, capture["dexhand"]["meta"]["depth_units_m_per_count"])
        if any(mark["depth_m"] is None for mark in marks):
            reason = "missing_point_depth"
        else:
            projected, reason = _project(data, cpu, operator)
            result = projected or result
    elif cpu_needs and cpu_needs["facts"]["pink_bowl_candidate"]["status"] != "established":
        reason = "no_pink_bowl_candidate"
    needs = observation_needs(result, "05")
    return dict(status=needs["status"], reason=reason, inventory=result, needs=needs, cpu_needs=cpu_needs,
                operator_review_sha256=digest(operator) if operator is not None else None,
                points=marks, depth_sha256=capture["depth_sha256"], execution_authorized=False,
                physical_result_verified=False, sent=False)


def _review_b_dir(folder, names, inventory, *, model, profile):
    from .topagent_skills import SHELF
    from .topagent_stations import review_station_view

    terminal = strict_json(_read(folder / "result.json"))
    _require(_matches(terminal, task="B", source="dexhand", sent=False, execution_authorized=False,
                      actual_host_request=False, physical_result_verified=False)
             and digest(terminal) == digest(strict_json(_read(folder / "terminal.log"))),
             "inconsistent_B_terminal_result")
    report = dict(task="B", source="dexhand", run_directory=folder.name, sent=False,
                  execution_authorized=False, physical_result_verified=False)
    if terminal["status"] == "blocked":
        _require(not {"operator-status.json", "operator.json"}.intersection(names)
                 and _matches(terminal, host_link_verified=False), "inconsistent_blocked_B_return")
        # A partial return can include a frame. Keep the original error without certifying the image.
        return dict(report, status="blocked", reason="field_reported_blocked", camera_status="unverified",
                    field_stage=terminal.get("stage"), field_code=terminal.get("code"))
    _require(_FRAME_FILES | {"operator-status.json"} <= names, "incomplete_B_return")
    _require(_matches(terminal, status="needs_observation", host_link_verified=True, preview=None,
                      missing=["same_frame_objects"], inventory_source="host"), "unexpected_B_terminal_result")
    mark_record = strict_json(_read(folder / "operator-status.json"))
    mark_status = mark_record["review"]
    _require(mark_status in ("recorded", "declined", "unavailable")
             and set(mark_record) == {"review", "automatic_detection"}
             and mark_record["automatic_detection"] is False
             and ("operator.json" in names) == (mark_status == "recorded"), "inconsistent_B_operator_review")

    capture = strict_json(_read(folder / "capture.json"))
    scope = {k: capture[k] for k in ("run_id", "task_id", "observation_call_id")}
    frame = validate_saved_capture(folder, capture, _read(folder / "color.jpg"))
    _require(_matches(terminal, **scope, frame=frame, observation_id=scope["task_id"] + ":o0001"),
             "unlinked_B_terminal_frame")
    rows = [strict_json(line) for line in _read(folder / "camera_diagnostics.jsonl").splitlines()]
    phase = [row["phase"] for row in rows]
    latest = {k: capture[k] for k in ("serial", "session", "frame_id", "baseline_frame_id", "web_frame_id",
                                     "baseline_web_frame_id", "device_timestamp_ms", "baseline_timestamp_ms", "sha256")}
    _require(len(rows) >= 2 and phase[0] == "started" and phase[-1] == "captured"
             and all(p in ("opening", "connected", "baseline", "waiting", "received") for p in phase[1:-1])
             and all(_matches(row, **scope, source="dexhand", task="B", seq=i, attempt=1)
                     for i, row in enumerate(rows, 1))
             and _matches(rows[-1], **latest), "unlinked_B_camera_diagnostics")
    rack = review_rack_frame(folder, inventory, model=model, profile=profile)
    station = review_station_view(rack, skill=SHELF, target=dict(target_label="bowl",
                                                                 attributes=dict(color="pink")))
    return dict(report, status=rack["status"], reason=rack["reason"], camera_status="linked_single_capture",
                operator_status=mark_status, frame=frame, rack_review=rack, station_review=station)


def review_b_return(path, inventory=None, *, model=None, profile=None):
    """Review the deployed B single-shot return as a directory or its original ZIP."""
    path = Path(path)
    is_directory = path.is_dir()
    name = path.name if is_directory else path.stem
    _require(not path.is_symlink() and _RETURN_NAME.fullmatch(name)
             and (is_directory or path.suffix.lower() == ".zip"), "expected_observe_B_return")
    if is_directory:
        files = list(path.iterdir())
        names = {p.name for p in files}
        _require(_TERMINAL_FILES <= names <= _ALLOWED_FILES
                 and all(p.is_file() and not p.is_symlink() and p.stat().st_size <= _MAX_MEMBER_BYTES
                         for p in files), "unexpected_B_return_files")
        return _review_b_dir(path, names, inventory, model=model, profile=profile)

    with ZipFile(path) as archive:
        members = archive.infolist()
        names = {m.filename.removeprefix(name + "/") for m in members}
        # Validate the exact flat layout before writing any file. Read every member so CRC is checked.
        _require(_TERMINAL_FILES <= names <= _ALLOWED_FILES and len(names) == len(members)
                 and all(m.filename == name + "/" + m.filename.rsplit("/", 1)[-1]
                         and S_IFMT(m.external_attr >> 16) in (0, S_IFREG)
                         and m.compress_type in (ZIP_DEFLATED, ZIP_STORED) and not m.flag_bits & 1
                         and m.file_size <= _MAX_MEMBER_BYTES for m in members), "unexpected_B_zip_members")
        with TemporaryDirectory(prefix="619-B-review-") as work:
            folder = Path(work) / name
            folder.mkdir()
            for file_name in names:
                (folder / file_name).write_bytes(archive.read(name + "/" + file_name))
            return _review_b_dir(folder, names, inventory, model=model, profile=profile)
