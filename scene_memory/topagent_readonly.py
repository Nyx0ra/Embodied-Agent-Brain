"""Link initial and post-shelf camera frames to TopAgent. No acquisition or dispatch."""
from copy import deepcopy
from hashlib import sha256
import re

from core.structured_output import strict_json

from .action_evidence import _id
from .box_capture_link import _CAMERA_KEYS, coral_frame_problem
from .station_frame import (CAMERA_KINDS, camera_linked, camera_source, exposure_bounds,
                            normalize_initial_coral_frame, same_camera_service, validate_rgb_image)
from .topagent_binding import binding_specs
from .topagent_preview import shelf_preview
from .topagent_shelf import QUERIES, appearance_regions, review_shelf, semantic_regions
from .v6_log import _matches, _require


def _frame_objects(inventory, data):
    # TopAgent supports label or noun and permits the dictionary key to supply id.
    objects = {}
    if "source_kind" in inventory:
        _require(camera_source(inventory) == camera_source(data), "foreign_inventory")
    for row in (inventory, *inventory["objects"].values()):
        _require(not any(row.get(k) for k in ("synthetic", "simulated", "preview_only", "archived"))
                 and row.get("source_kind") not in ("map", "synthetic", "simulated", "manual_reference")
                 and (row.get("source_kind") not in CAMERA_KINDS or camera_source(row) == camera_source(data))
                 and all(k in data and _matches(row, **{k: data[k]}) for k in
                         ("run_id", "task_id", "observation_call_id", "scene_version", "capture_request_id",
                          "after_call_id", "map_version", "camera_session", "frame_id", "source_id", "web_frame_id",
                          "device_timestamp_ms", "evidence_ref", "image_sha256") if k in row), "foreign_inventory")
    for oid, obj in inventory["objects"].items():
        noun = obj.get("noun", obj.get("label"))
        _require(_id(oid) and _id(noun) and obj.get("label", noun) == noun
                 and obj.get("id", oid) == obj.get("object_id", oid) == oid, "invalid_frame_object")
        objects[oid] = dict(obj, id=oid, noun=noun)
    return objects


def _initial_data(ctx):
    _require(ctx.skill == "observe" and ctx.target is None and not ctx.observations
             and ctx.step_id is None and type(ctx.scene_version) is int and ctx.scene_version >= 0
             and all(_id(k) for k in (ctx.task_id, ctx.run_id, ctx.call_id)), "not_initial_observe")
    return dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=None, scene_version=ctx.scene_version + 1, synthetic=False,
                source_kind="coral", objects={})


def initial_capture_result(ctx, capture, jpeg, *, inventory=None, appearance_profile=None,
                           semantic_detector=None):
    """Use camera metadata saved with the current observe context.

    An optional reference profile provides search windows only when no semantic
    provider has reported. Never merge visual hints into a provider's inventory.
    """
    _require(capture.get("after_call_id") is None, "action_frame_is_not_initial")
    return _capture_result(_initial_data(ctx), capture, jpeg, inventory, appearance_profile, semantic_detector)


def post_shelf_capture_result(ctx, capture, jpeg, *, receipt, inventory=None, appearance_profile=None,
                              semantic_detector=None):
    """Associate the first returned or supplemental frame with a settled shelf call.

    The advance check only establishes device order, not post-stop exposure or effect.
    """
    from .topagent_effect import shelf_control_returned

    _require(ctx.skill == "observe" and _id(ctx.call_id) and shelf_control_returned(ctx, receipt),
             "matching_control_return_required")
    return _post_capture(ctx, capture, jpeg, inventory, appearance_profile, semantic_detector)


def _post_capture(ctx, capture, jpeg, inventory=None, appearance_profile=None, semantic_detector=None):
    """Camera continuity only. The caller checks the original control return first."""
    from .topagent_effect import _coral

    action_id = ctx.target["call_id"]
    _require(ctx.call_id != action_id and _matches(capture, after_call_id=action_id),
             "unlinked_post_action_frame")
    previous = next((o for o in reversed(ctx.observations) if o["subject"] == "world"), None)
    _require(previous is not None, "missing_prior_world")
    old = previous["data"]
    _require(_coral(old) and same_camera_service(old, capture, capture=True)
             and _matches(old, run_id=ctx.run_id, task_id=ctx.task_id, synthetic=False,
                      source_id=capture["serial"], camera_session=capture["session"],
                      map_version=capture.get("map_version"))
             and _id(old.get("map_version"))
             and type(capture.get("baseline_frame_id")) is int
             and 0 <= old["frame_id"] <= capture["baseline_frame_id"]
             and type(capture.get("baseline_timestamp_ms")) in (float, int)
             and 0 <= old["device_timestamp_ms"] <= capture["baseline_timestamp_ms"]
             and all(o["data"].get("image_sha256") != capture["sha256"] for o in ctx.observations),
             "changed_or_reused_camera_evidence")
    data = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=action_id, scene_version=ctx.scene_version + 1, synthetic=False, objects={})
    return _capture_result(data, capture, jpeg, inventory, appearance_profile, semantic_detector)


def _capture_result(data, capture, jpeg, inventory, appearance_profile, semantic_detector):
    frame = normalize_initial_coral_frame(jpeg, capture)
    data.update(source_kind=camera_source(capture, default="coral"),
                source_id=capture["serial"], evidence_ref=frame["resource_id"],
                image_sha256=frame["image_sha256"], camera_session=frame["session"],
                frame_id=frame["frame_id"], device_timestamp_ms=frame["device_timestamp_ms"],
                exposure_verified=False, post_settled_verified=False)
    if "web_frame_id" in frame:
        data["web_frame_id"] = frame["web_frame_id"]
    if "map_version" in capture:
        _require(_id(capture["map_version"]), "invalid_map_version")
        data["map_version"] = capture["map_version"]
    _check_capture_scope(data, capture, frame)
    # Keep a separately calibrated exposure, if provided. Raw device ticks
    # alone never establish a common clock with controller-side events.
    if (capture.get("timestamp_source") == "exposure" and _id(capture.get("clock_id"))
            and type(capture.get("exposure_ns")) is int and capture["exposure_ns"] >= 0):
        data.update(clock_id=capture["clock_id"], exposure_ns=capture["exposure_ns"],
                    timestamp_source="exposure")
    if "exposure_error_ns" in capture:
        _require("exposure_ns" in data, "invalid_exposure_interval")
        exposure_bounds(capture)
        data["exposure_error_ns"] = capture["exposure_error_ns"]
    if inventory is None:
        cues = appearance_regions(jpeg, appearance_profile) if appearance_profile is not None else None
        if cues:
            data.update(objects=cues["regions"], inventory_scope=cues["scope"],
                        appearance_status=cues["appearance_status"], profile_id=cues["profile_id"])
        if semantic_detector is not None:
            result = semantic_regions(jpeg, semantic_detector, cues)
            data.update(objects=result["objects"], inventory_scope=result["scope"],
                        screen_conflicts=result["screen_conflicts"],
                        semantic_status={k: v["reason"] for k, v in result["detections"].items()})
    return _result(data, inventory)


def _check_capture_scope(data, capture, frame):
    _require(_matches(capture, **{k: data[k] for k in ("run_id", "task_id", "observation_call_id")})
             and "capture_request_id" not in data
             and camera_source(data) == camera_source(capture, default="coral")
             and ("web_frame_id" not in frame or (camera_linked(data)
                  and _matches(data, web_frame_id=frame["web_frame_id"],
                               device_timestamp_ms=frame["device_timestamp_ms"])))
             and _matches(data, source_id=capture["serial"], evidence_ref=frame["resource_id"],
                          image_sha256=frame["image_sha256"])
             and capture.get("after_call_id") == data["after_call_id"]
             and all(_matches(data, **{key: value}) for key, value in (
                 ("camera_session", frame["session"]), ("frame_id", frame["frame_id"]),
                 ("device_timestamp_ms", frame["device_timestamp_ms"]), ("map_version", capture.get("map_version")))
                     if key in data), "unlinked_initial_capture")


def validate_saved_capture(folder, capture, jpeg, *, data=None, on_depth=None):
    """Check an archived camera packet and paired files before interpreting the image."""
    frame = normalize_initial_coral_frame(jpeg, capture)
    if folder is not None and (folder / "camera.json").exists():
        raw = {k: v for k, v in capture.items() if k not in ("run_id", "task_id", "observation_call_id")}
        camera = folder / "camera.json"
        _require(not camera.is_symlink(), "original_camera_metadata_mismatch")
        original = strict_json(camera.read_bytes())
        _require(isinstance(original, dict), "original_camera_metadata_mismatch")
        # Field B/C append both fields in Host.view. Observe-only A does not.
        if (re.fullmatch(r"view[1-9][0-9]*", folder.name) and "after_call_id" in raw
                and _id(raw.get("map_version")) and (raw["after_call_id"] is None or _id(raw["after_call_id"]))
                and not {"after_call_id", "map_version"}.intersection(original)):
            del raw["after_call_id"], raw["map_version"]
        _require(original == raw, "original_camera_metadata_mismatch")
    if "depth_file" in capture:
        name = capture["depth_file"]
        _require(folder is not None and camera_source(capture) == "dexhand"
                 and isinstance(name, str) and re.fullmatch(r"depth-[0-9]{3}\.png", name),
                 "unexpected_depth_file")
        depth = folder / name
        _require(not depth.is_symlink() and depth.is_file() and depth.stat().st_size == capture["dexhand"]["png"],
                 "invalid_paired_depth")
        raw_depth = depth.read_bytes()
        _require(len(raw_depth) == capture["dexhand"]["png"]
                 and sha256(raw_depth).hexdigest() == capture["depth_sha256"], "invalid_paired_depth")
        if on_depth is not None:
            on_depth(raw_depth)
    if data is not None:
        _check_capture_scope(data, capture, frame)
    return frame


def initial_coral_result(ctx, request, receipt, jpeg, *, inventory=None):
    """Use a CoralSite.capture receipt and its request saved BEFORE capture."""
    data = _initial_data(ctx)
    _require(request.get("capture_request_id") == ctx.call_id
             and type(request.get("anchor_id")) is int
             and all(_id(request.get(k)) for k in _CAMERA_KEYS if k != "anchor_id")
             and _matches(receipt, **{k: request[k] for k in _CAMERA_KEYS}), "foreign_capture_request")
    data.update(source_id=request["viewpoint_id"],
                capture_request_id=request["capture_request_id"], evidence_ref=receipt["resource_id"],
                image_sha256=receipt["sha256"])
    match_frame(data, receipt, jpeg)
    return _result(data, inventory)


def _result(data, inventory):
    if inventory is not None:
        _require(_matches(inventory, image_sha256=data["image_sha256"], synthetic=False,
                          evidence_ref=data["evidence_ref"])
                 and isinstance(inventory.get("objects"), dict), "foreign_inventory")
        data["objects"] = deepcopy(_frame_objects(inventory, data))
        for key in ("robot_station", "held", "inventory_scope"):
            if key in inventory:
                data[key] = deepcopy(inventory[key])
    return dict(status="ok", scene_version=data["scene_version"],
                observations=[dict(subject="world", data=data)])


def first_observation(events):
    """Accept the native integration log up to one completed passive observe."""
    _require(events and events[0].get("event") == "session_started", "missing_session_start")
    scope = {k: events[0].get(k) for k in ("run_id", "task_id")}
    _require(all(map(_id, scope.values())), "missing_run_or_task")
    sequence, trace = 0, []
    for e in events:
        _require(_matches(e, **scope, profile="integration", synthetic=False),
                 "foreign_or_offline_session")
        _require(not any(e.get(k) for k in ("sent", "sent_to_device", "real_execution",
                                            "execution_authorized", "simulated")), "unsafe_event")
        if e["event"] == "task" and sequence == 1 and "seq" not in e:
            continue  # RunLog emits this header outside the numbered session audit.
        sequence += 1
        _require(_matches(e, seq=sequence), "incomplete_or_reordered_log")
        if e["event"] in ("tool_request", "call_created", "call_settled", "tool_result"):
            trace.append(e)
        elif e["event"] not in ("session_started", "status", "model_request", "model_turn", "skill_io"):
            raise ValueError("unexpected_event_in_initial_observation")
    _require([e["event"] for e in trace] == ["tool_request", "call_created", "call_settled", "tool_result"],
             "expected_one_observe_only")
    request, created, settled, reply = trace
    cid = request["call_id"]
    _require(cid == scope["task_id"] + ".c0001" and _matches(request, tool="observe", model_args={})
             and _matches(created, skill="observe", role="observe", call_id=cid, step_id=None)
             and _matches(settled, call_id=cid, status="ok", step_state="done")
             and _matches(reply, tool="observe", call_id=cid, handler_called=True, status="ok")
             and _matches(reply["result"], skill="observe", call_id=cid, status="ok", step_id=None)
             and all(_matches(e, call_id=cid, skill="observe") for e in events
                     if e["event"] == "skill_io"), "unmatched_observe_call")
    result = reply["result"]
    _require(isinstance(result["observations"], list) and isinstance(result["facts"], list)
             and len(result["observations"]) == len(result["facts"]) == 1, "expected_one_inventory")
    oid, row = result["observations"][0], result["facts"][0]
    data = row["data"]
    _require(oid == scope["task_id"] + ":o0001" and row["subject"] == "world" and not data.get("archived")
             and not data.get("preview_only") and camera_source(data) is not None
             and (camera_linked(data) or (camera_source(data) == "coral"
                                          and _id(data.get("capture_request_id"))
                                          and str(data.get("evidence_ref")).startswith("coral:")))
             and _matches(data, **scope, observation_call_id=cid, after_call_id=None, synthetic=False)
             and not data.get("simulated") and not result["data"].get("synthetic")
             and not result["data"].get("simulated"), "missing_external_coral_inventory")
    version = data["scene_version"]
    _require(type(created["scene_version"]) is int and type(version) is int
             and 0 <= created["scene_version"] == version - 1 and _id(data.get("evidence_ref"))
             and _id(data.get("source_id")), "invalid_observation_scope")
    return dict(row, observation_id=oid, after_call=cid, target_call_id=None, scene_version=version)


def match_frame(data, receipt, jpeg):
    """The camera call ID is independent of the Agent call ID."""
    _require(camera_source(data) == camera_source(receipt, default="coral") == "coral"
             and isinstance(receipt.get("coral"), dict)
             and camera_source(receipt["coral"], default="coral") == "coral"
             and _matches(receipt, freshness_evidence_level="coral_advancing_frame",
                      resource_id=data["evidence_ref"], capture_request_id=data.get("capture_request_id"))
             and _id(receipt.get("capture_request_id")) and _id(receipt.get("call_id"))
             and receipt["capture_request_id"] == data["observation_call_id"]
             and receipt.get("viewpoint_id", data["source_id"]) == data["source_id"]
             and not any(receipt.get(k) for k in ("synthetic", "simulated", "archived", "preview_only")),
             "unlinked_camera_receipt")
    checksum = sha256(jpeg).hexdigest()
    problem = coral_frame_problem(receipt, checksum, validate_rgb_image(jpeg, "image/jpeg"))
    if problem:
        raise ValueError(problem)
    _require(data.get("image_sha256") == checksum, "observation_digest_conflict")
    meta = receipt["coral"]
    return dict(camera_call_id=receipt["call_id"], capture_request_id=receipt["capture_request_id"],
                resource_id=receipt["resource_id"], image_sha256=checksum,
                session=meta["session"], frame_id=meta["frame_id"],
                device_timestamp_ms=meta["device_timestamp_ms"], exposure_verified=False)


def _local_bindings(obs):
    from agent_v1.integration import validate_binding
    from agent_v1.tools import CallContext

    data = obs["data"]
    scope = dict(run_id=data["run_id"], task_id=data["task_id"], scene_version=obs["scene_version"])
    inspect, bind = binding_specs()
    rows = []
    for query in QUERIES:
        context = dict(**scope, observations=(obs,), call_id="local-review-" + query["target_label"],
                       step_id=None)
        result = inspect.handler(query, CallContext(**context, skill=inspect.name))
        if result["data"]["status"] == "ready":
            result = bind.handler(query, CallContext(**context, skill=bind.name))
            validate_binding(result, dict(context, args=query), dict(context, selections=[]))
        rows.append(result["data"])
    return rows


def check_native_preview(obs, review, preview):
    """Check the pure request builder. Do not infer deployment from a repo-relative path."""
    from agent_v1.tools import CallContext
    try:
        from agent_v1.workstation import _request
    except ModuleNotFoundError as exc:
        if exc.name != "agent_v1.workstation":
            raise
        return False  # Legacy c9da1a4 has only the local projection.

    _require(not review["missing"] and review["selection"] is not None
             and review["observation_id"] == obs["observation_id"]
             and _matches(obs["data"], evidence_ref=review["evidence_ref"],
                          source_id=review["source_id"], scene_version=review["scene_version"]),
             "unrelated_shelf_review")
    # No action exists. Keep its identifiers unset and retain only a comparison flag.
    data = obs["data"]
    ctx = CallContext(run_id=data["run_id"], task_id=data["task_id"], step_id=None,
                      call_id=None, skill="shelve_bowl", observations=(obs,),
                      scene_version=obs["scene_version"])
    args = dict(bowl_id=review["bound"]["bowl"], rack_id=review["bound"]["rack"], layer=2)
    native = _request(args, ctx)
    expected = preview["vla_start_preview"]
    commands = {k: expected[k] for k in ("task", "step", "argv", "stop_argv")}
    if "selected_argv" in native:
        path = "skills/start.sh"
        selection = preview["selection_request"]
        commands.update(argv=["bash", path, expected["task"], str(expected["step"])],
                        stop_argv=["bash", path, expected["task"], "stop"],
                        selected_argv=["bash", path, "--selected"],
                        selection={k: selection[k] for k in ("method", "path", "body")})
    _require(_matches(native, skill=ctx.skill, args=args, observation_id=obs["observation_id"],
                      scene_version=ctx.scene_version, **commands),
             "native_workstation_preview_mismatch")
    preview["launcher_comparison"] = dict(native_script=commands["argv"][1],
                                          inventory_script=expected["argv"][1],
                                          same_path=commands["argv"][1] == expected["argv"][1],
                                          deployment_verified=False)
    return True


def review_run(events, receipt, jpeg, catalog, field, *, direct_capture=False, folder=None):
    """Project the specified pink-bowl scenario, never infer the instruction from pixels."""
    obs = first_observation(events)
    data = obs["data"]
    if data.get("inventory_scope") == "appearance_only":
        _require(all(row.get("noun") == "appearance_region" for row in data["objects"].values()),
                 "appearance_is_not_semantic_evidence")
    if direct_capture:
        frame = validate_saved_capture(folder, receipt, jpeg, data=data)
    else:
        frame = match_frame(data, receipt, jpeg)
    obs["data"] = data = dict(data, objects=_frame_objects(data, data))
    review = review_shelf(data, _local_bindings(obs), catalog)
    preview = shelf_preview(review["selection"], field) if review["selection"] else None
    if preview:
        preview["native_workstation_checked"] = check_native_preview(obs, review, preview)
    status = "preview_only" if preview else "needs_observation"
    if "skill_catalog" in review["missing"]:
        status = "blocked"
    return dict(mode="local_review", status=status,
                run_id=data["run_id"], task_id=data["task_id"], observation_call_id=obs["after_call"],
                frame=frame, local_binding_review=review, preview=preview, actual_host_request=False,
                sent=False, execution_authorized=False, physical_result_verified=False)
