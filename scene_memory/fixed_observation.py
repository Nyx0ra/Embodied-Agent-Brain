"""Original DexHand observations for one stationary grasp, place and handback.

prepare_view only reads saved files. capture_view requires an explicit,
already configured FieldCamera. Neither function approaches a controller.
Workstation receipt times establish ordering, not physical exposure times.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep, time_ns
from types import SimpleNamespace

from core.structured_output import strict_json

from .action_evidence import _id
from .dexhand_camera import _images, capture_dexhand_frame, dexhand_pair_advanced
from .field_cup_return import _read
from .station_frame import normalize_initial_coral_frame
from .topagent_effect import _external
from .topagent_readonly import _capture_result, _check_capture_scope, validate_saved_capture
from .v6_log import _matches, _require, digest


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_CHECKS = ("lifted", "same_object", "moved_on_same_table", "on_target", "stable", "hand_clear")


def _utc(header):
    received = header["meta"].get("host_received_utc")
    _require(_id(received), "missing_host_received_utc")
    stamp = datetime.fromisoformat(received.replace("Z", "+00:00"))
    _require(stamp.tzinfo is not None and not stamp.utcoffset(), "invalid_host_received_utc")
    return (stamp - _EPOCH) // datetime.resolution * 1000


def _advance(first, last):
    _require(dexhand_pair_advanced(first, last) and 0 < _utc(first) < _utc(last),
             "frame_not_advancing")
    for key in ("intrinsics", "depth_units_m_per_count"):
        _require(first["meta"].get(key) == last["meta"].get(key), "camera_profile_changed")


def _check_window(capture, previous, after_ns):
    base, current = capture["baseline_dexhand"], capture["dexhand"]
    _advance(base, current)
    if after_ns is not None:
        _require(after_ns < _utc(base), "cached_view_before_receipt")
    if previous is not None:
        old = previous["capture"]
        _advance(old["dexhand"], base)
        depth = old["dexhand"]["meta"]["depth"]
        _require(old.get("map_version") == capture.get("map_version") and all(
            depth[key] < current["meta"]["depth"][key] for key in ("frame_number", "timestamp_ms")),
            "unchanged_depth_or_map")
        _require(capture["sha256"] not in previous["images"], "reused_image")


def _context(run_id, task_id, observation_call_id, scene_version, after_call_id,
             previous, after_ns):
    _require(all(_id(s) for s in (run_id, task_id, observation_call_id))
             and type(scene_version) is int and 1 <= scene_version <= 3
             and (after_ns is None or type(after_ns) is int and after_ns > 0),
             "invalid_fixed_view_scope")
    if scene_version == 1:
        _require(previous is None and after_call_id is None, "unexpected_prior_action")
    else:
        _require(isinstance(previous, dict) and _id(after_call_id) and after_ns is not None
                 and type(previous.get("received_ns")) is int and previous["received_ns"] < after_ns
                 and isinstance(previous.get("calls"), tuple) and len(previous["calls"]) == 2 * scene_version - 3
                 and isinstance(previous.get("images"), tuple) and len(previous["images"]) == scene_version - 1
                 and _matches(previous.get("capture"), run_id=run_id, task_id=task_id)
                 and _matches(previous.get("observation"), scene_version=scene_version - 1)
                 and observation_call_id != after_call_id
                 and observation_call_id not in previous["calls"] and after_call_id not in previous["calls"],
                 "different_or_unsettled_prior_view")
    return dict(run_id=run_id, task_id=task_id, observation_call_id=observation_call_id)


def _view_id(task_id, scene_version, namespace):
    # Keep the original three local scene versions, including for old trials.
    # A host may make several moves with the same task_id in a single run.
    _require(namespace is None or _id(namespace), "invalid_fixed_view_namespace")
    prefix = f"{task_id}:{namespace}" if namespace else task_id
    return f"{prefix}:o{scene_version:04d}"


def prepare_view(folder, *, run_id, task_id, observation_call_id, scene_version,
                 after_call_id, previous=None, after_ns=None, namespace=None):
    """Validate a saved view and its immediate predecessor on the producer's clock.

    The three scene versions are 1 (before grasp), 2 (after the grasp reply),
    3 (after placement AND handback). after_ns is the caller's independent
    UTC lower bound, respectively grasp.completed_ns or returned.accepted_ns.
    No objects or hand state are inferred from the request.
    """
    scope = _context(run_id, task_id, observation_call_id, scene_version, after_call_id,
                     previous, after_ns)
    try:
        folder = Path(folder)
        _require(folder.is_dir() and not folder.is_symlink(), "invalid_fixed_view_directory")
        capture = strict_json(_read(folder, "capture.json"))
        jpeg = _read(folder, "color.jpg")
        _require(_external(capture) and _matches(capture, source_kind="dexhand", **scope)
                 and capture.get("after_call_id") == after_call_id
                 and "before_control_return" not in capture and "depth_file" in capture
                 and (folder / "camera.json").is_file(), "unlinked_fixed_capture")
        # Also checks the original sensor headers, hashes, sizes and depth path.
        paired = []
        validate_saved_capture(folder, capture, jpeg, on_depth=paired.append)
        depth, = paired
        _images(jpeg, depth)
        _check_window(capture, previous, after_ns)
        seen, calls = (), ()
        if previous is not None:
            seen, calls = previous["images"], previous["calls"] + (after_call_id,)
        data = dict(**scope, scene_version=scene_version, after_call_id=after_call_id,
                    synthetic=False, objects={})
        obs = _capture_result(data, capture, jpeg, None, None, None)["observations"][0]
        if previous:
            _require(previous.get("namespace") == namespace, "different_fixed_view_namespace")
        obs.update(after_call=observation_call_id, observation_id=_view_id(task_id, scene_version, namespace),
                   scene_version=scene_version, target_call_id=after_call_id)
        return dict(capture=capture, jpeg=jpeg, depth=depth, observation=obs, received_ns=_utc(capture["dexhand"]),
                    after_ns=after_ns, images=seen + (capture["sha256"],),
                    calls=calls + (observation_call_id,), **({"namespace": namespace} if namespace else {}))
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, RecursionError, TypeError) as error:
        raise ValueError("invalid_fixed_capture") from error


def capture_view(camera, folder, *, run_id, task_id, observation_call_id, scene_version,
                 after_call_id, previous=None, after_ns=None, namespace=None):
    """Collect at most one pair into a new viewN. Retain partials if interrupted.

    The caller owns consent and approval. Do not retry an uncertain observation
    or use these workstation times as calibrated exposure evidence.
    """
    scope = _context(run_id, task_id, observation_call_id, scene_version, after_call_id,
                     previous, after_ns)
    folder = Path(folder)
    _require(getattr(camera, "source", None) == "dexhand" and folder.parent == getattr(camera, "folder", None)
             and not folder.parent.is_symlink() and folder.name == f"view{scene_version}",
             "unexpected_fixed_view_destination")
    start = monotonic()
    if after_ns is not None:
        _require(after_ns <= time_ns(), "future_receipt")
        # Drain the 250 ms queue horizon before reading either header.
        sleep(.26)
    folder.mkdir(mode=0o700)
    target = dict(call_id=after_call_id) if after_call_id else None
    ctx = SimpleNamespace(run_id=run_id, task_id=task_id, call_id=observation_call_id, target=target)
    raw, jpeg = camera.capture(ctx, view=folder)
    received_by, latest = time_ns(), monotonic()
    with (folder / "color.jpg").open("xb") as stream:
        stream.write(jpeg)
    packet = dict(raw, **scope, after_call_id=after_call_id, map_version="local-view-" + run_id)
    for name, row in (("camera.json", raw), ("capture.json", packet)):
        with (folder / name).open("x", encoding="utf-8") as stream:
            json.dump(row, stream, ensure_ascii=False, allow_nan=False)
    view = prepare_view(folder, **scope, scene_version=scene_version, after_call_id=after_call_id,
                        previous=previous, after_ns=after_ns, namespace=namespace)
    _require(view["received_ns"] <= received_by and 0 <= latest - packet["dexhand"]["stamp"] <= .25
             and (after_ns is None or start < packet["baseline_dexhand"]["stamp"]),
             "fixed_view_clock_mismatch")
    return view


def _check_action(receipt, name, view, scope):
    obs = view["observation"]
    _require(_external(receipt) and _id(receipt.get("call_id")) and _id(receipt.get("invocation_ref"))
             and _matches(receipt, **scope, action=name, status="needs_independent_effect",
                          native_completed=True, call_link_verified=True, native_status="completed",
                          reply_source="g1config_agent", observation_id=obs["observation_id"],
                          scene_version=obs["scene_version"], image_sha256=view["capture"]["sha256"],
                          web_frame_id=view["capture"]["web_frame_id"])
             and type(receipt.get("completed_ns")) is int and view["received_ns"] < receipt["completed_ns"],
             "unlinked_" + name + "_receipt")


def _placement_scope(held, place):
    """Bind the optional interim photo to the original place, never to a new host observation."""
    data = held["observation"]["data"]
    scope = dict(run_id=data["run_id"], task_id=data["task_id"], hand=place["hand"])
    _check_action(place, "place", held, scope)
    _require(_matches(place, estimated_object=False, estimated_depth=False)
             and held["observation"]["scene_version"] == 2, "unconfirmed_placement")
    return dict(**scope, call_id=place["call_id"], invocation_ref=place["invocation_ref"],
                place_sha256=digest(place), before_control_return=True, physical_result_verified=False)


def capture_placement_photo(camera, *, held, place, check):
    """Optional one-shot evidence between the place reply and handback. Never consume view3."""
    scope = _placement_scope(held, place)
    _require(camera.source == "dexhand" and not camera.folder.is_symlink()
             and callable(check) and not Path(camera.address).is_symlink(), "invalid_placement_camera")
    folder = camera.folder / "placement-photo"
    folder.mkdir(mode=0o700)
    start = monotonic()
    _require(place["completed_ns"] <= time_ns(), "future_receipt")
    sleep(.26)  # Drain the same cache as capture_view, then recheck the active window.
    _require(check() is True, "placement_window_inactive")
    depth = []
    raw, jpeg = capture_dexhand_frame(camera.address, timeout=1, on_depth=depth.append)
    end, recorded_ns = monotonic(), time_ns()
    raw = dict(raw, depth_file="depth-001.png")
    png, = depth
    for name, value in (("color.jpg", jpeg), (raw["depth_file"], png)):
        with (folder / name).open("xb") as stream:
            stream.write(value)
    with (folder / "camera.json").open("x", encoding="utf-8") as stream:
        json.dump(raw, stream, ensure_ascii=False, allow_nan=False)
    _check_window(dict(raw, map_version=held["capture"]["map_version"]), held, place["completed_ns"])
    _require(start < raw["baseline_dexhand"]["stamp"] and 0 <= end - raw["dexhand"]["stamp"] <= .25
             and _utc(raw["dexhand"]) <= recorded_ns, "placement_photo_clock_mismatch")
    with (folder / "record.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(**scope, camera_sha256=digest(raw), recorded_ns=recorded_ns),
                  stream, ensure_ascii=False, allow_nan=False)


def review_placement_photo(folder, *, held, place, after, returned):
    """Read the extra pair independently. It cannot certify release, stability or handback."""
    try:
        _require(folder.is_dir() and not folder.is_symlink(), "invalid_placement_folder")
        record = strict_json(_read(folder, "record.json"))
        raw = strict_json(_read(folder, "camera.json"))
        jpeg = _read(folder, "color.jpg")
        scope = _placement_scope(held, place)
        _require(_external(record) and _matches(record, **scope, camera_sha256=digest(raw))
                 and _matches(raw, source_kind="dexhand", depth_file="depth-001.png")
                 and _external(raw), "foreign_placement_photo")
        depth = []
        validate_saved_capture(folder, raw, jpeg, on_depth=depth.append)
        _images(jpeg, depth[0])
        _check_window(dict(raw, map_version=held["capture"]["map_version"]), held, place["completed_ns"])
        _advance(raw["dexhand"], after["capture"]["baseline_dexhand"])
        received = _utc(raw["dexhand"])
        _require(type(record["recorded_ns"]) is int
                 and received <= record["recorded_ns"] < returned["end_ns"]
                 and raw["sha256"] != after["capture"]["sha256"], "placement_photo_order_unknown")
        return dict(**scope, status="supplement_only", image_sha256=raw["sha256"],
                    received_ns=received, exposure_verified=False, post_settled_verified=False)
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, RecursionError, TypeError, ValueError):
        return dict(status="unavailable", physical_result_verified=False)


def fixed_review_template(before, held, after, *, grasp, place, returned):
    """Link the three checked views and two original command reviews to a blank verdict."""
    data = before["observation"]["data"]
    scope = dict(run_id=data["run_id"], task_id=data["task_id"], hand=grasp["hand"])
    _require(scope["hand"] in ("left", "right"), "invalid_fixed_hand")
    _check_action(grasp, "grasp", before, scope)
    _check_action(place, "place", held, scope)
    _require(_matches(place, estimated_object=False, estimated_depth=False)
             and grasp["invocation_ref"] != place["invocation_ref"], "unconfirmed_placement")
    _require(_external(returned) and _matches(
        returned, **scope, status="returned", control_returned=True, call_id=place["call_id"],
        scene_version=place["scene_version"], action="place", source="operator_and_bridge")
        and _id(returned.get("state_ref")) and type(returned.get("accepted_ns")) is int
        and returned["accepted_ns"] >= place["completed_ns"], "control_return_unconfirmed")
    photos, calls, previous = [], [], None
    for n, (view, action, since) in enumerate(((before, None, None),
                                               (held, grasp["call_id"], grasp["completed_ns"]),
                                               (after, place["call_id"], returned["accepted_ns"])), 1):
        obs, cap = view["observation"], view["capture"]
        _require(view.get("namespace") == before.get("namespace")
                 and _matches(obs, subject="world", scene_version=n, target_call_id=action,
                          observation_id=_view_id(scope["task_id"], n, before.get("namespace")),
                          after_call=cap["observation_call_id"])
                 and _matches(cap, run_id=scope["run_id"], task_id=scope["task_id"], source_kind="dexhand")
                 and _external(cap) and "before_control_return" not in cap
                 and _matches(obs["data"], scene_version=n, after_call_id=action, synthetic=False,
                              exposure_verified=False, post_settled_verified=False)
                 and sha256(view["depth"]).hexdigest() == cap["depth_sha256"]
                 and view["received_ns"] == _utc(cap["dexhand"]), "foreign_fixed_view")
        _check_capture_scope(obs["data"], cap, normalize_initial_coral_frame(view["jpeg"], cap))
        _check_window(cap, previous, since)
        previous = view
        if action is not None:
            _require(view["after_ns"] == since, "incorrect_post_action_window")
            calls.append(action)
        calls.append(obs["after_call"])
        photos.append(cap["sha256"])
        _require(tuple(calls) == view["calls"] and tuple(photos) == view["images"],
                 "different_fixed_sequence")
    _require(len(set(calls)) == 5 and len(set(photos)) == 3, "reused_observation")
    return dict(**scope, source="independent_visual_review", image_sha256=photos,
                grasp_call_id=grasp["call_id"], place_call_id=place["call_id"],
                receipts_sha256=digest([grasp, place, returned]),
                reviewer=None, review_ref=None, recorded_ns=None, checks=dict.fromkeys(_CHECKS))


def review_fixed_outcome(before, held, after, *, grasp, place, returned, review=None):
    """Review independently observed effects, never approve another movement.

    review_ref identifies the independent record covering lift, release and a
    stable interval. Use null for checks not visible. The three RGB-D samples
    do not establish exposure after handback or sustained physical stability.
    """
    report = dict(status="blocked", sent=False, retry_allowed=False, execution_authorized=False,
                  allows_motion=False, physical_result_verified=False, exposure_verified=False,
                  post_settled_verified=False)
    try:
        template = fixed_review_template(before, held, after, grasp=grasp, place=place, returned=returned)
        report["review_template"] = template
        if review is None:
            return dict(report, status="needs_independent_review", reason="missing_visual_review")
        fixed = {k: v for k, v in template.items() if v is not None and k != "checks"}
        existing = [*after["images"], *after["calls"], returned["state_ref"]]
        for action in (grasp, place):
            existing.extend(action.get(k) for k in ("invocation_ref", "pixel_review_ref", "state_ref",
                                                    "holding_ref", "reply_sha256"))
        _require(_matches(review, **fixed) and set(review) == set(template)
                 and _id(review["reviewer"]) and _id(review["review_ref"])
                 and review["review_ref"] not in existing
                 and type(review["recorded_ns"]) is int and review["recorded_ns"] >= after["received_ns"]
                 and isinstance(review["checks"], dict) and set(review["checks"]) == set(_CHECKS)
                 and all(v is None or type(v) is bool for v in review["checks"].values()),
                 "invalid_visual_review")
        checks = review["checks"]
        status = ("manual_conflict" if False in checks.values() else
                  "manual_inconclusive" if None in checks.values() else "manual_consistent")
        return dict(report, status=status, checks=checks.copy(), review_ref=review["review_ref"],
                    reviewer=review["reviewer"], recorded_ns=review["recorded_ns"],
                    review_sha256=digest(review), reason="manual_review_only")
    except ValueError as exc:
        return dict(report, reason=str(exc))
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError):
        return dict(report, reason="invalid_fixed_evidence")
