"""Evidence for field C, separate from operator approval and skill control.

The stock bridge removes its socket before release(). A separate camera may
survive that bridge. A new RGB-D pair corroborates ordering on the workstation
only. Exposure, standstill and the outcome still need independent evidence.
"""
from datetime import datetime
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
import re
import stat
import subprocess
import time

from .dexhand_camera import dexhand_pair_advanced


ZERO = "手臂 SDK 权重已降至 0。"
EXIT = "手臂控制桥已退出。"
ERRORS = ("未确认手臂 SDK 权重归零，请现场确认控制权。",
          "本体反馈中断或控制异常，停止发布。请现场确认控制权。")
SCOPE = ("run_id", "task_id", "call_id", "scene_version")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _same(record, **fields):
    return isinstance(record, dict) and all(k in record and type(record[k]) is type(v) and record[k] == v
                                            for k, v in fields.items())


def _scope(req):
    return {k: req[k] for k in SCOPE}


def _identity(path):
    info = path.lstat()
    _need(stat.S_ISSOCK(info.st_mode), "bridge_not_socket")
    return [info.st_dev, info.st_ino, info.st_ctime_ns]


def _owner(path):
    # The server socket is already open. Do not connect to it or read an
    # unrelated process's environment, terminal, arguments or output.
    rows = subprocess.check_output(["/usr/bin/ss", "-Hxlnp"], text=True, timeout=2).splitlines()
    ids = [int(pid) for row in rows if str(path) in row.split()
           for pid in re.findall(r"\bpid=(\d+),", row)]
    _need(len(ids) == 1, "bridge_owner_unknown")
    return ids[0]


def _log_id(info):
    _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "bridge_log_not_regular")
    return [info.st_dev, info.st_ino]


def begin_bridge(root, request, *, log_path=None):
    """Checkpoint only an existing, dedicated bridge stdout log, never a tty."""
    result = dict(_scope(request), source="bridge_stdout")
    socket, log = root / ".arm.sock", root / "logs" / "arm.log" if log_path is None else Path(log_path)
    try:
        identity = _identity(socket)
        result.update(bridge_id=identity)
        if not log.is_file() or log.is_symlink():
            return dict(result, reason="bridge_log_missing")
        pid = _owner(socket)
        info = log.lstat()
        stdout = Path("/proc") / str(pid) / "fd" / "1"
        _need(os.path.samestat(info, stdout.stat()), "bridge_stdout_not_logged")
        _need(identity == _identity(socket), "bridge_changed")
        result.update(pid=pid, log_id=_log_id(info), offset=info.st_size, start_ns=time.time_ns())
    except (OSError, subprocess.SubprocessError):
        result["reason"] = "bridge_source_unavailable"
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def bridge_lines(raw):
    """Only retain complete, allowlisted native lines. Drop unrelated output."""
    accepted = {x.encode(): x for x in (ZERO, EXIT, *ERRORS)}
    return [accepted[line.rstrip(b"\r")] for line in raw.split(b"\n")[:-1]
            if line.rstrip(b"\r") in accepted]


def finish_bridge(root, request, window, *, log_path=None, standby_only=False):
    """Sample after RETURNED. Missing provenance affects evidence only."""
    if not window:
        return dict(_scope(request), reason="bridge_checkpoint_missing")
    if window.get("reason"):
        return dict(window)
    out = dict(window)
    try:
        _need(_same(window, **_scope(request)), "bridge_request_mismatch")
        _need(not (root / ".arm.sock").exists(), "bridge_socket_present")
        try:
            (Path("/proc") / str(window["pid"])).stat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("bridge_process_present")
        log = root / "logs" / "arm.log" if log_path is None else Path(log_path)
        _need(not log.is_symlink(), "bridge_log_changed")
        with log.open("rb") as stream:
            info = os.fstat(stream.fileno())
            n = info.st_size - window["offset"]
            _need(window["log_id"] == _log_id(info) and 0 < n <= 1_000_000
                  and info.st_mtime_ns >= window["start_ns"], "bridge_log_changed")
            stream.seek(window["offset"])
            delta = stream.read(n + 1)
            _need(len(delta) == n, "bridge_log_changed")
        out.update(lines=bridge_lines(delta), end_ns=time.time_ns(), end_offset=info.st_size)
        if standby_only:
            _need(window.get("managed") is True and window.get("bridge_mode") == "standby"
                  and window.get("purpose") == "observe" and window["call_id"] == "check"
                  and delta == ("未启动控制发布。\n" + EXIT + "\n").encode(),
                  "bridge_publication_not_excluded")
            return dict(out, lines=["未启动控制发布。", EXIT], publication_started=False)
        _need(delta.endswith(b"\n") and not any(token.encode() in delta for token in
              (*ERRORS, "Traceback", "未启动控制发布", "动作中断", "控制异常")),
              "bridge_release_unconfirmed")
        _need(out["lines"] == [ZERO, EXIT], "bridge_release_unconfirmed")
    except OSError:
        out["reason"] = "bridge_log_unavailable"
    except ValueError as exc:
        out["reason"] = str(exc)
    return out


def _read(folder, name):
    path = folder / name
    _need(path.is_file() and not path.is_symlink(), "missing_" + name)
    return path.read_bytes()


def _depth(folder, meta):
    name = meta.get("depth_file")
    _need(isinstance(name, str) and re.fullmatch(r"depth-\d{3}\.png", name), "missing_depth")
    data = _read(folder, name)
    _need(len(data) == meta["dexhand"]["png"] and sha256(data).hexdigest() == meta["depth_sha256"],
          "invalid_paired_depth")


def review_web_results(responses):
    """Review archived /skills/execute responses only. Never infer C's call or bridge.

    The newer UI stores carry in memory. Its result's frame is the preview
    web number. It is not a device frame, proof of grasp or proof of release.
    """
    missing = ["action_call_link", "same_bridge_id", "control_return", "independent_post_view",
               "original_final_slot_plan"]
    report = dict(status="blocked", missing=missing, native_pair_completed=False,
                  control_returned=None, physical_result_verified=False)
    if not isinstance(responses, (list, tuple)) or len(responses) != 2:
        return dict(report, reason="expected_grasp_and_place")
    hand, last = None, 0
    for row, name in zip(responses, ("grasp", "place")):
        if not _same(row, action=name, finished=True, verified=False):
            return dict(report, reason="unexpected_web_result")
        if row.get("status") != "completed" or "error" in row:
            return dict(report, reason="web_" + name + "_not_completed")
        hand = hand or row.get("hand")
        if (hand not in ("left", "right") or row.get("hand") != hand
                or row.get("completed_hands") != [hand]):
            return dict(report, reason="web_hand_mismatch")
        if type(row.get("frame")) is not int or row["frame"] <= last:
            return dict(report, reason="web_frame_not_advanced")
        last = row["frame"]
    placement = responses[1]
    if any("holding_arms" in r for r in responses) and not (
            responses[0].get("holding_arms") is True and placement.get("holding_arms") is False):
        return dict(report, reason="web_carry_transition_unconfirmed")
    measured = _same(placement, estimated_object=False, estimated_depth=False)
    estimated = any(placement.get(k) is True for k in ("estimated_object", "estimated_depth"))
    if not measured:
        missing.append("measured_placement_geometry")
    return dict(report, native_pair_completed=True, hand=hand,
                placement_geometry="estimated" if estimated else "no_estimate_reported" if measured else "unknown",
                final_plan_verified=False,
                web_frames=[r["frame"] for r in responses], reason="unlinked_web_results")


def _vector(values, size):
    return (isinstance(values, list) and len(values) == size and all(
        type(v) in (float, int) and isfinite(v) for v in values))


def capture_place_plan(req, prepared):
    """Freeze the Dec 28 Actions.prepare result before perform mutates any state.

    The support point is in torso coordinates, before arm.mirror. Joint and
    finger waypoints are the selected plan, not measured execution feedback.
    """
    def vector(value, n):
        row = value.tolist() if hasattr(value, "tolist") else list(value)
        _need(_vector(row, n), "invalid_prepared_vector")
        return row

    _need(req.action == "place" and req.hand in ("left", "right")
          and type(req.frame) is int and req.frame > 0
          and type(req.x) is int and 0 <= req.x < 640
          and type(req.y) is int and 0 <= req.y < 480, "invalid_prepared_request")
    carry = prepared.carry
    _need(isinstance(carry.kind, str) and carry.kind and len(carry.rotation) == 3,
          "invalid_prepared_geometry")
    geometry = dict(kind=carry.kind, bottom=vector(carry.bottom, 3),
                    rotation=[vector(row, 3) for row in carry.rotation],
                    size=vector(carry.size, len(carry.size)))
    steps = [[name, vector(q, 7), vector(h, 6)] for name, q, h in prepared.steps]
    _need(steps and all(isinstance(step[0], str) and step[0] for step in steps), "invalid_prepared_steps")
    return dict(action="place", hand=req.hand, frame=req.frame, x=req.x, y=req.y,
                target_torso_m=vector(prepared.target, 3), steps=steps, carry=geometry)


def compatible_paths(pick, place):
    """Match classic DexHand's saved right-arm history, never physical success.

    control/place.py replaces the insertion by a transfer. During retreat
    follow(returning=True) pops the release and descent. A retained release
    marker can mean an interruption. session.py saves history even on error.
    """
    if not all(isinstance(p, list) and len(p) == 3 and isinstance(p[1], list) and p[1]
               and all(isinstance(r, list) and len(r) == 3 and isinstance(r[0], str)
                       and _vector(r[1], 7) and _vector(r[2], 6) for r in p[1]) for p in (pick, place)):
        return False
    carry = pick[2]
    if (not pick[0] or pick[0] != place[0] or place[2] is not None or not isinstance(carry, dict)
            or carry.get("kind") not in ("body", "rim", "side")
            or not _vector(carry.get("bottom"), 3) or not _vector(carry.get("size"), 3)
            or min(carry["size"]) <= 0 or not isinstance(carry.get("rotation"), list)
            or len(carry["rotation"]) != 3 or not all(_vector(r, 3) for r in carry["rotation"])):
        return False
    names = [r[0] for r in pick[1]]
    side = carry["kind"] == "side"
    insertion = "水平伸入" if side else "下降"
    if (names[0] != "起点" or insertion not in names or names.count("闭合右手") != 1
            or names.index("闭合右手") <= names.index(insertion)
            or names[-1] != ("水平撤回" if side else "提起")):
        return False
    cut = names.index(insertion)
    if place[1][:cut] != pick[1][:cut]:
        return False
    # Several measured waypoints may share the same label.
    transfer = [row[0] for row in place[1][cut:]]
    height = "放置对齐" if side else "放置抬高"
    return (len(transfer) >= 2 and transfer[0] == "持物起点"
            and transfer[-1] in ("放置平移", "放置转向")
            and all(label in (height, transfer[-1]) for label in transfer[1:])
            and height not in transfer[transfer.index(transfer[-1]):])


def _bridge_pair(scope, bridge, handoff, release, folder, read):
    _need(_same(bridge, **scope, source="bridge_stdout", lines=[ZERO, EXIT]) and "reason" not in bridge
          and type(bridge.get("pid")) is int and bridge["pid"] > 0
          and len(bridge["log_id"]) == 2 and 0 <= bridge["offset"] < bridge["end_offset"],
          "bridge_release_unconfirmed")
    identity = bridge["bridge_id"]
    _need(len(list(folder.glob("path-*.json"))) == 2, "missing_unique_grasp_place_paths")
    pick, place = read("path-01.json"), read("path-02.json")
    _need(isinstance(identity, list) and len(identity) == 3
          and all(type(i) is int and i >= 0 for i in identity)
          and all(isinstance(row, list) and len(row) == 3 and isinstance(row[0], list)
                  and all(type(n) is int for n in row[0]) and row[0] == identity for row in (pick, place)),
          "cup_bridge_identity_mismatch")
    _need(compatible_paths(pick, place), "cup_paths_incomplete")
    stamps = [handoff["started_ns"], bridge["start_ns"], read("stamp-01.json")["mtime_ns"],
              read("stamp-02.json")["mtime_ns"], bridge["end_ns"], release["time_ns"]]
    _need(all(type(n) is int and n > 0 for n in stamps) and stamps == sorted(set(stamps)),
          "cup_return_order_unknown")


def assess_return(folder, request, bridge, *, parse, resource_free, watcher_ok):
    """Save operator testimony regardless of gaps. An unknown handoff stays pending."""
    report = dict(call_id=request["call_id"], time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                  source="operator_and_local_resource_check", operator_return_confirmed=True,
                  settled_by_operator=True, control_returned=None, local_resources_free=resource_free)
    gaps = []
    if resource_free is not True:
        gaps.append("control_resources_busy")
    if watcher_ok is not True:
        gaps.append("path_watcher_error")
    if bridge.get("reason"):
        gaps.append(bridge["reason"])
    if len(list(folder.glob("path-*.json"))) != 2:
        gaps.append("missing_unique_grasp_place_paths")
    if not gaps:
        def read(name):
            return parse(_read(folder, name))

        try:
            handoff = read("handoff.json")
            _need(_same(handoff, **request, source="operator_assisted", controller_accepted=None),
                  "cup_request_mismatch")
            _bridge_pair(_scope(request), bridge, handoff, report, folder, read)
        except (KeyError, TypeError, IndexError, OSError, ValueError, OverflowError) as exc:
            known = ("cup_request_mismatch", "cup_bridge_identity_mismatch", "cup_return_order_unknown",
                     "bridge_release_unconfirmed", "cup_paths_incomplete")
            gaps.append(str(exc) if str(exc) in known else "invalid_cup_return_records")
    if gaps:
        return dict(report, reason=gaps[0], missing=gaps)
    return dict(report, control_returned=True)


def return_window(ctx, folder, receipt, *, parse, normalize):
    """Validate the C handoff, not a native controller acknowledgement."""
    def read(name):
        return parse(_read(folder, name))

    req, action = read("request.json"), ctx.target
    scope = _scope(req)
    _need(ctx.skill == "observe" and ctx.task_id == "02" and ctx.run_id == folder.name
          and _same(req, run_id=ctx.run_id, task_id=ctx.task_id, scene_version=ctx.scene_version,
                    mode="operator_web", skill="move_slot", protected="blue")
          and _same(req["args"], cup_id="white", src=0, dst=1)
          and _same(action, role="action", skill="move_slot", status="ok", step_id=req["step_id"],
                    call_id=req["call_id"], scene_version=ctx.scene_version, args=req["args"])
          and action["seq"] < action["settled_seq"] and action["return_fields"]["control_returned"] is True
          and ctx.call_id and ctx.call_id != action["call_id"]
          and all(o["after_call"] != ctx.call_id for o in ctx.observations),
          "unexpected_cup_observation")
    previous = ctx.observations[-1]
    prior = previous["data"]
    _need(_same(previous, subject="world", observation_id=req["observation_id"],
                scene_version=ctx.scene_version) and previous["seq"] < action["seq"]
          and _same(prior, run_id=ctx.run_id, task_id=ctx.task_id, synthetic=False,
                    source_kind="dexhand", image_sha256=req["image_sha256"],
                    frame_id=req["device_frame"], web_frame_id=req["last_frame"],
                    map_version="local-view-" + ctx.run_id), "cup_request_frame_mismatch")
    handoff, release, bridge = read("handoff.json"), read("release.json"), read("bridge-return.json")
    _need(_same(handoff, **req, source="operator_assisted", controller_accepted=None)
          and _same(receipt, **scope) and read("operator-return.json") == receipt
          and receipt["result"]["status"] == "ok"
          and _same(receipt["result"]["data"], control_returned=True, sent=True, assisted=True,
                    pick_record="path-01.json", place_record="path-02.json",
                    correlation="operator_and_unique_station_window", physical_result_verified=False)
          and _same(release, call_id=req["call_id"], source="operator_and_local_resource_check",
                    operator_return_confirmed=True, local_resources_free=True,
                    control_returned=True, settled_by_operator=True)
          and type(release.get("monotonic_ns")) is int and release["monotonic_ns"] > 0
          and "reason" not in release and not release.get("missing"), "cup_return_mismatch")
    _bridge_pair(scope, bridge, handoff, release, folder, read)
    interim = read("after-web.json")
    normalize(_read(folder, "after-web.jpg"), interim)
    _depth(folder, interim)
    _need(_same(interim, run_id=ctx.run_id, task_id=ctx.task_id, call_id=action["call_id"],
                source_kind="dexhand", before_control_return=True, serial=prior["source_id"],
                session=prior["camera_session"]) and interim["baseline_frame_id"] >= prior["frame_id"]
          and interim["baseline_web_frame_id"] >= prior["web_frame_id"]
          and interim["baseline_timestamp_ms"] >= prior["device_timestamp_ms"]
          and all(o["data"].get("image_sha256") != interim["sha256"] for o in ctx.observations),
          "cup_interim_frame_mismatch")
    return interim, release


def cup_post_observation(ctx, folder, receipt, *, parse, normalize, capture, result):
    """Invoke the independent camera callback once, only after all prerequisites."""
    interim, release = return_window(ctx, folder, receipt, parse=parse, normalize=normalize)
    # Exceed the provider's maximum 250 ms cache age. Still check both headers.
    time.sleep(.26)
    packet, jpeg = capture()
    normalize(jpeg, packet)
    _depth(folder / "returned" / "view3", packet)
    _need(_same(packet, run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=ctx.target["call_id"], source_kind="dexhand",
                map_version="local-view-" + ctx.run_id)
          and "before_control_return" not in packet and packet["sha256"] != interim["sha256"]
          and all(o["data"].get("image_sha256") != packet["sha256"] for o in ctx.observations)
          and dexhand_pair_advanced(interim["dexhand"], packet["baseline_dexhand"]),
          "cup_post_frame_not_new")
    last_utc = release["time_ns"] / 1e9
    for header in (packet["baseline_dexhand"], packet["dexhand"]):
        utc = header["meta"].get("host_received_utc")
        current = datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp() if utc else None
        _need(current and last_utc < current <= time.time()
              and release["monotonic_ns"] / 1e9 < header["stamp"] <= time.monotonic(),
              "cup_post_frame_time_unverified")
        last_utc = current
    data = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=ctx.target["call_id"], scene_version=ctx.scene_version + 1,
                before_control_return=False, source_kind="dexhand", synthetic=False, objects={},
                physical_result_verified=False, independent_review_required=True)
    return result(data, packet, jpeg, None)
