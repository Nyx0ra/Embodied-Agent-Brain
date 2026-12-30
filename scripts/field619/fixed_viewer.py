"""Image delivery to a one-shot Tk process. Only the host retains RGB-D."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from time import monotonic, time_ns
from uuid import uuid4

from core.structured_output import strict_json
from scene_memory.dexhand_camera import dexhand_pair_advanced
from scene_memory.v6_log import _require


def _packet(raw):
    _require(0 < len(raw) <= 16_777_216, "invalid_viewer_frame")
    return len(raw).to_bytes(4, "big") + raw


def _request(**config):
    line = json.dumps(config, allow_nan=False).encode("ascii") + b"\n"
    _require(len(line) <= 8192, "oversize_viewer_request")
    return line


def _viewer():
    path = Path(__file__).with_name("fixed_display.py")
    _require(path.resolve(strict=True) == path and path.is_file(), "invalid_viewer_path")
    # No controller descriptors, user site modules, host imports or arguments.
    ui = ("DISPLAY", "XAUTHORITY", "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE")
    return subprocess.Popen([sys.executable, "-I", "-B", "-u", str(path)], cwd=path.parent,
                            env={key: os.environ[key] for key in ui if key in os.environ},
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True, bufsize=0)


def confirm_step(*, stage, ref, notice):
    """Single local decision. The station still owns authorization and the current phase."""
    _require(sys.platform == "linux", "linux_viewer_required")
    _require(all(type(s) is str and s.strip() and s.isprintable() and len(s) <= limit
                 for s, limit in ((stage, 80), (ref, 256)))
             and type(notice) is str and notice.strip() and notice.replace("\n", "").isprintable(),
             "invalid_confirmation_scope")
    request = _request(mode="confirm", title="619  |  " + stage, stage=stage, ref=ref,
                       notice=notice, nonce=uuid4().hex, hold_ms=600)
    begin = monotonic()
    with _viewer() as proc:
        output, _ = proc.communicate(request)
        _require(proc.returncode == 0 and 0 < len(output) <= 1024, "viewer_failed")
    reply = strict_json(output)
    _require(type(reply) is dict and set(reply) == {"event", "scope", "down", "up"}
             and reply["event"] == "confirmed" and reply["scope"] == sha256(request).hexdigest()
             and type(reply["down"]) is float and type(reply["up"]) is float
             and begin <= reply["down"] <= reply["up"] <= monotonic()
             and reply["up"] - reply["down"] >= .6, "operator_confirmation_required")
    return True


def review(raw, *, title, notice, options, sample=False, cancel=True):
    request = _request(mode="review", title=title, notice=notice, options=options,
                       sample=sample, cancel=cancel)
    with _viewer() as proc:
        output, _ = proc.communicate(request + _packet(raw))
        _require(proc.returncode == 0 and 0 < len(output) <= 1024, "viewer_failed")
    reply = strict_json(output)
    if not cancel and reply == {"event": "cancelled"}:
        return None  # Only the read-only stock preview can be dismissed this way.
    _require(type(reply) is dict and reply.get("choice") in dict(options)
             and reply == dict(event="review", image=sha256(raw).hexdigest(), choice=reply["choice"]),
             "operator_did_not_confirm_singleton")
    return reply["choice"]


def _next(proc, deadline):
    _require(select.select([proc.stdout], [], [], max(0, deadline - monotonic()))[0], "preview_timeout")
    line = proc.stdout.readline(1025)
    _require(len(line) <= 1024 and line.endswith(b"\n"), "viewer_failed")
    row = strict_json(line)
    _require(type(row) is dict, "invalid_viewer_message")
    if row in ({"event": "cancelled"}, {"event": "preview_timeout"}):
        raise ValueError(row["event"])
    return row


def _check_point(row):
    coords = row.get("bbox_xyxy")
    _require(type(coords) is list and len(coords) == 4
             and all(type(v) is int for v in [row.get("x"), row.get("y"), *coords])
             and 0 <= coords[0] <= row["x"] <= coords[2] < 640
             and 0 <= coords[1] <= row["y"] <= coords[3] < 480
             and coords[0] < coords[2] and coords[1] < coords[3], "invalid_viewer_click")


def _overlay(proposal):
    """Only draw coordinates cross the pipe, never depth or planning records."""
    _require(type(proposal) is dict and proposal.get("decision") in ("pause", "candidate"),
             "invalid_agent_proposal")
    if proposal["decision"] == "pause":
        return _request(decision="pause")
    _check_point(proposal)
    return _request(**{k: proposal[k] for k in ("decision", "x", "y", "bbox_xyxy")})


def _offer(pair_for, deadline, stream, previous, propose=None):
    # This camera worker never imports Tk. A completed read is not proof of display.
    try:
        pair = pair_for(deadline)
        if previous is not None:
            dexhand_pair_advanced(previous[0]["dexhand"], pair[0]["baseline_dexhand"])
        packet = _packet(pair[1])
        if propose is not None:
            # Snapshot before queueing another read. Some decoders reuse dicts.
            proposal = strict_json(json.dumps(propose(pair), allow_nan=False))
            packet = _packet(_overlay(proposal)) + packet
            if proposal["decision"] == "candidate":
                for key, raw in (("image_sha256", pair[1]), ("depth_sha256", pair[2])):
                    _require(key not in proposal or proposal[key] == sha256(raw).hexdigest(),
                             "proposal_frame_mismatch")
                for key in ("web_frame_id", "frame"):
                    if key in proposal:
                        frame = pair[0].get("web_frame_id")
                        _require(frame is not None and type(frame) is type(proposal[key])
                                 and frame == proposal[key], "proposal_frame_mismatch")
        data = memoryview(packet)
        start = monotonic()
        while data:
            written = stream.write(data)
            _require(written, "viewer_pipe_closed")
            data = data[written:]
        return (pair, start) if propose is None else (pair, start, proposal)
    except Exception:
        with suppress(OSError, ValueError):
            stream.close()
        raise


def _picked(row, current, shown, number, deadline, flags, proposal=None):
    _require(current is not None and type(row.get("number")) is int and row["number"] == number
             and set(row) == {"event", "number", "x", "y", "bbox_xyxy", "clicked_s", "clicked_ns"}
             and row["event"] == ("pick" if proposal is None else "confirm_proposal"),
             "unacknowledged_viewer_click")
    _check_point(row)
    if proposal is not None:
        _require(proposal["decision"] == "candidate"
                 and all(row[k] == proposal[k] for k in ("x", "y", "bbox_xyxy")),
                 "proposal_confirmation_mismatch")
    _require(type(row["clicked_s"]) is float and shown <= row["clicked_s"] <= monotonic()
             and row["clicked_s"] < deadline and type(row["clicked_ns"]) is int
             and 0 < row["clicked_ns"] <= time_ns(), "invalid_viewer_click_time")
    click = {k: row[k] for k in ("x", "y", "bbox_xyxy", "clicked_s", "clicked_ns")}
    _require(not (flags.keys() & {*click, "agent_proposal", "displayed_s"}), "invalid_viewer_flags")
    if proposal is not None:
        click["agent_proposal"] = proposal
    return current, dict(click, displayed_s=shown, **flags)


def _exchange(proc, pool, pair_for, seconds, flags, launched, propose=None):
    # Don't read a camera until the window is mapped. Only a rendered frame
    # starts the interactive budget. Refreshes never reset it.
    deadline = launched + 10
    _require(_next(proc, deadline) == {"event": "opening"} and monotonic() < deadline,
             "invalid_viewer_start")
    current = shown = proposal = None
    number = 0
    while True:
        pending = pool.submit(_offer, pair_for, deadline, proc.stdin, current, propose)
        try:
            if number == 0:
                ready = _next(proc, deadline)
                _require(set(ready) == {"event", "started_s"} and ready["event"] == "ready"
                         and type(ready["started_s"]) is float
                         and launched <= ready["started_s"] <= min(monotonic(), deadline),
                         "invalid_viewer_start")
                deadline = ready["started_s"] + seconds
            event = _next(proc, deadline + .25)
        except ValueError as exc:
            if str(exc) == "viewer_failed" and pending.done():
                pending.result()
            raise
        if event.get("event") != "shown":
            # Never wait for the pending read, even when it has a newer image.
            return _picked(event, current, shown, number, deadline, flags, proposal)
        delivery = pending.result(timeout=max(0, deadline - monotonic()))
        current, offered = delivery[:2]
        if propose is not None:
            proposal = delivery[2]
            _require(event.pop("overlay", None) == sha256(_overlay(proposal)).hexdigest(),
                     "viewer_overlay_mismatch")
        number += 1
        shown = event.get("displayed_s")
        _require(type(shown) is float and offered <= shown <= monotonic() and shown < deadline
                 and (shown == ready["started_s"] if number == 1 else shown > ready["started_s"])
                 and type(event.get("number")) is int and event == dict(event="shown", number=number,
                     image=sha256(current[1]).hexdigest(), displayed_s=shown), "viewer_frame_mismatch")


def select_pair(pair_for, *, seconds, title, notice, flags, propose=None):
    _require(sys.platform == "linux", "linux_viewer_required")
    request = _request(mode="select", seconds=seconds, title=title, notice=notice,
                       assisted=propose is not None)
    launched = monotonic()
    with _viewer() as proc:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            _require(proc.stdin.write(request) == len(request), "viewer_request_truncated")
            result = _exchange(proc, pool, pair_for, seconds, flags, launched, propose)
            # Reject a crash or a second answer, even after an apparently valid click.
            _require(proc.wait(timeout=1) == 0 and proc.stdout.read(1) == b"", "viewer_failed")
            return result
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if proc.poll() is None:
                # The only process we own here is this one-shot, display-only child.
                with suppress(ProcessLookupError):
                    proc.terminate()
