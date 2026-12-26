"""One local, no-motion TopAgent observation. Imports only by default.

Only --once, an interactive confirmation and an explicit click can record a
choice. No controller, service startup, model, command runner or action tool.
The preview is transient. The one selected RGB-D pair is the one displayed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic, time_ns
from uuid import uuid4

from scene_memory.dexhand_camera import (CameraError, capture_dexhand_frame,
                                         dexhand_pair_advanced, parse_dexhand_info)
from scene_memory.field_camera import validate_dexhand_metadata
from scene_memory.fixed_bridge import begin_bridge, review_bridge_start
from scene_memory.fixed_observation import prepare_view
from scene_memory.fixed_pixel import fixed_selection, review_fixed_pixel
from scene_memory.fixed_trial import _check_clock, _load, _save, bridge_identity as _identity
from scene_memory.v6_log import _require
from scripts.field619.check_fixed import read_station
from scripts.field619.read_status import prepare_snapshot, workstation_clock_id


_CLOSED = dict(sent=False, actual_host_request=False, allows_motion=False,
               execution_authorized=False, physical_result_verified=False, retry_allowed=False)
_DEX = Path.home() / "robot/grasp"
_WINDOW = 20


def preflight():
    """Fail before opening a preview if the workstation evidence is incomplete."""
    sample = read_station()
    state = sample["dashboard"]
    missing = list(state.get("blockers", []))
    if not state.get("current") or state.get("status") != "observed":
        missing.append(state.get("reason") or "dashboard_not_clear")
    for k in ("body", "arms", "hands", "camera"):
        if state.get("signals", {}).get(k) != "online":
            missing.append(k + "_feedback_missing")
    if state.get("dexhand_service") != "online" or not sample["bridge_evidence"]:
        missing.append(sample["window"].get("reason") or "bridge_or_skill_unavailable")
    if any(state.get("channels", {}).get(k) != v for k, v in
           (("body", "shared"), ("arm", "exclusive"), ("nav", "not_observed"))):
        missing.append("channel_ownership_unconfirmed")
    return dict(_CLOSED, status="hold" if missing else "diagnostic_only",
                bridge_ref=None if missing else _identity(sample["window"]),
                blockers=missing, signals=state.get("signals"), channels=state.get("channels"))


def _pair(deadline):
    sock = _DEX / ".camera.sock"
    _require(sock.resolve() == sock and sock.is_socket(), "camera_socket_unavailable")
    depth = []
    remaining = deadline - monotonic()
    _require(remaining > 0, "preview_timeout")
    meta, jpeg = capture_dexhand_frame(sock, timeout=min(.5, remaining), on_depth=depth.append)
    validate_dexhand_metadata(meta)
    return dict(meta, depth_file="depth-001.png"), jpeg, depth[0]


def _guide(action):
    if action == "place":
        return ("Keep the same hand holding the container steadily. Right-drag a box around a clear area on the same table.\n"
                "Left-click inside to confirm the visible landing area is clear and usable. Esc cancels.",
                dict(fully_visible=True, clear_support=True))
    _require(action == "grasp", "unexpected_action")
    return ("Right-drag a guide around the whole cup/bowl. Left-click its surface to confirm.\n"
            "Confirm the live scene, hand and idle state at click. Esc cancels.",
            dict(fully_visible=True, single_empty_light_container=True, point_on_object=True))


def _live(action="grasp", *, title="619  |  Observation only  |  No motion", note=""):
    """Box is a movable guide. The left click confirms both box and point on THIS frame."""
    guide_text, flags = _guide(action)
    import tkinter as tk
    from PIL import Image, ImageTk

    window = tk.Tk()
    window.title(title)
    window.resizable(False, False)
    canvas = tk.Canvas(window, width=640, height=480, borderwidth=0, highlightthickness=0)
    canvas.pack()
    tk.Label(window, text="\n".join(filter(None, (note, guide_text))), wraplength=635).pack()
    layer = canvas.create_image(0, 0, anchor="nw")
    guide = canvas.create_rectangle(0, 0, 0, 0, outline="#1cffc0", width=2)
    deadline = monotonic() + _WINDOW
    display = None
    result = None
    error = None
    anchor = None
    box = None
    pool = ThreadPoolExecutor(max_workers=1)
    scheduled = None

    def tick(future=None):
        nonlocal display, scheduled
        scheduled = None
        if monotonic() >= deadline:
            raise ValueError("preview_timeout")
        if future is None:
            future = pool.submit(_pair, deadline)
        if not future.done():
            scheduled = window.after(6, tick, future)
            return
        pair = future.result()
        if display:
            dexhand_pair_advanced(display[0][0]["dexhand"], pair[0]["baseline_dexhand"])
        with Image.open(BytesIO(pair[1]), formats=["JPEG"]) as image:
            photo = ImageTk.PhotoImage(image, master=window)
        canvas.itemconfigure(layer, image=photo)
        canvas.update_idletasks()
        display = (pair, monotonic(), photo)
        scheduled = window.after(40, tick)

    def start(event):
        nonlocal anchor, box
        anchor, box = (event.x, event.y), None
        canvas.coords(guide, *anchor, *anchor)

    def resize(event):
        nonlocal box
        if anchor is not None:
            x, y = anchor
            box = [min(x, event.x), min(y, event.y), max(x, event.x), max(y, event.y)]
            canvas.coords(guide, *box)

    def choose(event):
        nonlocal result
        when = monotonic()
        if when >= deadline:
            raise ValueError("preview_timeout")
        if display and box:
            pair, shown, _ = display
            result = pair, dict(x=event.x, y=event.y, bbox_xyxy=list(box),
                                displayed_s=shown, clicked_s=when, clicked_ns=time_ns(), **flags)
            window.quit()

    def fail(kind, exc, trace):
        nonlocal error
        error = exc
        window.quit()

    window.report_callback_exception = fail
    window.bind("<Escape>", lambda event: window.quit())
    window.protocol("WM_DELETE_WINDOW", window.quit)
    canvas.bind("<ButtonPress-3>", start)
    canvas.bind("<B3-Motion>", resize)
    canvas.bind("<ButtonRelease-3>", resize)
    canvas.bind("<ButtonPress-1>", choose)
    try:
        scheduled = window.after(0, tick)
        window.mainloop()
    finally:
        # Never await or substitute the other frame an in-flight read might return.
        if scheduled is not None:
            window.after_cancel(scheduled)
        pool.shutdown(wait=False, cancel_futures=True)
        window.destroy()
    if error is not None:
        raise error
    _require(result is not None, "cancelled")
    return result


def _assertion(text):
    items = text.strip().split()
    _require(len(items) == 3 and re.fullmatch(r"[A-Za-z0-9_-]{1,24}", items[0])
             and items[1] in ("left", "right") and items[2] in ("cup", "bowl"),
             "operator_confirmation_missing")
    return dict(operator=items[0], hand=items[1], noun=items[2])


def _observe(ctx, folder, confirmed):
    """Sample the bridge and dashboard immediately at the click, before disk review."""
    _require(ctx.target is None, "unexpected_action")
    clock = workstation_clock_id()
    scope = dict(run_id=ctx.run_id, task_id=ctx.task_id, scene_version=1,
                 call_id="probe-" + uuid4().hex, action="grasp", hand=confirmed["hand"])
    with prepare_snapshot() as sample:
        (meta, jpeg, depth), click = _live()
        record = {}
        try:
            record["window"] = begin_bridge(_DEX, scope)
            record["snapshot"] = sample()
        except Exception as error:
            record["sample_error"] = type(error).__name__
    op = dict(scope, operator=confirmed["operator"], clock_id=clock, source="operator_visual_review",
              state_ref="click-" + uuid4().hex, observed_monotonic_s=click["clicked_s"],
              activity="idle", handoff="confirmed", sole_operator=True, standing_confirmed=True,
              hand_state="empty", workspace_clear=True)
    record.update(scope=scope, operator=op, click=click, observation_call_id=ctx.call_id,
                  bridge_ref=confirmed["bridge_ref"],
                  noun=confirmed["noun"], web_frame_id=meta["web_frame_id"], image_sha256=meta["sha256"],
                  depth_sha256=meta["depth_sha256"], **_CLOSED)
    record.update(now=monotonic(), recorded_ns=time_ns())
    _save(folder, "click.json", record)
    with (folder / "depth-001.png").open("xb") as output:
        output.write(depth)
    return meta, jpeg


def review(folder, host):
    """Recompute at original workstation times. No live state or actions in replay."""
    row = _load(folder, "click.json")
    original = host.review(folder)
    scope, op, click = row["scope"], row["operator"], row["click"]
    link = {k: original[k] for k in ("run_id", "task_id", "observation_call_id")}
    _require(original["host_link_verified"] and not original["sent"] and not original["actual_host_request"]
             and all(row.get(k) is False for k in _CLOSED)
             and scope["run_id"] == link["run_id"] and scope["task_id"] == link["task_id"]
             and row["observation_call_id"] == link["observation_call_id"]
             and scope["call_id"].startswith("probe-") and scope["action"] == "grasp",
             "unlinked_host_observation")
    view = prepare_view(folder, **link, scene_version=1, after_call_id=None)
    cap, now = view["capture"], row["now"]
    _require(view["observation"]["observation_id"] == original["observation_id"]
             and row["web_frame_id"] == cap["web_frame_id"] and row["image_sha256"] == cap["sha256"]
             and row["depth_sha256"] == cap["depth_sha256"], "different_selected_frame")
    _require(not row.get("sample_error"), "status_read_failed")
    _require("reason" not in row["window"], row["window"].get("reason"))
    _require(row["bridge_ref"] == _identity(row["window"]), "bridge_changed_during_preview")
    _require(cap["dexhand"]["stamp"] <= click["displayed_s"] <= click["clicked_s"]
             == op["observed_monotonic_s"] <= row["snapshot"]["started_s"]
             and view["received_ns"] <= click["clicked_ns"] <= row["window"].get("start_ns", 0)
             and row["recorded_ns"] - view["received_ns"] <= 250_000_000, "invalid_click_window")
    _check_clock(row, view["received_ns"])
    parse_dexhand_info(cap["dexhand"], now=now)
    request = dict(scope, observation_id=original["observation_id"], frame=cap["web_frame_id"],
                   x=click["x"], y=click["y"], method="auto")
    bridge = review_bridge_start(request, row["snapshot"], row["window"], op,
                                 now=now, clock_id=op["clock_id"])
    _require(bridge["status"] == "ready", bridge["reason"])
    mark = fixed_selection(view, request, op, noun=row["noun"], bbox_xyxy=click["bbox_xyxy"],
                           review_ref=link["observation_call_id"] + ":visual", fully_visible=click["fully_visible"],
                           single_empty_light_container=click["single_empty_light_container"],
                           point_on_object=click["point_on_object"])
    pixel = review_fixed_pixel(view, request, op, mark, now=now)
    _require(pixel["status"] == "preview", pixel["reason"])
    return dict(_CLOSED, **link, status="observation_checked", web_frame_id=request["frame"],
                selection=mark, frame_age_ms=round(1000 * (now - cap["dexhand"]["stamp"]), 2),
                click_to_sample_ms=round(1000 * (now - click["clicked_s"]), 2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--once", action="store_true", help="Authorized local live view and one click")
    mode.add_argument("--review", type=Path, metavar="FOLDER")
    args = parser.parse_args(argv)
    folder = None
    try:
        from agent_v1 import observe_only
        if args.review:
            report = dict(review(args.review, observe_only), replay=True)
        elif args.status:
            report = preflight()
        elif args.once:
            _require(sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("DISPLAY"),
                     "local_console_required")
            print("仅限已获授权的无动作观察，最多预览 20 秒。请确认本人是唯一操作人，已交接、站稳、空手、空闲、操作区域安全。"
                  "\n右键拖框包住唯一完整轻质空杯或碗，左键点物体表面即再次确认上述条件和当前框点。Esc 取消。")
            confirmed = _assertion(input("确认后输入本人代号、手侧和容器类型，如 operator-a right cup，回车取消 > "))
            report = preflight()
            if not report["blockers"]:
                confirmed["bridge_ref"] = report["bridge_ref"]
                os.umask(0o077)
                target = Path.cwd() / ("probe-" + uuid4().hex)
                _require(not os.path.lexists(target), "output_exists")
                folder = target
                print("记录目录", folder)
                observe_only.capture_once(folder, capture_with_context=lambda ctx: _observe(ctx, folder, confirmed))
                report = review(folder, observe_only)
        else:
            import tkinter
            from PIL import Image, ImageTk
            from inspect import signature
            Image.init()
            _require({"JPEG", "PNG"} <= Image.OPEN.keys() and tkinter.TkVersion >= 8.5
                     and ImageTk.PhotoImage and "capture_with_context" in signature(observe_only.capture_once).parameters,
                     "incompatible_host_or_viewer")
            report = dict(_CLOSED, status="imports_ok", camera_checked=False)
    except (Exception, KeyboardInterrupt) as error:
        reason = error.code if isinstance(error, CameraError) else type(error).__name__
        if isinstance(error, ValueError) and re.fullmatch("[a-z_]+", str(error)):
            reason = str(error)
        report = dict(_CLOSED, status="hold", reason=reason)
    if folder is not None and folder.is_dir() and not folder.is_symlink():
        _save(folder, "probe-result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "selection"}, ensure_ascii=False))
    return 2 if report["status"] == "hold" else 0


if __name__ == "__main__":
    raise SystemExit(main())
