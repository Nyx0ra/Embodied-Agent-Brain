"""Offline test of the deployed viewer using a private xvfb-run display.

Run from the root of a reviewed runtime with its own interpreter. This check
only drives widgets created in its own child. There is no live mode.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from scripts.field619 import fixed_probe as probe, fixed_run, fixed_viewer as viewer, stock_preview


# This shim is passed only to a short-lived diagnostic process. The production
# viewer has no flags, imports or events for automated choice.
_CHILD = r"""
import json, os, runpy, sys, tkinter as tk
from pathlib import Path
from threading import current_thread, main_thread
from time import monotonic
mode, path = sys.argv[1:]
assert current_thread() is main_thread()
assert Path(path).name == 'fixed_display.py' and sys.flags.isolated
assert os.environ['DISPLAY'].startswith(':') and '/xvfb-run.' in os.environ['XAUTHORITY']
def guard(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.exec', 'os.spawn')) or (
        event == 'open' and str(args[0]).startswith(('/dev/video','/dev/ttyUSB','/dev/ttyACM'))):
        raise RuntimeError('unexpected_viewer_io')
sys.addaudithook(guard)
ui = runpy.run_path(path)
main = ui['main']
globals_ = main.__globals__
previous = globals_['_emit']
def event(**row):
    previous(**row)
    if row['event'] == 'shown' and row['number'] == 2:
        root = tk._default_root
        canvas, = (w for w in root.winfo_children() if isinstance(w, tk.Canvas))
        def pick():
            if mode == 'cancel':
                root.focus_force()
                root.event_generate('<Escape>')
                return
            canvas.event_generate('<ButtonPress-3>', x=40, y=50)
            canvas.event_generate('<ButtonRelease-3>', x=220, y=210)
            canvas.event_generate('<ButtonPress-1>', x=100, y=130)
        root.after_idle(pick)
    if mode == 'abnormal_after_pick' and row['event'] == 'pick':
        os._exit(6)
globals_['_emit'] = event
loop = tk.Tk.mainloop
def start(root, *args):
    def press():
        items = [w for w in root.winfo_children() if isinstance(w, tk.Button)]
        for button in items:
            if button['text'] == mode:
                button.invoke()
                return
        raise RuntimeError('missing_button')
    if mode in ('bowl', 'cup', '关闭预览'):
        root.after(30, press)
    if mode in ('confirm', 'too_short'):
        def hold():
            pad, = (w for w in root.winfo_children() if isinstance(w, tk.Label) and '0.6' in w['text'])
            root.focus_force()
            def press_pad():
                pad.event_generate('<ButtonPress-1>', x=30, y=12)
                root.after(700 if mode == 'confirm' else 5,
                           lambda: pad.event_generate('<ButtonRelease-1>', x=30, y=12))
            root.after(30, press_pad)
        root.after(30, hold)
        root.after(1200, root.quit)
    return loop(root, *args)
tk.Tk.mainloop = start
main()
assert not any(k.startswith(('skills.', 'control.', 'scene_memory.')) for k in sys.modules)
"""


@contextmanager
def _own_widgets(mode):
    original = subprocess.Popen

    def child(argv, **kwargs):
        assert argv == [sys.executable, "-I", "-B", "-u", str(Path(viewer.__file__).with_name("fixed_display.py"))]
        assert kwargs["close_fds"] and "pass_fds" not in kwargs
        return original([*argv[:4], "-c", _CHILD, mode, argv[-1]], **kwargs)

    with patch.object(viewer, "subprocess", SimpleNamespace(Popen=child, PIPE=subprocess.PIPE)):
        yield


def _frame(number):
    data = BytesIO()
    Image.new("RGB", (640, 480), (20 * number, 110, 150)).save(data, format="JPEG")
    jpeg = data.getvalue()
    item = dict(number=number, stamp=float(number),
                meta=dict(serial_number="offline", stream_epoch=1,
                          color=dict(clock_domain="offline", frame_number=number, timestamp_ms=number),
                          depth=dict(clock_domain="offline", frame_number=number, timestamp_ms=number)))
    return dict(dexhand=item, baseline_dexhand=item, sha256=sha256(jpeg).hexdigest(),
                web_frame_id=number), jpeg, f"synthetic-depth-{number}".encode()


def _case(action, mode):
    frames = [_frame(i) for i in (1, 2)]
    cursor = iter(frames)
    done = threading.Event()

    def pair_for(deadline):
        frame = next(cursor, None)
        if frame is not None:
            return frame
        # The in-flight read must never hold up a click or replace its pair.
        if not done.wait(timeout=1):
            raise RuntimeError("waited_for_unshown_frame")
        return _frame(3)

    try:
        with _own_widgets(mode), patch.object(probe, "_pair", pair_for):
            try:
                pair, click = probe._live(action, title="619 OFFLINE | synthetic", note="No action")
                elapsed = (time.monotonic() - click["clicked_s"]) * 1000
            except ValueError as exc:
                assert mode in ("cancel", "abnormal_after_pick"), str(exc)
                assert str(exc) == ("cancelled" if mode == "cancel" else "viewer_failed"), str(exc)
                return dict(mode=mode, reason=str(exc))
            assert mode == "pick" and pair is frames[1] and click["bbox_xyxy"] == [40, 50, 220, 210]
            assert click["x"] == 100 and click["y"] == 130
            assert click["point_on_object" if action == "grasp" else "clear_support"]
            assert 0 < elapsed < 250
            return dict(action=action, frame=pair[0]["web_frame_id"], click_return_ms=round(elapsed, 3))
    finally:
        done.set()


def _run():
    auth = Path(os.environ["XAUTHORITY"])
    assert os.environ["DISPLAY"].startswith(":") and auth.is_file() and auth.parent.name.startswith("xvfb-run.")
    assert not any(module in sys.modules for module in ("tkinter", "_tkinter"))
    blocked = []

    def audit(event, args):
        if event.startswith("socket.") or (event == "open" and str(args[0]).startswith(
                ("/dev/video", "/dev/ttyUSB", "/dev/ttyACM"))):
            blocked.append(event)
            raise RuntimeError("unexpected_host_io")

    sys.addaudithook(audit)
    assert threading.current_thread() is not threading.main_thread()
    review_frame = _frame(1)[1]
    with _own_widgets("bowl"):
        for _ in range(2):
            assert fixed_run._confirm(review_frame, "bowl", "offline", physical_submission=True) == "bowl"
    with _own_widgets("cup"):
        try:
            fixed_run._confirm(review_frame, "bowl", "offline")
        except ValueError as exc:
            assert str(exc) == "operator_did_not_confirm_singleton"
        else:
            raise AssertionError("incorrect_kind_accepted")
    with _own_widgets("关闭预览"):
        stock_preview._show(SimpleNamespace(jpeg=review_frame, frame=1, kind="offline"))
    step = dict(stage="仅验证界面", ref="offline-example", notice="无设备、无服务、无操作")
    with _own_widgets("confirm"):
        assert viewer.confirm_step(**step) is True
    with _own_widgets("too_short"):
        try:
            viewer.confirm_step(**step)
        except ValueError as exc:
            assert str(exc) == "operator_confirmation_required"
        else:
            raise AssertionError("short_press_accepted")
    checks = [_case("grasp", "pick"), _case("place", "pick"), _case("grasp", "cancel"),
              _case("grasp", "abnormal_after_pick")]
    assert not blocked and not any(module in sys.modules for module in ("tkinter", "_tkinter"))
    return dict(status="synthetic_display_only", reviews=2, incorrect_kind_rejected=True,
                preview_closed=True, scoped_confirmation=True, short_press_rejected=True,
                checks=checks, host_tk=False, device_reads=0,
                model_requests=0, controller_connections=0, audit_blocks=blocked)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run)
        while not future.done():
            gc.collect()
            time.sleep(.025)
        print(json.dumps(future.result(), allow_nan=False))
