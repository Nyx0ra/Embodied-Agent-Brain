"""Trace pre-isolation Tcl lifetime with the original _live and no display.

Run in a disposable interpreter only, from the reviewed e39c77d release.
The old widget interface is simulated. The Tcl interpreter is real. Collect
on the creating thread as a control, then test cross-thread GC separately.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import gc
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import sys
import threading
import tkinter as tk
from types import SimpleNamespace
import weakref

from PIL import Image, ImageTk
from scripts.field619 import fixed_probe as probe


def check(destination):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    assert sys.platform == "linux" and "DISPLAY" not in os.environ
    assert destination in ("owner", "other")
    inventory = json.loads(Path("installed.json").read_bytes())
    assert inventory["project"] == "e39c77d639666ad12caa82c4e25335b77fbac2be"
    path = Path(probe.__file__)
    assert path == Path.cwd() / "scripts/field619/fixed_probe.py"
    assert inventory["files"]["scripts/field619/fixed_probe.py"] == sha256(path.read_bytes()).hexdigest()

    def audit(event, args):
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn")) or (
                event == "open" and str(args[0]).startswith(("/dev/video", "/dev/ttyUSB", "/dev/ttyACM"))):
            raise RuntimeError("unexpected_io")

    sys.addaudithook(audit)
    jpg = BytesIO()
    Image.new("RGB", (640, 480), "black").save(jpg, "JPEG")
    refs, events = [], {}

    class Widget:
        def __init__(self, *args, **kwargs):
            pass

        def bind(self, key, handler):
            events[key] = handler

        def noop(self, *args, **kwargs):
            pass

        pack = coords = create_image = create_rectangle = itemconfigure = update_idletasks = noop

    class Window(tk.Tk):
        def __init__(self):
            super().__init__(useTk=False)
            refs.append(weakref.ref(self))

        title = protocol = resizable = bind = quit = Widget.noop

        def after(self, delay, fn, *args):
            self.tick = fn
            return "next"

        def after_cancel(self, timer):
            del self.tick

        def mainloop(self):
            from concurrent.futures import Future
            frame = Future()
            frame.set_result(({}, jpg.getvalue(), b"offline-depth"))
            self.tick(frame)
            for key, x, y in (("<ButtonPress-3>", 50, 50), ("<ButtonRelease-3>", 170, 170),
                              ("<ButtonPress-1>", 100, 100)):
                events[key](SimpleNamespace(x=x, y=y))

        def destroy(self):
            events.clear()

    def no_device(*args):
        raise AssertionError("unexpected_camera_call")

    probe._pair = no_device
    tk.Tk, tk.Canvas, tk.Label, ImageTk.PhotoImage = Window, Widget, Widget, Widget
    gc.disable()
    with ThreadPoolExecutor(max_workers=1) as pool:
        selected, click = pool.submit(probe._live).result()
        assert selected[1] == jpg.getvalue() and click["x"] == 100
        assert len(refs) == 1 and refs[0]() is not None
        print(json.dumps(dict(mode=destination, rendered=False, click_recovered=True,
                              window_retained_after_return=True)), flush=True)
        if destination == "owner":
            pool.submit(gc.collect).result()
        else:
            gc.collect()
        print(json.dumps(dict(collected=refs[0]() is None)), flush=True)


if __name__ == "__main__":
    check(sys.argv[1])
