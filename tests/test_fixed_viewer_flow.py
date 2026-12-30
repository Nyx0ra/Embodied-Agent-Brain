"""Offline checks for the one-shot prompt and the bounded first-frame clock."""
from concurrent.futures import Future
from hashlib import sha256
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import PIL
import pytest

from scripts.field619 import fixed_display as display, fixed_viewer as viewer


def test_only_display_environment_reaches_the_child(monkeypatch):
    shown = {"DISPLAY": ":fake", "PATH": "/offline", "XAUTHORITY": "/offline/graphics"}
    launch = MagicMock()
    monkeypatch.setattr(viewer, "os", SimpleNamespace(environ=dict(
        shown, G1_STATE_SOCKET="/offline/controller", PYTHONPATH="/offline/host")))
    monkeypatch.setattr(viewer, "subprocess", SimpleNamespace(Popen=launch, PIPE=-1))
    viewer._viewer()
    assert launch.call_args.kwargs["env"] == shown


@pytest.mark.parametrize("fault", [None, "too_short", "stale", "foreign", "duplicate", "exit", "cancel"])
def test_decision_bound_to_one_process_and_full_scope(monkeypatch, fault):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.returncode = 6 if fault == "exit" else 0
    previous = None

    def communicate(request):
        nonlocal previous
        cfg = json.loads(request)
        assert cfg["ref"] == "window-0123" and cfg["stage"] == "review"
        assert cfg["notice"] == "No actions" and cfg["mode"] == "confirm"
        scope = sha256(request).hexdigest()
        assert previous != scope
        decision = dict(event="confirmed", down=11., up=11.7, scope=scope)
        if fault == "too_short":
            decision["up"] = 11.1
        if fault == "stale":
            decision["down"] = 9.5
        if fault == "foreign":
            decision["scope"] = previous or sha256(request + b"x").hexdigest()
        if fault == "cancel":
            decision = dict(event="cancelled")
        previous = scope
        return (json.dumps(decision) + "\n").encode() * (2 if fault == "duplicate" else 1), None

    proc.communicate.side_effect = communicate
    monkeypatch.setattr(viewer, "_viewer", lambda: proc)
    monkeypatch.setattr(viewer, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(viewer, "monotonic", iter([10., 12., 10., 12.]).__next__)
    step = dict(stage="review", ref="window-0123", notice="No actions")
    if fault:
        with pytest.raises(ValueError):
            viewer.confirm_step(**step)
    else:
        assert viewer.confirm_step(**step) and viewer.confirm_step(**step)
    with pytest.raises(ValueError, match="invalid_confirmation_scope"):
        viewer.confirm_step(**dict(step, ref="old\nnew"))


@pytest.mark.parametrize("fault", [None, "leave", "focus", "keyboard", "early_release", "not_foreground"])
def test_only_deliberate_local_hold_selects_the_step(monkeypatch, fault):
    tk = MagicMock()
    root, pad = tk.Tk.return_value, tk.Label.return_value
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    root.focus_displayof.return_value = None if fault == "not_foreground" else pad
    pad.winfo_toplevel.return_value = root
    pad.winfo_width.return_value = pad.winfo_height.return_value = 30
    now = 1.
    monkeypatch.setattr(display, "monotonic", lambda: now)

    def run():
        nonlocal now
        handlers = dict(c.args for c in pad.bind.call_args_list + root.bind.call_args_list)
        event = SimpleNamespace(send_event=False, x=1, y=2)
        assert "<Return>" not in handlers
        if fault == "keyboard":
            return
        if fault != "early_release":
            handlers["<ButtonPress-1>"](event)
        if fault == "leave":
            handlers["<Leave>"](event)
        if fault == "focus":
            handlers["<FocusOut>"](event)
        now = 2.
        handlers["<ButtonRelease-1>"](event)

    root.mainloop.side_effect = run
    cfg = dict(stage="review", ref="window-0123", notice="Review now", hold_ms=600)
    result = display._confirm(root, cfg, "scope")
    if fault:
        assert result == dict(event="cancelled")
    else:
        assert result == dict(event="confirmed", scope="scope", down=1., up=2.)


def test_clock_starts_with_rendered_first_frame_and_does_not_reset(monkeypatch):
    tk = MagicMock()
    root, canvas = tk.Tk.return_value, tk.Canvas.return_value
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    image = MagicMock()
    image.open.return_value.__enter__.return_value.size = (640, 480)
    monkeypatch.setattr(PIL, "Image", image, raising=False)
    monkeypatch.setattr(PIL, "ImageTk", MagicMock(), raising=False)
    now = 1.
    events = []
    monkeypatch.setattr(display, "monotonic", lambda: now)
    monkeypatch.setattr(display, "_emit", lambda **row: events.append(row))
    stream = BytesIO(viewer._packet(b"one") + viewer._packet(b"two"))

    def run():
        nonlocal now
        assert events == [dict(event="opening")]
        frame = root.tk.createfilehandler.call_args.args[2]
        now = 8.
        frame()
        assert events[1] == dict(event="ready", started_s=8.)
        now = 18.
        frame()
        assert [e["event"] for e in events] == ["opening", "ready", "shown", "shown"]
        key = dict(c.args for c in canvas.bind.call_args_list)
        p = SimpleNamespace(x=40, y=40)
        key["<ButtonPress-1>"](p)
        root.quit.assert_not_called()
        key["<ButtonPress-3>"](SimpleNamespace(x=1, y=1))
        key["<ButtonRelease-3>"](p)
        now = 28.
        key["<ButtonPress-1>"](p)

    root.mainloop.side_effect = run
    assert display._select(root, stream, dict(notice="", seconds=20)) == dict(event="preview_timeout")


def test_startup_cannot_steal_extra_interaction_time(monkeypatch):
    pool = MagicMock()
    pool.submit.return_value = Future()
    events = iter([dict(event="opening"), dict(event="ready", started_s=11.01)])
    ticks = iter([1.1, 11.1])
    monkeypatch.setattr(viewer, "_next", lambda p, d: next(events))
    monkeypatch.setattr(viewer, "monotonic", ticks.__next__)
    with pytest.raises(ValueError, match="invalid_viewer_start"):
        viewer._exchange(MagicMock(), pool, None, 20, {}, 1.)
    assert pool.submit.call_args.args[2] == 11.


def test_unmapped_viewer_cannot_request_a_frame(monkeypatch):
    pool = MagicMock()
    monkeypatch.setattr(viewer, "_next", lambda p, d: dict(event="ready", started_s=1.))
    with pytest.raises(ValueError, match="invalid_viewer_start"):
        viewer._exchange(MagicMock(), pool, None, 20, {}, 1.)
    pool.submit.assert_not_called()
