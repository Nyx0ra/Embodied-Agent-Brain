"""No controller, camera, OS display or subprocess required."""
from concurrent.futures import Future
from hashlib import sha256
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import PIL
import pytest

from scripts.field619 import fixed_probe as probe, fixed_display as display, fixed_viewer as viewer, fixed_run


@pytest.mark.parametrize("expired", [False, True])
def test_next_read_starts_immediately_but_only_displayed_pair_can_be_selected(monkeypatch, expired):
    tk = MagicMock()
    window, canvas = tk.Tk.return_value, tk.Canvas.return_value
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    image = MagicMock()
    image.open.return_value.__enter__.return_value.size = (640, 480)
    monkeypatch.setattr(PIL, "Image", image, raising=False)
    monkeypatch.setattr(PIL, "ImageTk", MagicMock(), raising=False)
    now = 10.
    monkeypatch.setattr(display, "monotonic", lambda: now)
    events = []
    monkeypatch.setattr(display, "_emit", lambda **row: events.append(row))
    stream = BytesIO(viewer._packet(b"jpeg1") + viewer._packet(b"jpeg2"))

    def loop():
        nonlocal now
        assert events == [dict(event="opening")]
        window.tk.createfilehandler.call_args.args[2]()
        canvas.itemconfigure.assert_called_once()
        assert events[-1] == dict(event="shown", number=1, displayed_s=10., image=sha256(b"jpeg1").hexdigest())
        handlers = {event: fn for event, fn in (c.args for c in canvas.bind.call_args_list)}
        handlers["<ButtonPress-3>"](SimpleNamespace(x=10, y=20))
        handlers["<ButtonRelease-3>"](SimpleNamespace(x=70, y=80))
        # The next image is in the pipe but Tk hasn't displayed it.
        now += probe._WINDOW if expired else .01
        handlers["<ButtonPress-1>"](SimpleNamespace(x=40, y=50))

    window.mainloop.side_effect = loop
    result = display._select(window, stream, dict(notice="", seconds=probe._WINDOW))
    if expired:
        assert result == {"event": "preview_timeout"}
    else:
        assert result["number"] == 1 and result["clicked_s"] == now
        assert result["bbox_xyxy"] == [10, 20, 70, 80]
    window.tk.deletefilehandler.assert_called_once_with(stream)
    assert display._image(stream) == b"jpeg2"


def test_offer_keeps_depth_private_and_checks_session(monkeypatch):
    metadata = dict(dexhand={"n": 1})
    pair = ({"baseline_dexhand": {"n": 2}}, b"jpeg", b"private-depth")
    calls = []
    monkeypatch.setattr(viewer, "dexhand_pair_advanced", lambda a,b: calls.append((a, b)))
    stream = BytesIO()
    assert viewer._offer(lambda end: pair, 20, stream, (metadata,))[0] is pair
    assert stream.getvalue() == viewer._packet(b"jpeg")
    assert calls == [({"n": 1}, {"n": 2})]


@pytest.mark.parametrize("bad", [None, "future", "image", "clock", "early", "box", "late", "intent", "shift"])
def test_frame_ack_required_and_never_await_next_read(monkeypatch, bad):
    pair = ({"frame_id": 1}, b"jpeg", b"depth")
    offer, pending = Future(), Future()
    offer.set_result((pair, 10.1))
    pool = MagicMock()
    pool.submit.side_effect = [offer, pending]
    shown = dict(event="shown", image=sha256(pair[1]).hexdigest(), number=1, displayed_s=10.2)
    pick = dict(event="pick", number=1, x=40, y=50, clicked_ns=123, clicked_s=10.3, bbox_xyxy=[10, 20, 70, 80])
    rows = [dict(event="opening"), dict(event="ready", started_s=10.2), shown, pick]
    if bad == "future":
        pick["number"] = 2
    if bad == "image":
        shown["image"] = sha256(b"other").hexdigest()
    if bad == "clock":
        shown["displayed_s"] = 10.09
    if bad == "early":
        rows.pop(2)
    if bad == "box":
        pick["x"] = 99
    if bad == "late":
        pick["clicked_s"] = 30.2
    if bad == "intent":
        pick["action"] = "place"
    if bad == "shift":
        rows[1]["started_s"] = 10.3
    now = 9.9

    def receive(proc, deadline):
        nonlocal now
        row = rows.pop(0)
        if row["event"] == "ready":
            now = 10.35
        elif row["event"] == "pick" and bad == "late":
            now = 30.3
        return row

    monkeypatch.setattr(viewer, "monotonic", lambda: now)
    monkeypatch.setattr(viewer, "_next", receive)
    args = (MagicMock(), pool, None, 20, probe._guide("grasp")[1], 9.)
    if bad:
        with pytest.raises(ValueError):
            viewer._exchange(*args)
        return
    selected, click = viewer._exchange(*args)
    assert selected is pair and click["clicked_s"] == 10.3 and click["displayed_s"] == 10.2
    assert click["point_on_object"] and "clear_support" not in click
    assert pool.submit.call_count == 2 and not pending.done()


@pytest.mark.parametrize("rc,tail", [(-6,b""), (0,b"{"), (0,b"")])
def test_abort_or_duplicate_after_pick_cannot_submit(monkeypatch, rc, tail):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.stdin.write.side_effect = len
    proc.wait.return_value = rc
    proc.stdout.read.return_value = tail
    monkeypatch.setattr(viewer, "_viewer", lambda: proc)
    monkeypatch.setattr(viewer, "sys", SimpleNamespace(platform="linux"))
    result = object()
    monkeypatch.setattr(viewer, "_exchange", lambda *args: result)
    if rc or tail:
        with pytest.raises(ValueError, match="viewer_failed"):
            probe._live()
    else:
        assert probe._live() is result


@pytest.mark.parametrize("choice,rc,raw", [
    ("bowl", 0, b"jpeg"), ("cup", 0, b"jpeg"), ("bowl", -6, b"jpeg"), ("bowl", 0, b"old")])
def test_review_checks_clean_exit_same_photo_and_kind(monkeypatch, choice, rc, raw):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.returncode = rc
    answer = dict(event="review", image=sha256(raw).hexdigest(), choice=choice)
    proc.communicate.return_value = (json.dumps(answer).encode(), None)
    monkeypatch.setattr(viewer, "_viewer", lambda: proc)
    if choice != "bowl" or rc or raw != b"jpeg":
        with pytest.raises(ValueError):
            fixed_run._confirm(b"jpeg", "bowl", "operator-a", physical_submission=True)
    else:
        assert fixed_run._confirm(b"jpeg", "bowl", "operator-a", physical_submission=True) == "bowl"
    request, packet = proc.communicate.call_args.args[0].split(b"\n", 1)
    assert "REAL" in json.loads(request)["title"] and packet == viewer._packet(b"jpeg")


def test_viewer_does_not_inherit_listener_or_start_station(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(viewer, "subprocess", SimpleNamespace(Popen=launch, PIPE=-1))
    viewer._viewer()
    args, kwargs = launch.call_args
    assert args[0][1:4] == ["-I", "-B", "-u"]
    assert args[0][-1].endswith("fixed_display.py") and len(args[0]) == 5
    assert kwargs["close_fds"] and "pass_fds" not in kwargs
    assert kwargs["stdin"] == kwargs["stdout"] == -1


@pytest.mark.parametrize("raw", [b"", b"\x00"*4, b"\x00\x00\x01\x00abc"])
def test_empty_or_incomplete_images_do_not_bind(raw):
    with pytest.raises(ValueError):
        display._image(BytesIO(raw))
