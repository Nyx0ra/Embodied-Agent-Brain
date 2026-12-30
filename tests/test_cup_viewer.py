"""Replay the agent proposal UI with memory pipes and a mock Tk event loop."""
from concurrent.futures import Future
from hashlib import sha256
from io import BytesIO
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import PIL
import pytest

from scripts.field619 import fixed_display as display, fixed_viewer as viewer


def _candidate(x=43):
    return dict(decision="candidate", x=x, y=54, bbox_xyxy=[15, 20, 90, 85],
                method="private_host_method", record={"verified": False})


def _confirmed(**changes):
    event = dict(event="confirm_proposal", x=43, y=54, bbox_xyxy=[15, 20, 90, 85],
                 number=1, clicked_s=1.6, clicked_ns=100)
    return dict(event, **changes)


def test_agent_ui_never_reuses_last_point_after_a_pause(monkeypatch):
    tk = MagicMock()
    root, canvas, pad = tk.Tk.return_value, tk.Canvas.return_value, tk.Label.return_value
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    image = MagicMock()
    image.open.return_value.__enter__.return_value.size = (640, 480)
    monkeypatch.setattr(PIL, "Image", image, raising=False)
    monkeypatch.setattr(PIL, "ImageTk", MagicMock(), raising=False)
    events = []
    monkeypatch.setattr(display, "_emit", lambda **row: events.append(row))
    proposals = [_candidate(), dict(decision="pause"), _candidate(63)]
    stream = BytesIO(b"".join(viewer._packet(viewer._overlay(p)) + viewer._packet(b"jpeg")
                              for p in proposals))

    def run():
        canvas.bind.assert_not_called()
        frame = root.tk.createfilehandler.call_args.args[2]
        assert pad.bind.call_args.args[0] == "<ButtonPress-1>"
        press = pad.bind.call_args.args[1]
        frame()
        assert events[-1]["overlay"] == sha256(viewer._overlay(proposals[0])).hexdigest()
        press(SimpleNamespace(send_event=True))
        frame()
        assert canvas.itemconfigure.call_args_list[-2].kwargs == {"state": "hidden"}
        press(SimpleNamespace(send_event=False))
        root.quit.assert_not_called()
        frame()
        press(SimpleNamespace(send_event=False))
        root.quit.assert_called_once()

    root.mainloop.side_effect = run
    result = display._select(root, stream, dict(notice="", seconds=20, assisted=True))
    assert result["event"] == "confirm_proposal" and result["number"] == 3 and result["x"] == 63
    assert result["clicked_s"] >= events[-1]["displayed_s"]


def test_offer_and_host_snapshot_the_acknowledged_pair(monkeypatch):
    pair = ({"frame_id": 41}, b"jpeg", b"depth")
    propose = MagicMock(return_value=_candidate())
    stream = BytesIO()
    monkeypatch.setattr(viewer, "monotonic", lambda: 1.1)
    delivery = viewer._offer(lambda end: pair, 21., stream, None, propose)
    propose.assert_called_once_with(pair)
    propose.return_value["record"]["verified"] = True
    assert stream.getvalue() == viewer._packet(viewer._overlay(_candidate())) + viewer._packet(pair[1])
    assert b"private_host_method" not in stream.getvalue()
    pool, ready, pending = MagicMock(), Future(), Future()
    ready.set_result(delivery)
    pool.submit.side_effect = [ready, pending]
    shown = dict(event="shown", number=1, image=sha256(pair[1]).hexdigest(), displayed_s=1.4,
                 overlay=sha256(viewer._overlay(_candidate())).hexdigest())
    rows = iter([dict(event="opening"), dict(event="ready", started_s=1.4), shown, _confirmed()])
    monkeypatch.setattr(viewer, "_next", lambda p, d: next(rows))
    monkeypatch.setattr(viewer, "monotonic", lambda: 1.7)
    selected, click = viewer._exchange(MagicMock(), pool, None, 20, {}, 1., propose)
    assert selected is pair and not pending.done()
    assert click["agent_proposal"] == _candidate()
    assert click["displayed_s"] == 1.4 and click["clicked_s"] == 1.6 and click["clicked_ns"] == 100


@pytest.mark.parametrize("changes", [dict(event="pick"), dict(number=2), dict(x=55), dict(y=56),
                                     dict(bbox_xyxy=[10, 20, 60, 65]), dict(clicked_s=1.3)])
def test_host_rejects_click_substitution(changes):
    with pytest.raises(ValueError):
        viewer._picked(_confirmed(**changes), object(), 1.4, 1, 21., {}, _candidate())


@pytest.mark.parametrize("proposal", [None, dict(decision="pause")])
def test_no_agent_confirmation_in_manual_or_paused_mode(proposal):
    with pytest.raises(ValueError):
        viewer._picked(_confirmed(), object(), 1.4, 1, 21., {}, proposal)


@pytest.mark.parametrize("bad", [dict(x=True), dict(y=-1), dict(x=float("nan")), dict(decision="pick"),
                                 dict(image_sha256="wrong"), dict(depth_sha256="wrong"),
                                 dict(frame=90), dict(web_frame_id=87), dict(bbox_xyxy=[0, 0, 640, 480])])
def test_invalid_proposal_never_reaches_display(bad):
    stream = MagicMock()
    with pytest.raises(ValueError):
        viewer._offer(lambda end: ({}, b"raw", b"depth"), 21., stream, None,
                      lambda pair: dict(_candidate(), **bad))
    stream.write.assert_not_called()
