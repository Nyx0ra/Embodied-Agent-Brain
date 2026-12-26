"""Verify the display client using an in-memory stream, never the real camera."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.field619 import viewfinder


@pytest.fixture
def packet(monkeypatch, tmp_path):
    buf = BytesIO()
    Image.new("RGB", (640, 480), "green").save(buf, "JPEG")
    data = buf.getvalue()
    state = SimpleNamespace(row=dict(number=12, stamp=10., jpg=len(data), png=0, online=True),
                            data=data, requests=[])

    class LocalSocket:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def connect(self, path):
            assert path == str(tmp_path / ".camera.sock")

        def settimeout(self, seconds):
            assert 0 < seconds < 1

        def sendall(self, request):
            state.requests.append(request)

        def makefile(self, mode):
            assert mode == "rb"
            return BytesIO(json.dumps(state.row).encode() + b"\n" + state.data)

    monkeypatch.setattr(viewfinder, "ROOT", tmp_path)
    monkeypatch.setattr(Path, "is_socket", lambda p: p == tmp_path / ".camera.sock")
    monkeypatch.setattr(viewfinder, "monotonic", lambda: 10.1)
    monkeypatch.setattr(viewfinder, "socket", SimpleNamespace(
        AF_UNIX=1, SOCK_STREAM=2, socket=lambda family, kind: LocalSocket()))
    return state


def test_only_color_and_no_files(packet, tmp_path):
    number, stamp, image = viewfinder.read_jpeg()
    assert (number, stamp, image.size) == (12, 10., (640, 480))
    assert packet.requests == [b"jpeg\n"] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", [
    dict(online=False), dict(png=1), dict(number=True), dict(stamp=11),
    dict(stamp=9.5), dict(stamp=float("nan")), dict(jpg=5_000_000),
])
def test_never_present_invalid_frames(packet, change):
    packet.row.update(change)
    with pytest.raises(ValueError):
        viewfinder.read_jpeg()


def test_recover_after_interruption(packet):
    data = packet.data
    packet.data = data[:10]
    with pytest.raises(ValueError, match="incomplete"):
        viewfinder.read_jpeg()
    packet.data = data
    packet.row.update(number=13)
    assert viewfinder.read_jpeg()[0] == 13
