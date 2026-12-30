"""Synthetic controls for the fixed 02-A sample, without private photos."""
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from scene_memory.cup_sample import read_sample, sample_layout


def _layout(edge="right"):
    return dict(image_size=[640, 660], participant_edge=edge,
                corners_xy=[[120, 80], [520, 80], [520, 580], [120, 580]])


def _photo(*positions, body=True, logo=True, clutter=False, desk=True):
    photo = Image.new("RGB", (640, 660), (85, 65, 50))
    draw = ImageDraw.Draw(photo)
    if desk:
        draw.rectangle((120, 80, 520, 580), (223, 214, 200))
    if clutter:
        draw.rectangle((136, 318, 175, 340), (75, 58, 60))
    for x, y in positions:
        if body:
            draw.ellipse((x-30, y-18, x+30, y+1), (156, 140, 123))
            draw.rectangle((x-30, y-99, x+30, y-12), (228, 223, 212))
            draw.ellipse((x-30, y-24, x+30, y-3), (228, 223, 212))
            draw.ellipse((x-34, y-116, x+34, y-80), (231, 221, 193), "white", width=2)
        if logo:
            draw.ellipse((x-13, y-65, x+13, y-39), (28, 73, 132))
    data = BytesIO()
    photo.save(data, format="JPEG", quality=94)
    return data.getvalue()


@pytest.mark.parametrize("x,y,edge,side", [
    (270, 495, "right", "left"), (270, 225, "right", "right"),
    (389, 495, "left", "right"), (389, 225, "left", "left"),
])
def test_contact_axis_and_participant_direction(x, y, edge, side):
    jpeg = _photo((x, y))
    result = read_sample(jpeg, layout=_layout(edge))
    assert result["decision"] == "candidate", result
    assert result["side"] == side
    assert result["image_sha256"] == sha256(jpeg).hexdigest()
    assert result["contact_xy"] == pytest.approx((x, y), abs=4)
    assert result["bbox_xyxy"] == pytest.approx([x-34, y-116, x+35, y+2], abs=4)
    assert not result["sent"] and not result["allows_motion"] and not result["execution_authorized"]


@pytest.mark.parametrize("positions,kwargs,reason", [
    ([(310, 319)], {}, "sample_center_or_uncertain"),
    ([], {}, "sample_mark_missing"),
    ([(330, 490), (285, 230)], {}, "sample_mark_ambiguous"),
    ([(330, 490)], {"body": False}, "sample_cup_arc_missing"),
    ([(330, 490)], {"logo": False}, "sample_mark_missing"),
    ([(330, 490)], {"clutter": True}, "sample_table_clutter"),
    ([(330, 490)], {"desk": False}, "sample_edges_mismatch"),
    ([(320, 556)], {}, "sample_cup_near_edge"),
])
def test_pause_on_uncertain_photo(positions, kwargs, reason):
    result = read_sample(_photo(*positions, **kwargs), layout=_layout())
    assert result["decision"] == "pause" and result["reason"] == reason, result
    assert "side" not in result and not result["allows_motion"]


def test_reject_invalid_geometry_or_corrupted_jpeg():
    jpeg = _photo((300, 490))
    for layout in [None, sample_layout(), _layout("unknown"), dict(_layout(), side="left"),
                   dict(_layout(), corners_xy=[[1, 1]]*4),
                   dict(_layout(), corners_xy=[[float("nan"), 2]]*4),
                   dict(_layout(), corners_xy=_layout()["corners_xy"][::-1])]:
        assert read_sample(jpeg, layout=layout)["decision"] == "pause"
    for bad in (b"", jpeg[:-2], jpeg+b"extra"):
        assert read_sample(bad, layout=_layout())["decision"] == "pause"
