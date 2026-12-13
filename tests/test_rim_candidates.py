"""Synthetic edge checks. No category labels or real camera required."""
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw
import pytest

from scene_memory.rim_candidates import rim_candidates


def encode(image, fmt="PNG"):
    data = BytesIO()
    image.save(data, format=fmt)
    return data.getvalue()


def canvas(size=(300, 220)):
    return Image.new("RGB", size, (25, 25, 25))


@pytest.mark.parametrize(("size", "center", "radii", "colour", "angle", "fmt"), [
    ((300, 220), (75, 70), (45, 27), (235, 235, 235), 0, "PNG"),
    ((300, 220), (210, 115), (58, 42), (60, 180, 220), .6, "JPEG"),
    ((1320, 960), (620, 720), (240, 130), (230, 200, 15), -.4, "PNG"),
    ((300, 220), (106, 100), (32, 19), (185, 150, 70), .2, "PNG"),
])
def test_original_pixel_coordinates_and_colour_independence(size, center, radii, colour, angle, fmt):
    y, x = np.indices(size[::-1])
    x, y = x - center[0], y - center[1]
    c, s = np.cos(angle), np.sin(angle)
    mask = ((x*c + y*s)/radii[0])**2 + ((y*c - x*s)/radii[1])**2 <= 1
    pixels = np.array(canvas(size))
    pixels[mask] = colour
    proposal, = rim_candidates(encode(Image.fromarray(pixels), fmt))
    y, x = np.nonzero(mask)
    expected = [x.min(), y.min(), x.max()+1, y.max()+1]
    assert np.allclose(proposal["bbox_xyxy"], expected, atol=6)
    assert set(proposal) == {"bbox_xyxy", "score"} and 0 < proposal["score"] <= 1
    assert all(type(v) is int for v in proposal["bbox_xyxy"])


@pytest.mark.parametrize("kind", ["flat", "tiny", "occlusion", "gap", "clipped", "rectangle", "low_contrast"])
def test_do_not_complete_an_interrupted_edge(kind):
    image = canvas()
    draw = ImageDraw.Draw(image)
    box = (65, 60, 225, 170)
    if kind == "tiny":
        image = canvas((1, 2))
    elif kind == "occlusion":
        draw.ellipse(box, fill="white")
        draw.rectangle((145, 40, 225, 185), fill="grey")
    elif kind == "gap":
        draw.arc(box, 30, 310, fill="white", width=4)
    elif kind == "clipped":
        draw.ellipse((-40, 60, 120, 170), fill="white")
    elif kind == "rectangle":
        draw.rectangle(box, fill="white")
    elif kind == "low_contrast":
        draw.ellipse(box, fill=(29, 29, 29))
    assert rim_candidates(encode(image)) == []


def test_similar_cup_rings_are_retained_and_threshold_duplicates_collapsed():
    image = canvas()
    draw = ImageDraw.Draw(image)
    for x in (20, 150):
        draw.ellipse((x, 60, x+100, 122), outline="white", width=3)
    matches = rim_candidates(encode(image))
    assert len(matches) == 2
    assert sorted(row["bbox_xyxy"][0] for row in matches) == pytest.approx([20, 150], abs=6)
    assert all(set(row) == {"bbox_xyxy", "score"} for row in matches)


def test_budget_and_reproducibility():
    image = canvas((600, 300))
    draw = ImageDraw.Draw(image)
    for x in range(20, 600, 120):
        for y in range(20, 300, 100):
            draw.ellipse((x, y, x+80, y+60), fill="white")
    data = encode(image)
    matches = rim_candidates(data)
    assert len(matches) == 8
    assert matches == sorted(matches, key=lambda p: (-p["score"], p["bbox_xyxy"]))
    assert json.loads(json.dumps(matches, allow_nan=False)) == rim_candidates(data)


@pytest.mark.parametrize("bad", [None, b"not an image", encode(canvas())[:-5], encode(canvas().convert("L"))])
def test_validate_only_original_rgb_bytes(bad):
    with pytest.raises(ValueError):
        rim_candidates(bad)
