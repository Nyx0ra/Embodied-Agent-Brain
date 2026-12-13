"""Offline sensitivity check on the existing seven rack images. No rim tuning."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from scene_memory.rim_windows import select_rim_windows
from scene_memory.shelf_anchors import select_shelf_anchors
from scene_memory.shelf_motion import register_shelf
from scripts.replay_619_prop_track import _decode
from scripts.replay_619_moving_shelf import (
    ANCHORS, PNG_SHA, REGION, TAIL, TRACK_SHA, VIDEO_SHA, _checked, _measure, _visible_box,
)

MEASUREMENT_SHA = "d7488c3fe1f6c106046fe013d96c27f41230b281fc8091ef42d18c35da2c88d6"
TIPS = ("middle_lip_right_xy", "middle_lip_front_xy")


def _inputs(base):
    marks = json.loads(_checked(base.with_name(base.name + "_moving_holdout") / "measurements.json",
                                MEASUREMENT_SHA))
    track = json.loads(_checked(base.with_name(base.name + "_track") / "tracks.json", TRACK_SHA))
    if (marks["video_sha256"] != VIDEO_SHA or track["video_sha256"] != VIDEO_SHA
            or [m["index"] for m in marks["frames"]] != list(TAIL)
            or marks["frames"][0]["png_sha256"] != PNG_SHA):
        raise ValueError("wrong clip or reference")
    images, boxes = [], []
    for mark in marks["frames"]:
        i = mark["index"]
        row = track["frames"][i]
        box = _visible_box(row)
        if row["index"] != i or row["pts"] != mark["pts"] or box is None:
            raise ValueError("unmatched sample")
        raw = _checked(base / "review" / f"frame-{i:04d}.png", mark["png_sha256"])
        with Image.open(BytesIO(raw)) as im:
            images.append((np.array(im.convert("RGB")), np.array(im.convert("L"))))
        boxes.append(box)
    return images, boxes, marks["frames"]


def _score(images, boxes, marks, shift):
    rgb, ref = images[0]
    region = REGION
    pts = ANCHORS
    if shift is not None:
        region = [p+d for p, d in zip(REGION, shift*2)]
        selection = select_shelf_anchors(rgb, ref, region, excluded=[boxes[0]])
        pts = selection["anchors_xy"]
        if not pts:
            return dict(shift_xy=shift, reason=selection["reason"], registered=0)
    errors, missing = [], []
    for (_, current), box, mark in zip(images[1:], boxes[1:], marks[1:]):
        fit = register_shelf(ref, current, pts, region, excluded=[boxes[0]], current_excluded=[box])
        if fit is None:
            missing.append(mark["index"])
            continue
        for tip in TIPS:
            predicted = fit.factor*complex(*marks[0][tip]) + fit.offset
            errors.append(abs(predicted - complex(*mark[tip])))
    return dict(mode="manual" if shift is None else "auto", shift_xy=shift, anchors=len(pts),
                registered=len(errors)//2, missing=missing, errors_px=errors,
                median_px=median(errors) if errors else None, max_px=max(errors, default=None))


def _remove_one(base, ffmpeg_dir, ref, box):
    """Recompute the observed conflict and adjacent frames without each patch in turn."""
    video = base / "received/2611f9b1dec3e10872f115eea4addd70.mp4"
    _checked(video, VIDEO_SHA)
    track = json.loads(_checked(base.with_name(base.name + "_track") / "tracks.json", TRACK_SHA))
    stamps = [row["pts"] for row in track["frames"]]
    display = dict(track["stream"], width=720, height=1280)
    pts = select_shelf_anchors(*ref, REGION, excluded=[box])["anchors_xy"]
    windows = select_rim_windows(ref[0], REGION, box)
    if not pts or not windows["windows_xyxy"]:
        raise ValueError("missing clip reference selection")
    rows = []
    for i, (_, rgb) in enumerate(_decode(ffmpeg_dir / "ffmpeg.exe", video, display, stamps)):
        if i == TAIL[0] and not np.array_equal(ref[0], rgb):
            raise ValueError("decoded reference does not match")
        if 1410 <= i <= 1416:
            results = []
            for drop in [None, *range(len(pts))]:
                kept = [p for j, p in enumerate(pts) if j != drop]
                row = _measure(ref, rgb, track["frames"][i], box, selection=windows,
                               anchor_selection={"anchors_xy": kept})
                rim = row["rim"]
                results.append(dict(removed_number=None if drop is None else drop+1,
                                    reason=rim["reason"], disagreement_px=rim.get("disagreement_px")))
            rows.append(dict(index=i, pts=stamps[i], rgb_sha256=row["rgb_sha256"], results=results))
    return dict(anchors_xy=pts, frames=rows)


def check(base, ffmpeg_dir=None):
    inputs = _inputs(base)
    shifts = [None, (0, 0)] + [s for d in (5, 10) for s in ((-d, 0), (d, 0), (0, -d), (0, d))]
    report = dict(video_sha256=VIDEO_SHA, measurement_sha256=MEASUREMENT_SHA,
                  reference=TAIL[0], comparisons=TAIL[1:], points_in_order=TIPS,
                  runs=[_score(*inputs, shift) for shift in shifts])
    if ffmpeg_dir:
        report["remove_one"] = _remove_one(base, ffmpeg_dir, inputs[0][0], inputs[1][0])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ffmpeg-dir", type=Path, help="also check sensitivity on frames 1410-1416")
    print(json.dumps(check(**vars(parser.parse_args())), allow_nan=False, indent=2))
