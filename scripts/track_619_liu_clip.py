"""Replay the unchanged November pink-prop profile on the pinned portrait clip."""
import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scene_memory.bowl_tracking import BowlAppearance, PropTracker, prop_regions
from scripts.replay_619_bowl_outcome import _timeline
from scripts.replay_619_bowl_vision import PATCH, REFERENCE_ARCHIVE, REFERENCE_MEMBER
from scripts.replay_619_prop_track import _decode


CLIP = "7cc60759c5c1fef4c55067b1c63bd1ef7f0673af747fcec541450419684714de"


def replay(video, archive, ffmpeg_dir, out):
    if sha256(video.read_bytes()).hexdigest() != CLIP or sha256(archive.read_bytes()).hexdigest() != REFERENCE_ARCHIVE:
        raise ValueError("wrong clip or November reference")
    with ZipFile(archive) as zf:
        profile = BowlAppearance.from_reference(zf.read(REFERENCE_MEMBER), PATCH)
    ffmpeg = ffmpeg_dir / "ffmpeg.exe"
    stream, pts = _timeline(ffmpeg_dir / "ffprobe.exe", video)
    # The original stream stores 1280 x 720 with a -90 degree display matrix.
    # A raw pipe has no dimensions. Check the same auto-rotated first frame
    # via a self-describing lossless decode, including its RGB bytes.
    png = subprocess.check_output([
        ffmpeg, "-nostdin", "-v", "error", "-hwaccel", "none", "-protocol_whitelist", "file",
        "-threads", "1", "-i", video, "-map", "0:v:0", "-frames:v", "1", "-an", "-sn", "-dn",
        "-pix_fmt", "rgb24", "-c:v", "png", "-threads", "1", "-f", "image2pipe", "pipe:1",
    ], timeout=30)
    with Image.open(BytesIO(png)) as image:
        if (stream["width"], stream["height"]) != (1280, 720) or image.size != (720, 1280):
            raise ValueError("expected auto-rotated portrait frames")
        first = image.convert("RGB").tobytes()
        display = dict(stream, width=image.width, height=image.height)
    base = Fraction(stream["time_base"])
    tracker = PropTracker(CLIP, base)
    rows = []
    for index, (stamp, full) in enumerate(_decode(ffmpeg, video, display, pts)):
        if index == 0 and full.tobytes() != first:
            raise ValueError("first raw frame differs from lossless decode")
        rgb = np.ascontiguousarray(full[::2, ::2])
        boxes = prop_regions(rgb, profile)
        seen = tracker.update(source=CLIP, pts=stamp, rgb=rgb, boxes=boxes)
        rows.append(dict(index=index, pts=stamp, seconds=float(stamp * base), regions=boxes, **asdict(seen)))
    report = dict(
        video_sha256=CLIP, stream=stream, archive_sha256=REFERENCE_ARCHIVE,
        reference_member=REFERENCE_MEMBER, profile=asdict(profile), profile_id=profile.profile_id,
        decoder=subprocess.check_output([ffmpeg, "-version"], timeout=10).decode().splitlines()[0],
        scope="single_camera_prop_appearance_only", scale_to_original=2,
        coordinates="half-open xyxy in 360x640, display 720x1280, zero-based presentation index",
        counts=Counter(r["state"] for r in rows), track_lengths=Counter(r["track"] for r in rows if r["track"]),
        with_box=sum(r["observed_box"] is not None for r in rows),
        single_unique=sum(len(r["regions"]) == 1 for r in rows),
        physical_identity="unknown", release="unknown", stability="unknown", second_shelf="not_tested",
        frames=rows,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "tracks.json").write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(report["counts"], report["track_lengths"], report["with_box"], report["single_unique"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("video", "archive", "ffmpeg-dir", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    replay(**vars(parser.parse_args()))
