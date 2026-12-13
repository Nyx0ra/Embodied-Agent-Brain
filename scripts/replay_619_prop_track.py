"""Replay only the pinned handheld retry recording, without reading any annotations."""
import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scene_memory.bowl_tracking import BowlAppearance, PropTracker, prop_regions
from scripts.replay_619_bowl_outcome import VIDEO_SHA, _timeline
from scripts.replay_619_bowl_vision import PATCH, REFERENCE_ARCHIVE, REFERENCE_MEMBER


SAMPLES = (50, 52, 54, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66, 68, 70)


def _decode(ffmpeg, video, stream, pts):
    h, w = stream["height"], stream["width"]
    size = h * w * 3
    with TemporaryFile() as log, subprocess.Popen([
        ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-hwaccel", "none",
        "-protocol_whitelist", "file", "-threads", "1", "-copyts", "-i", video, "-map", "0:v:0",
        "-an", "-sn", "-dn", "-vf", "showinfo", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
        "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1",
    ], stderr=log, stdout=subprocess.PIPE) as proc:
        try:
            for stamp in pts:
                raw = proc.stdout.read(size)
                if len(raw) != size:
                    raise ValueError("truncated decode")
                yield stamp, np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            if proc.stdout.read(1) or proc.wait(timeout=30):
                raise ValueError("unexpected output length or decoder error")
            log.seek(0)
            metadata = log.read()
            entries = [(int(n), int(t)) for n, t in re.findall(rb"\bn:\s*(\d+)\s+pts:\s*(\d+)\s", metadata)]
            bases = re.findall(rb"config in time_base: (\d+/\d+)", metadata)
            if entries != list(enumerate(pts)) or bases != [stream["time_base"].encode()]:
                raise ValueError("decoded PTS and packet timeline differ")
        finally:
            if proc.poll() is None:
                proc.kill()


def replay(video, archive, ffmpeg_dir, out):
    if sha256(video.read_bytes()).hexdigest() != VIDEO_SHA:
        raise ValueError("wrong retry recording")
    if sha256(archive.read_bytes()).hexdigest() != REFERENCE_ARCHIVE:
        raise ValueError("wrong reference recording")
    with ZipFile(archive) as zf:
        profile = BowlAppearance.from_reference(zf.read(REFERENCE_MEMBER), PATCH)
    ffmpeg = ffmpeg_dir / "ffmpeg.exe"
    stream, pts = _timeline(ffmpeg_dir / "ffprobe.exe", video)
    base = Fraction(stream["time_base"])
    samples = {pts[bisect_left(pts, t / base)]: t for t in SAMPLES}
    tracker = PropTracker(VIDEO_SHA, base)
    rows = []
    for stamp, full in _decode(ffmpeg, video, stream, pts):
        rgb = np.ascontiguousarray(full[::2, ::2])
        boxes = prop_regions(rgb, profile)
        result = tracker.update(source=VIDEO_SHA, pts=stamp, rgb=rgb, boxes=boxes)
        row = dict(pts=stamp, **asdict(result), regions=boxes)
        if stamp in samples:
            # Same decoded exposure as the track. Original baseline uses full resolution.
            buf = BytesIO()
            Image.fromarray(full).save(buf, format="PNG")
            row.update(sample_s=samples[stamp], original=profile(buf.getvalue()),
                       raw_rgb_sha256=sha256(full).hexdigest())
        rows.append(row)
    report = dict(
        video_sha256=VIDEO_SHA, stream=stream, archive_sha256=REFERENCE_ARCHIVE,
        reference_member=REFERENCE_MEMBER, profile=asdict(profile), profile_id=profile.profile_id,
        algorithm_sha256=sha256(Path(__file__).resolve().parents[1].joinpath(
            "scene_memory/bowl_tracking.py").read_bytes()).hexdigest(),
        decoder=subprocess.check_output([ffmpeg, "-version"], timeout=10).decode().splitlines()[0],
        scope="single_handheld_camera_appearance_only", scale_to_original=2,
        counts=Counter(r["state"] for r in rows), track_lengths=Counter(r["track"] for r in rows if r["track"]),
        single_unique=sum(len(r["regions"]) == 1 for r in rows), frames=rows,
        physical_identity="unknown", release="unknown", stability="unknown", second_shelf="not_tested",
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "tracks.json").write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(report["counts"], report["track_lengths"], report["single_unique"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("video", "archive", "ffmpeg-dir", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    replay(**vars(parser.parse_args()))
