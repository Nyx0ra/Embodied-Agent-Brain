"""Review the archived 619 external video. No inferred exposure, call or effect receipt."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from scene_memory.visual_change import _background
from scripts.replay_619_bowl_outcome import _timeline
from scripts.replay_619_prop_track import _decode


VIDEO_SHA = "7cc60759c5c1fef4c55067b1c63bd1ef7f0673af747fcec541450419684714de"
OVERVIEW = (0, 360, 456, 600, 840, 1050, 1140, 1260, 1302, 1368, 1440, 1568)
LIFT = (360, 408, 456, 504, 552, 576, 600, 648)
RELEASE = (1260, 1290, 1302, 1320, 1338, 1344, 1350, 1368, 1380, 1440, 1500, 1568)
TAIL = (1380, 1410, 1440, 1470, 1500, 1530, 1568)


def _sheet(path, frames, indices, times, columns, size, crop=None):
    w, h = size
    sheet = Image.new("RGB", (w * columns, (h + 26) * (len(indices) // columns)), "#152432")
    labels = ImageDraw.Draw(sheet)
    for k, index in enumerate(indices):
        tile = frames[index].crop(crop) if crop else frames[index]
        x, y = k % columns * w, k // columns * (h + 26)
        sheet.paste(tile.resize(size, Image.Resampling.LANCZOS), (x, y + 26))
        labels.text((x + 8, y + 6), f"frame {index:04d}     {float(times[index]):.3f} s", fill="white")
    sheet.save(path, quality=93, subsampling=0)


def review(video, ffmpeg_dir, out):
    original = video.read_bytes()
    if sha256(original).hexdigest() != VIDEO_SHA:
        raise ValueError("unexpected source video")
    out.mkdir(parents=True, exist_ok=True)
    received, dest = out / "received", out / "review"
    if received.exists() or dest.exists():
        raise FileExistsError("choose a new output destination")
    received.mkdir()
    dest.mkdir()
    source = received / video.name
    source.write_bytes(original)
    if sha256(source.read_bytes()).hexdigest() != VIDEO_SHA:
        raise ValueError("archive mismatch")
    ffmpeg, probe = (ffmpeg_dir / (name + ".exe") for name in ("ffmpeg", "ffprobe"))
    meta = json.loads(subprocess.check_output([
        probe, "-v", "error", "-protocol_whitelist", "file", "-show_entries",
        "format=duration,size:format_tags=creation_time:stream=codec_name,codec_type,width,height,"
        "duration,nb_frames,time_base:stream_side_data=rotation", "-of", "json", source], timeout=30))
    stream, pts = _timeline(probe, source)
    video_info, = (s for s in meta["streams"] if s["codec_type"] == "video")
    rotation, = video_info["side_data_list"]
    if (stream["width"], stream["height"], rotation["rotation"], len(pts)) != (1280, 720, -90, 1569):
        raise ValueError("unexpected presentation geometry or frame count")
    # FFmpeg applies the display matrix before producing RGB. Keep each zero-based
    # presentation index bound to its actual timestamp, including variable cadence.
    display = dict(stream, width=720, height=1280)
    times = [Fraction(stream["time_base"]) * p for p in pts]
    selected = set(OVERVIEW + LIFT + RELEASE + TAIL)
    frames, samples = {}, []
    for i, (stamp, rgb) in enumerate(_decode(ffmpeg, source, display, pts)):
        if i in selected:
            image = Image.fromarray(rgb)
            frames[i] = image
            path = dest / f"frame-{i:04d}.png"
            image.save(path)
            samples.append(dict(index=i, pts=stamp, presentation_s=float(times[i]), file=path.name,
                                rgb_sha256=sha256(rgb).hexdigest(), png_sha256=sha256(path.read_bytes()).hexdigest()))
    _sheet(dest / "overview.jpg", frames, OVERVIEW, times, 6, (243, 432))
    _sheet(dest / "lift.jpg", frames, LIFT, times, 4, (416, 260), (48, 190, 560, 510))
    _sheet(dest / "release.jpg", frames, RELEASE, times, 4, (380, 282), (186, 712, 566, 994))
    # Human-chosen conservative exclusion of the pink region for this clip only.
    # Check view comparability on unregistered decoded images, never classify the target.
    mask = [354, 785, 570, 1005]
    reference = np.asarray(frames[TAIL[0]].convert("L"), dtype=np.float32)
    comparison = [dict(index=i, **_background(reference, np.asarray(frames[i].convert("L"), dtype=np.float32),
                                              [mask])) for i in TAIL[1:]]
    report = dict(video_sha256=VIDEO_SHA, source_file=source.name, metadata=meta, displayed_wh=[720, 1280],
                  decoder=subprocess.check_output([ffmpeg, "-version"], timeout=10).decode().splitlines()[0],
                  time_base=stream["time_base"], pts_by_index=pts, samples=samples,
                  pages=dict(overview=OVERVIEW, lift=LIFT, release=RELEASE),
                  background=dict(reference_index=TAIL[0], mask_xyxy=mask, comparisons=comparison),
                  scope="External view only. Display timestamps do not establish exposure or control timing.",
                  action_call_id=None, camera_clock=None, control_release=None, independent_stop=None,
                  agent_placement_verdict="unknown")
    (dest / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "ffmpeg-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    result = review(**vars(parser.parse_args()))
    print(len(result["pts_by_index"]), len(result["samples"]), result["background"])
