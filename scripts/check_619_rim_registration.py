"""Cross the two frozen shelf fits at the working-area centre on the same RGBs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scene_memory.rim_registration import _contrast
from scene_memory.shelf_motion import ShelfMotion
from scene_memory.split_rim import compare_rims, registered_rims
from scripts.replay_619_moving_shelf import FIRST, REGION, TAIL, TRACK_SHA, VIDEO_SHA, _checked
from scripts.replay_619_prop_track import _decode


AUTO_SHA = "9cdaade1b933c5083305973370a5747bfafce4187feef23f89ac38e57444751f"
MANUAL_SHA = "38fc5b549b0a2aa4c870c2dffcd66cf2ddc5f59f3050b57fe45f765f6a24c246"


def _fit(row):
    reg = row["registration"]
    return ShelfMotion(complex(*reg["factor"]), complex(*reg["offset"]), (), 0.)


def _cross(linear, location, pivot):
    # Preserve a rotation/scale, while matching the other fit at the pivot.
    return ShelfMotion(linear.factor, location.offset+(location.factor-linear.factor)*pivot, (), 0.)


def _static(ref, render, recover, windows):
    """Synthetic rigid plane only. Project frozen pixels, then pull them back."""
    x, y, r, b = REGION
    corners = [recover.factor*complex(u, v)+recover.offset
               for u in (x, r-1) for v in (y, b-1)]
    left = int(np.floor(min(z.real for z in corners)))-1
    top = int(np.floor(min(z.imag for z in corners)))-1
    right = int(np.ceil(max(z.real for z in corners)))+2
    bottom = int(np.ceil(max(z.imag for z in corners)))+2
    inv = ShelfMotion(1/render.factor, -render.offset/render.factor, (), 0.)
    projected = inv.sample(ref, [left, top, right, bottom])
    if projected is None:
        return dict(reason="cropped")
    local = ShelfMotion(recover.factor, recover.offset-complex(left, top), (), 0.)
    aligned = local.sample(np.rint(projected).astype(np.uint8), REGION)
    if aligned is None:
        return dict(reason="cropped")
    return compare_rims(ref[y:b, x:r], aligned, windows)


def _check_frame(ref, rgb, a, m, windows, box, pivot):
    first, second = _fit(a), _fit(m)

    def compare(fit):
        rim = registered_rims(ref, rgb, REGION, fit, windows, box, fit.project_box(a["raw_xyxy"]))
        return _contrast(a["rim"], rim, first, fit, windows)

    results = dict(auto=compare(first), manual=compare(second),
                   manual_location=compare(_cross(first, second, pivot)),
                   manual_rotation_scale=compare(_cross(second, first, pivot)))
    for key, row in (("auto", a), ("manual", m)):
        expected = row["rim"]
        diff = np.subtract(expected["left"]["offset_xy_px"], expected["right"]["offset_xy_px"])
        if (results[key]["reason"] != expected["reason"] or
                not np.allclose(results[key]["left_minus_right_xy_px"], diff, rtol=0, atol=1e-6)):
            raise ValueError("could not reproduce original fit")
    shift = (second.factor-first.factor)*pivot+second.offset-first.offset
    results["synthetic_static"] = dict(auto_auto=_static(ref, first, first, windows),
                                       manual_auto=_static(ref, second, first, windows),
                                       auto_manual=_static(ref, first, second, windows))
    return dict(index=a["index"], pts=a["pts"], rgb_sha256=a["rgb_sha256"],
                centre_change_xy_px=[shift.real, shift.imag], **results)


def check(base, ffmpeg_dir, audit):
    def saved(name, digest):
        return json.loads(_checked(base.with_name(base.name+"_"+name) / "report.json", digest))

    auto = saved("auto_anchors", AUTO_SHA)
    manual = saved("auto_rim_review", MANUAL_SHA)
    raw = audit.read_bytes()
    audited = json.loads(raw)
    controls = audited.pop("control_anchor_selection")
    diagnostics = [row.pop("rim_registration") for row in audited["frames"]]
    if audited != auto or auto["rim_selection"] != manual["rim_selection"]:
        raise ValueError("unmatched baseline")
    video = base / "received/2611f9b1dec3e10872f115eea4addd70.mp4"
    _checked(video, VIDEO_SHA)
    track = json.loads(_checked(base.with_name(base.name+"_track") / "tracks.json", TRACK_SHA))
    display = dict(track["stream"], width=720, height=1280)
    stamps = [row["pts"] for row in track["frames"]]
    x, y, r, b = REGION
    pivot = complex((x+r-1)/2, (y+b-1)/2)
    frames = []
    for i, (pts, rgb) in enumerate(_decode(ffmpeg_dir / "ffmpeg.exe", video, display, stamps)):
        if i < TAIL[0]:
            continue
        a, m = (rep["frames"][i-FIRST] for rep in (auto, manual))
        if (any((i, pts, sha256(rgb).hexdigest()) != (row["index"], row["pts"], row["rgb_sha256"])
                for row in (a, m)) or not a["raw_xyxy"] or a["raw_xyxy"] != m["raw_xyxy"]):
            raise ValueError("mismatched pixels, time or track")
        if i == TAIL[0]:
            ref, box = rgb, a["raw_xyxy"]
        frames.append(_check_frame(ref, rgb, a, m, auto["rim_windows_local_xyxy"], box, pivot))
    counts = {k: dict(Counter(f[k]["reason"] for f in frames))
              for k in ("auto", "manual", "manual_location", "manual_rotation_scale")}
    counts["synthetic_static"] = {key: dict(Counter(f["synthetic_static"][key]["reason"] for f in frames))
                                  for key in frames[0]["synthetic_static"]}
    for key in ("control_decision", "sampling_decision"):
        counts[key] = dict(Counter(d.get(key, "unknown") for d in diagnostics[TAIL[0]-FIRST:]))
    return dict(video_sha256=VIDEO_SHA, audit_sha256=sha256(raw).hexdigest(), reference=TAIL[0],
                control_anchors=controls, pivot_xy=[pivot.real, pivot.imag], counts=counts, frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "ffmpeg-dir", "audit", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()
    report = check(args.base, args.ffmpeg_dir, args.audit)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["counts"])
