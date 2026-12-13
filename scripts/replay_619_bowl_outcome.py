"""Read frame timestamps for optional offline replay."""
from fractions import Fraction
import json
import subprocess



VIDEO_SHA = "69844e13028dd57adb348fdeccb4bf201868d361870e0c3b3f218dafdca3f468"
SECONDS = (59, 61, 63, 66)


def _timeline(probe, video):
    data = json.loads(subprocess.check_output([
        probe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,start_time,time_base,nb_frames:packet=pts",
        "-of", "json", video], timeout=30))
    stream, = data["streams"]
    # This file has one packet per frame and a non-constant presentation cadence.
    pts = sorted(int(row["pts"]) for row in data["packets"])
    if (len(pts) != int(stream["nb_frames"]) or len(pts) != len(set(pts))
            or pts[0] != 0 or Fraction(stream["start_time"]) != 0):
        raise ValueError("unexpected retry video timeline")
    return stream, pts
