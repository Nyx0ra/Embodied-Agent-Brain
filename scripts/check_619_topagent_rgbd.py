"""Read a previously saved RGB-D snapshot and verify its contents."""
import csv
from hashlib import sha256
import json
import numpy as np
from scene_memory.v6_log import _matches, _require


def snapshot_checksums(captures):
    with (captures / "SHA256.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream)}


def read_snapshot(directory, checksums):
    def read(name):
        path = directory / name
        raw = path.read_bytes()
        _require(sha256(raw).hexdigest() == checksums[f"{directory.name}/{name}"], "Archive mismatch")
        return raw

    manifest = json.loads(read("manifest.json"))
    _require(manifest["sessionId"] == directory.name and manifest["frameID"], "Foreign snapshot")
    files = {item["role"]: item for item in manifest["files"]}
    jpeg, depth = read("rgb.jpg"), read("depth.bin")
    for role, raw, path in (("rgb", jpeg, "rgb.jpg"), ("depth", depth, "depth.bin")):
        _require(_matches(files[role], path=path, width=320, height=180, sha256=sha256(raw).hexdigest()),
                 "Frame does not match its manifest")
    _require(_matches(files["depth"]["encoding"], unit="meter", bytesPerRow=1280,
                      encoding="float32LEMetersRowMajor", endianness="little"), "Unsupported depth encoding")
    grid = np.frombuffer(depth, "<f4").reshape(180, 320)
    return manifest, jpeg, grid
