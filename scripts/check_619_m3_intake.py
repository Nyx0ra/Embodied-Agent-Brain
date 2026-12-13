"""Read the archived 619 M3 v1 release and report coverage of the published PNGs."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


ARCHIVE = (Path(__file__).resolve().parents[1] / "data/handover/d3_619_m3_115_autonomous_v1"
           / "D3-619_M3_115_Autonomous_ConceptGraphs_v1.zip")
SHA256 = "aceda248c98f5ca385d6c3bef8832fc517bce7846bccd6ea14604c8430dd5115"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_image(path):
    with Image.open(path) as image:
        check(image.size == (1280, 960), f"Unexpected size: {path}")
        return np.asarray(image)


def main():
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    sidecar = ARCHIVE.with_suffix(".zip.sha256").read_text(encoding="utf-8-sig").split()
    check(digest == SHA256 and sidecar == [digest, ARCHIVE.name], "Wrong archive or sidecar")
    with ZipFile(ARCHIVE) as package:
        files = [entry for entry in package.infolist() if not entry.is_dir()]
        for entry in files:
            check(package.read(entry) == (ARCHIVE.parent / entry.filename).read_bytes(),
                  f"Unpacked file differs: {entry.filename}")
    root = ARCHIVE.parent / "D3-619_M3_115_Autonomous_Replica"
    manifest = json.loads((root / "manifest.json").read_bytes())
    frames = manifest["frames"]
    n = len(frames)
    pose = np.loadtxt(root / "traj.txt").reshape(n, 4, 4)
    tum = np.loadtxt(root / "traj_tum.txt", encoding="utf-8")
    check(n == manifest["frame_count"] == 115 and tum.shape == (n, 8), "Frame count")
    check(np.isfinite(pose).all() and np.isfinite(tum).all(), "Nonfinite trajectory")
    check(np.all(np.diff(tum[:, 0]) > 0), "Non-increasing timestamps")
    stamps = [frame["stamp_color_s"] for frame in frames]
    np.testing.assert_allclose(tum[:, 0], stamps, atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(tum[:, 4:], axis=1), 1, atol=2e-6, rtol=0)
    ref = np.tile(np.eye(4), (n, 1, 1))
    ref[:, :3, :3] = Rotation.from_quat(tum[:, 4:]).as_matrix()
    ref[:, :3, 3] = tum[:, 1:4]
    np.testing.assert_allclose(pose, ref, atol=4e-6, rtol=0)

    excluded = json.loads((root / "quality/transient_regions_320x240.json").read_bytes())
    counts = np.zeros(5, dtype=np.int64)
    coverage = []
    for i, frame in enumerate(frames):
        key = f"{i:06d}"
        check(frame["index"] == i and frame["record_id"] == f"2026-12-11_193153/{key}", key)
        rgb = read_image(root / f"results/frame{key}.jpg")
        depth = read_image(root / f"results/depth{key}.png")
        body = read_image(root / f"results/mask{key}.png")
        source = read_image(root / f"quality/source/{key}.png")
        check(rgb.shape == (960, 1280, 3) and depth.dtype == np.uint16, key)
        check(depth.shape == body.shape == source.shape == (960, 1280), key)
        valid = body == 0
        if str(i) in excluded:
            valid &= read_image(root / f"quality/excluded/{key}.png") == 0
        check(np.all((source == 0) == (depth == 0)) and not depth[~valid].any(), key)
        check(np.all((depth == 0) | ((depth >= 350) & (depth <= 4500))), key)
        counts += np.bincount(source.ravel(), minlength=5)
        coverage.append(100 * np.count_nonzero((depth >= 350) & (depth <= 3000)) / valid.sum())

    summary = json.loads((root / "quality/summary.json").read_bytes())
    np.testing.assert_array_equal(counts, summary["source_pixel_counts"])
    reported = [f["range_0_35_to_3m_coverage_pct"]["final"] for f in frames]
    print(json.dumps({
        "zip_sha256": digest, "files_checked": len(files), "frames_checked": n,
        "source_px": counts.tolist(),
        "filled_pct_of_nonzero_350_4500mm": 100 * counts[2:].sum() / counts[1:].sum(),
        "median_coverage_pct_350_3000mm": np.median(coverage),
        "frames_ge_30pct_350_3000mm": int(np.count_nonzero(np.array(coverage) >= 30)),
        "max_abs_difference_from_manifest_pp": np.max(np.abs(np.subtract(coverage, reported))),
        "tum_header": (root / "traj_tum.txt").read_text(encoding="utf-8").splitlines()[0],
        "declared_world": manifest["alignment"]["world_frame"],
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
