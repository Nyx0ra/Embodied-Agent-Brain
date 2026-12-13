"""Generate deterministic synthetic RGB-D files for S1 software replay only."""

from pathlib import Path
import json
import numpy as np
from PIL import Image


def generate(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    height, width = 40, 60
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[10:30, 10:40] = [120, 80, 40]
    depth = np.full((height, width), 2000, dtype=np.uint16)
    masks = np.zeros((height, width, 1), dtype=bool)
    masks[10:30, 10:40, 0] = True
    Image.fromarray(rgb).save(destination / "rgb.png")
    Image.fromarray(depth).save(destination / "depth.png")
    np.savez(destination / "mask.npz", masks=masks, class_ids=np.array([9], dtype=np.int32), scores=np.array([0.9]))
    manifest = dict(
        dataset_id="s1-software-file-fixture", session_id="s1-b-file", map_version="fixture-v1",
        region_id="region-a", observation_id="frame-001", observed_at_ns=0, source_kind="synthetic",
        rgb_path="rgb.png", depth_path="depth.png", depth_unit="mm", rgb_depth_registered=True,
        registration_source="same-grid synthetic generator; not measured calibration",
        K=[[50.0, 0.0, 29.5], [0.0, 50.0, 19.5], [0.0, 0.0, 1.0]],
        calibration_id="synthetic-k-v1", camera_basis="opencv", pose_convention=None,
        pose_matrix=None, pose_source=None, mask_path="mask.npz",
        mask_source="synthetic:perception_io.generate_fixture", weights_path=None,
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "perception_io")
