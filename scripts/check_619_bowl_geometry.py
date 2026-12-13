"""Audit the fixed 619 table/bowl RGB controls. No model, pose fusion or size decision."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from core.structured_output import strict_json
from scene_memory.tabletop_semantics import MODEL_SHA, _decode, _select
from scripts.check_619_m3_intake import ARCHIVE, SHA256
from scripts.check_619_second_test import ARCHIVE_SHA, field_history, read_field_archive
from scripts.replay_619_bowl_vision import REFERENCE_ARCHIVE
from scripts.replay_tabletop_semantics import _image


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/2026-12-12_619_v5/semantic_vision"
REPORTS = {
    "m3": "0ccfa9b4bed5b4240505a69694717ede2ce0aa75974d4e84804d5de73b02c281",
    "household": "e8208fc3a77e383fefd6ec7fb048596598187bdd9136fe9a670a0669e45e8c9d",
}
SCENE = "D3-619_M3_115_Autonomous_Replica"
FRAME = "000013"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def _region_stats(depth, source, body, dynamic, box):
    """Only retained ToF in the declared common range enters Z statistics."""
    x, y, r, b = box
    h, w = depth.shape
    require(all(type(i) is int for i in box) and 0 <= x < r <= w and 0 <= y < b <= h, "invalid RGB box")
    require(depth.dtype == np.uint16 and source.dtype == np.uint8
            and depth.shape == source.shape == body.shape == dynamic.shape, "depth grid or encoding mismatch")
    require(np.isin(body, [0, 255]).all() and np.isin(dynamic, [0, 255]).all(), "invalid exclusion mask")
    require((source <= 4).all() and np.array_equal(source == 0, depth == 0), "depth/source conflict")
    require(((depth == 0) | ((depth >= 350) & (depth <= 4500))).all(), "depth outside release range")
    area = np.s_[y:b, x:r]
    z, labels = depth[area], source[area]
    excluded = (body[area] != 0) | (dynamic[area] != 0)
    keep = (labels == 1) & ~excluded & (z >= 350) & (z <= 3000)
    counts = np.bincount(labels.ravel(), minlength=5).tolist()
    zeros = np.flatnonzero(z == 0)
    invalid_example = None
    if zeros.size:
        dy, dx = divmod(int(zeros[0]), r - x)
        invalid_example = dict(pixel_xy=[x + dx, y + dy], z_mm=0, source=0, usable=False)
    return dict(pixels=z.size, source_0_to_4_px=counts, excluded_px=int(excluded.sum()),
                zero_px=counts[0], filled_px=sum(counts[2:]), retained_in_range_px=int(keep.sum()),
                z_mm_p05_median_p95=np.percentile(z[keep], [5, 50, 95]).tolist() if keep.any() else None,
                invalid_example=invalid_example)


def depth_audit(depth, source, body, dynamic, box, *, rgb_record, depth_record, source_record,
                depth_model, scale, k):
    """Report availability only. No rectangle is an instance mask, even with dense depth."""
    result = dict(geometry="unknown", physical_size_m=None, rejects_target=False)
    if depth is None:
        return dict(result, reason="missing_depth")
    if source is None or body is None or dynamic is None:
        return dict(result, reason="missing_provenance_or_exclusions")
    if type(rgb_record) is not str or not rgb_record.strip() or not rgb_record == depth_record == source_record:
        return dict(result, reason="frame_mismatch")
    if depth_model != "optical_axis_z" or type(scale) not in (float, int) or scale != 1000:
        return dict(result, reason="unverified_depth_units")
    if (not isinstance(k, (list, tuple)) or len(k) != 4 or not all(type(v) in (float, int) and np.isfinite(v) for v in k)
            or min(k[:2]) <= 0 or depth.ndim != 2 or not 0 <= k[2] < depth.shape[1]
            or not 0 <= k[3] < depth.shape[0]):
        return dict(result, reason="invalid_intrinsics")
    try:
        stats = _region_stats(depth, source, body, dynamic, box)
    except ValueError as error:
        return dict(result, reason="invalid_depth_input", detail=str(error))
    reason = ("registration_and_instance_extent_unverified" if stats["retained_in_range_px"]
              else "no_valid_retained_depth")
    return dict(result, reason=reason, box_depth=stats)


def _read_report(group):
    data = (BASE / group / "report.json").read_bytes()
    require(digest(data) == REPORTS[group], "RGB report differs from the reviewed run")
    report = strict_json(data)
    require(report["model_sha256"] == MODEL_SHA, "unexpected model")
    return report["frames"]


def _rgb_control(group, row, data):
    """Replay the existing RGB rule only for selected cases from cached raw tensors."""
    directory = BASE / group
    require(data == (directory / row["image"]).read_bytes() and digest(data) == row["image_sha256"],
            "RGB source mismatch")
    with Image.open(BytesIO(data)) as image:
        size = image.size
    require(size == (row["width"], row["height"]), "RGB grid mismatch")
    outputs = []
    for view in ("original", "reflected"):
        path = Path(row["image"]).parent / "raw" / (view + ".npz")
        raw = (directory / path).read_bytes()
        require(digest(raw) == row["raw_sha256"][path.as_posix()], "archived tensor differs")
        with np.load(BytesIO(raw), allow_pickle=False) as values:
            outputs.append(_decode(values["logits"], values["pred_boxes"], size, view == "reflected"))
    baseline = _select(outputs, "bowl", size)
    stored = row["results"]["bowl"]
    require(stored["image_sha256"] == digest(data) and all(stored[k] == v for k, v in baseline.items()),
            "RGB reference changed")
    return dict(source=row["source"], source_sha256=row["source_sha256"], gif_frame=row["gif_frame"],
                image_sha256=digest(data), size_wh=list(size), status=baseline["status"],
                reason=baseline["reason"], candidates=baseline["candidates"])


def _m3():
    original = ARCHIVE.read_bytes()
    require(digest(original) == SHA256, "wrong M3 release")
    files = {}
    with ZipFile(BytesIO(original)) as z:
        for name in ("manifest.json", "replica_config.yaml", "README.md", "quality/measurements.json",
                     "quality/transient_regions_320x240.json", f"results/frame{FRAME}.jpg",
                     f"results/depth{FRAME}.png", f"results/mask{FRAME}.png", f"quality/source/{FRAME}.png"):
            key = SCENE + "/" + name
            files[name] = z.read(key)
            require((ARCHIVE.parent / key).read_bytes() == files[name], "extracted member differs " + name)
        require("13" not in strict_json(files["quality/transient_regions_320x240.json"])
                and SCENE + f"/quality/excluded/{FRAME}.png" not in z.namelist(), "unexpected transient exclusion")
    manifest = strict_json(files["manifest.json"])
    record = manifest["frames"][13]
    ref = "2026-12-11_193153/" + FRAME
    require(record["index"] == 13 and record["record_id"] == ref, "record mismatch")
    spec = manifest["depth"]
    require(spec["type"] == "uint16" and spec["invalid_value"] == 0 and spec["range_mm"] == [350, 4500]
            and spec["source_labels"]["1"] == "retained ToF measurement", "release semantics mismatch")
    params = {k: float(v) for k, v in re.findall(r"^  (\w+): ([0-9.]+)$",
                                                files["replica_config.yaml"].decode(), re.MULTILINE)}
    require(params["crop_edge"] == 0 and params["png_depth_scale"] == spec["png_depth_scale"], "scale/crop")
    row = _read_report("m3")[13]
    require(row["source"] == f"M3/frame{FRAME}.jpg", "unexpected source index")
    # Use the release's own naming contract. Equal indices bind the files
    # within this pinned release only, not the physical exposure times.
    paths = {key: manifest["files"][key] % record["index"]
             for key in ("rgb", "depth", "body_mask", "depth_source")}
    require(paths["rgb"] == "results/" + Path(row["source"]).name, "manifest RGB member differs")
    control = _rgb_control("m3", row, files[paths["rgb"]])
    candidate, = control["candidates"]

    def plane(name):
        with Image.open(BytesIO(files[name])) as im:
            require(im.size == (params["image_width"], params["image_height"]) == tuple(control["size_wh"]),
                    "depth plane does not share the published grid")
            return np.array(im)

    depth = plane(paths["depth"])
    source = plane(paths["depth_source"])
    body = plane(paths["body_mask"])
    measured = strict_json(files["quality/measurements.json"])["frames"][13]
    require(measured["index"] == 13 and measured["group"] == record["group"]
            and measured["sources_px"] == np.bincount(source.ravel(), minlength=5).tolist(), "source counts")
    def member_id(key):
        suffix = Path(paths[key]).stem[-6:]
        return record["record_id"].rsplit("/", 1)[0] + "/" + suffix

    probe = depth_audit(depth, source, body, np.zeros_like(body), candidate["bbox_xyxy"],
                        rgb_record=ref, depth_record=member_id("depth"), source_record=member_id("depth_source"),
                        depth_model=spec["distance_model"],
                        scale=spec["png_depth_scale"], k=[params[n] for n in ("fx", "fy", "cx", "cy")])
    return dict(rgb=control, zip_sha256=SHA256, members_sha256={n: digest(v) for n, v in files.items()},
                record=record, intrinsics=params, depth_spec=spec, common_range_mm=[350, 3000],
                provider_alignment="declared_undistorted_and_aligned", independent_registration=False,
                depth_timestamp=None, instance_mask=None, sensor_raw_depth=None, known_size_m=None,
                full_frame_source_counts=measured["sources_px"], **probe)


def _archive_inventory(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, "wrong household archive")
    with ZipFile(BytesIO(raw)) as package:
        names = package.namelist()
        hints = []
        for name in names:
            data = package.read(name) if name.endswith((".json", ".jsonl", ".log", ".txt")) else b""
            if re.search(rb"depth|intrinsic|calibration|diameter|radius|bowl_size|rgbd", name.encode() + b" " + data, re.I):
                hints.append(name)
    return dict(filename=path.name, sha256=expected, members=names, potential_metric_metadata=hints)


def _household(first, second, media):
    packages = [_archive_inventory(first, REFERENCE_ARCHIVE), _archive_inventory(second, ARCHIVE_SHA)]
    files = read_field_archive(second)
    _, _, images, _ = field_history(files)
    rows = _read_report("household")
    controls = []
    fractions = []
    for number, row in enumerate(rows, 1):
        kind, name = row["source"].split("/")
        if kind == "archive":
            image = images[Path(name).stem]
            raw = files[image["member"]]
        else:
            raw = (media / name).read_bytes()
        require(digest(raw) == row["source_sha256"], "household original differs")
        bowl = row["results"]["bowl"]
        for item in bowl["candidates"] + bowl["weak_proposals"]:
            for key in ("bbox_xyxy", "reflected_box"):
                if key in item:
                    x, y, r, b = item[key]
                    fractions.append(((r-x)*(b-y)/(row["width"]*row["height"]), number, bowl["status"]))
        if number not in (2, 3, 4, 11, 13, 14, 22):
            continue
        data, _, _ = _image(raw, row["gif_frame"])
        control = _rgb_control("household", row, data)
        if kind == "archive":
            control.update(member=image["member"], camera_metadata=image["metadata"])
        controls.append(dict(slot=number, rgb=control, geometry="unknown", rejects_target=False,
                             physical_size_m=None, reason="missing_depth", intrinsics=None, known_size_m=None))
    return dict(packages=packages, frames_scanned=len(rows), controls=controls,
                largest_unique_fraction=max(f for f, _, status in fractions if status == "unique"),
                largest_proposal_fraction=max(f for f, _, _ in fractions),
                slots_at_quarter=sorted({n for f, n, _ in fractions if f >= .25}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--media", type=Path, default=ROOT / "unpacked/ppt/media")
    args = parser.parse_args()
    first = args.first or Path(strict_json((ROOT / "artifacts/2026-11-23_619抓碗离线回放/intake.json").read_bytes())["source"])
    second = args.second or first.with_name("619-agent-second-test-20261125-577af94c.zip")
    result = dict(scope="offline_depth_availability_only", reports_sha256=REPORTS,
                  m3=_m3(), household=_household(first, second, args.media))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
    print("M3 frame 000013", result["m3"]["reason"], result["m3"].get("box_depth"))
    print("Household slots reaching 25%", result["household"]["slots_at_quarter"])


if __name__ == "__main__":
    main()
