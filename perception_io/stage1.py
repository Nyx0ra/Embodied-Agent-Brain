"""One-frame file replay. Geometry is visible depth only, in metres."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import json
import os

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from core.stage_contracts import StageObject, StageSnapshot
from geometry.transforms import validate_se3_matrix


CLASS_NAMES = (
    "BG", "chair", "table", "cabinet", "bed", "couch", "bookshelf", "picture",
    "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet",
    "sink", "bathtub", "bag", "backpack", "box", "board", "otherprop",
)


class FrameManifest(BaseModel):
    """The image paths and all geometric claims required for a frame."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    dataset_id: StrictStr
    session_id: StrictStr
    map_version: StrictStr
    region_id: StrictStr
    observation_id: StrictStr
    observed_at_ns: int = Field(ge=0)
    source_kind: Literal["synthetic", "real_cached_mask", "model_prediction"]
    rgb_path: StrictStr
    depth_path: StrictStr
    depth_unit: Literal["m", "mm"]
    rgb_depth_registered: Literal[True]
    registration_source: StrictStr
    K: list[list[float]]
    calibration_id: StrictStr
    camera_basis: Literal["opencv", "opengl"]
    pose_convention: Literal["c2w", "w2c"] | None
    pose_matrix: list[list[float]] | None
    pose_source: StrictStr | None
    mask_path: StrictStr | None
    mask_source: StrictStr | None
    weights_path: StrictStr | None

    @field_validator("dataset_id", "session_id", "map_version", "region_id", "observation_id",
                     "rgb_path", "depth_path", "registration_source", "calibration_id")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field must be nonempty")
        return value

    @field_validator("mask_source", "mask_path", "pose_source", "weights_path")
    @classmethod
    def optional_nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("field must be nonempty when provided")
        return value

    @field_validator("K")
    @classmethod
    def valid_k(cls, value: list[list[float]]) -> list[list[float]]:
        try:
            k = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("K must be numeric") from exc
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("K must be finite 3x3")
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("K has invalid focal length or final row")
        if not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0):
            raise ValueError("K must have zero skew")
        return value

    @model_validator(mode="after")
    def check_sources(self) -> "FrameManifest":
        if self.source_kind != "synthetic" and self.observed_at_ns == 0:
            raise ValueError("observed_at_ns must be positive for real source")
        if (self.pose_convention is None) != (self.pose_matrix is None):
            raise ValueError("pose_convention and pose_matrix must occur together")
        if self.pose_matrix is not None:
            if not self.pose_source:
                raise ValueError("pose_source required with pose_matrix")
            try:
                pose = np.asarray(self.pose_matrix, dtype=float)
                if not np.isfinite(pose).all():
                    raise ValueError("pose must be finite")
                validate_se3_matrix(pose)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"pose invalid: {exc}") from exc
        elif self.pose_source is not None:
            raise ValueError("pose_source without pose_matrix")
        if self.source_kind in ("synthetic", "real_cached_mask") and not (self.mask_path and self.mask_source):
            raise ValueError("mask_path and mask_source required for cached mask")
        if self.source_kind == "model_prediction" and not self.weights_path:
            raise ValueError("weights_path required for model_prediction")
        return self


@dataclass(frozen=True)
class LoadedFrame:
    manifest: FrameManifest
    manifest_path: Path
    manifest_dir: Path
    rgb: np.ndarray
    depth_m: np.ndarray


@dataclass(frozen=True)
class Instances:
    masks: np.ndarray
    class_ids: np.ndarray
    scores: np.ndarray
    evidence_source: str


def _image(path: Path, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file missing: {path}")
    try:
        with Image.open(path) as img:
            img.load()
            return np.asarray(img).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"{name} image could not be decoded: {path}: {exc}") from exc


def load_frame(manifest: str | Path, frame_id: str | None = None) -> LoadedFrame:
    manifest_path = Path(manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest missing: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {x}")))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"manifest invalid JSON: {exc}") from exc
    spec = FrameManifest.model_validate(data)
    if frame_id is not None and frame_id != spec.observation_id:
        raise ValueError(f"frame_id mismatch: requested {frame_id}, manifest {spec.observation_id}")
    base = manifest_path.resolve().parent
    rgb = _image(base / spec.rgb_path, "rgb")
    depth = _image(base / spec.depth_path, "depth")
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be 8-bit RGB/RGBA image")
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError("depth must be single-channel and registered to RGB at same shape")
    if spec.depth_unit == "mm":
        if not np.issubdtype(depth.dtype, np.integer):
            raise ValueError("depth_unit mm requires integer depth image")
        depth_m = depth.astype(np.float64) / 1000.0
    else:
        if not np.issubdtype(depth.dtype, np.floating):
            raise ValueError("depth_unit m requires floating-point depth image")
        depth_m = depth.astype(np.float64)
    return LoadedFrame(spec, manifest_path.resolve(), base, rgb[:, :, :3], depth_m)


def _validate_instances(masks: np.ndarray, classes: np.ndarray, scores: np.ndarray, shape: tuple[int, int], evidence: str) -> Instances:
    if masks.ndim != 3 or masks.shape[:2] != shape:
        raise ValueError(f"mask shape must be HxWxN matching rgb: got {masks.shape}")
    n = masks.shape[2]
    if classes.shape != (n,) or scores.shape != (n,):
        raise ValueError("class_ids and scores must match mask count")
    if not np.issubdtype(masks.dtype, np.bool_) and not (np.issubdtype(masks.dtype, np.integer) and np.isin(masks, [0, 1]).all()):
        raise ValueError("masks must be binary")
    if n and (not np.issubdtype(classes.dtype, np.integer) or np.any((classes < 1) | (classes >= len(CLASS_NAMES)))):
        raise ValueError("class_ids must be valid known category IDs")
    if not np.issubdtype(scores.dtype, np.number) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be finite in [0,1]")
    return Instances(masks.astype(bool), classes.astype(int), scores.astype(float), evidence)


def infer_instances(frame: LoadedFrame, backend: Literal["cached_mask", "model"]) -> Instances:
    spec = frame.manifest
    if backend == "cached_mask":
        if spec.source_kind not in ("synthetic", "real_cached_mask"):
            raise ValueError("source_kind incompatible with cached_mask backend")
        path = frame.manifest_dir / spec.mask_path
        if not path.is_file():
            raise FileNotFoundError(f"mask file missing: {path}")
        try:
            with np.load(path, allow_pickle=False) as cache:
                masks, classes, scores = cache["masks"], cache["class_ids"], cache["scores"]
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"mask cache invalid: {path}: {exc}") from exc
        return _validate_instances(masks, classes, scores, frame.depth_m.shape, spec.mask_source)
    if backend != "model":
        raise ValueError(f"unknown backend: {backend}")
    if spec.source_kind != "model_prediction":
        raise ValueError("source_kind incompatible with model backend")
    weights = frame.manifest_dir / spec.weights_path
    if not weights.is_file():
        raise FileNotFoundError(f"weights file missing: {weights}")
    try:
        import tensorflow  # noqa: F401 - force a precise dependency error
        from Go2_Vision_Perception_MaskRCNN import predict_3d_json as legacy
        if not legacy.HAS_MRCNN:
            raise RuntimeError("Mask R-CNN import failed")
        previous = legacy.WEIGHTS
        legacy.WEIGHTS = str(weights)
        try:
            model = legacy.build_inference_model()
            prediction = model.detect([frame.rgb], verbose=0)[0]
        finally:
            legacy.WEIGHTS = previous
    except Exception as exc:
        raise RuntimeError(f"model backend failed: {type(exc).__name__}: {exc}") from exc
    return _validate_instances(prediction["masks"], prediction["class_ids"], prediction["scores"], frame.depth_m.shape, f"model:{weights.name}")


def _world_points(points: np.ndarray, spec: FrameManifest) -> np.ndarray:
    if spec.pose_matrix is None or spec.pose_convention is None or not spec.pose_source:
        raise ValueError("world output requires measured or declared pose, pose_convention and pose_source")
    matrix = np.asarray(spec.pose_matrix, dtype=float)
    if spec.pose_convention == "w2c":
        matrix = np.linalg.inv(matrix)
    if spec.camera_basis == "opengl":
        points = points * [1.0, -1.0, -1.0]
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def export_delivery(frame: LoadedFrame, instances: Instances, *, coordinate_frame: Literal["camera_optical", "world"] = "camera_optical") -> StageSnapshot:
    spec = frame.manifest
    if coordinate_frame not in ("camera_optical", "world"):
        raise ValueError("coordinate_frame must be camera_optical or world")
    if coordinate_frame == "world" and spec.pose_matrix is None:
        raise ValueError("world output requires pose")
    valid_depth = np.isfinite(frame.depth_m) & (frame.depth_m >= 0.3) & (frame.depth_m <= 8.0)
    objects = []
    any_mask_pixels = False
    k = np.asarray(spec.K, dtype=float)
    evidence = [f"source:{instances.evidence_source}", f"manifest:{frame.manifest_path}",
                f"rgb:{(frame.manifest_dir / spec.rgb_path).resolve()}",
                f"depth:{(frame.manifest_dir / spec.depth_path).resolve()}"]
    if spec.mask_path:
        evidence.append(f"mask:{(frame.manifest_dir / spec.mask_path).resolve()}")
    if spec.weights_path and spec.source_kind == "model_prediction":
        evidence.append(f"weights:{(frame.manifest_dir / spec.weights_path).resolve()}")
    for j in range(instances.masks.shape[2]):
        mask = instances.masks[:, :, j]
        any_mask_pixels |= bool(mask.any())
        ys, xs = np.where(mask & valid_depth)
        if not len(xs):
            continue
        depth = frame.depth_m[ys, xs]
        points = np.column_stack(((xs - k[0, 2]) * depth / k[0, 0],
                                  (ys - k[1, 2]) * depth / k[1, 1], depth))
        if coordinate_frame == "world":
            points = _world_points(points, spec)
        lo, hi = np.percentile(points, [1.0, 99.0], axis=0)
        objects.append(StageObject(
            object_id=f"{spec.session_id}/{spec.observation_id}/{j+1}",
            label=CLASS_NAMES[int(instances.class_ids[j])],
            bbox_center=((lo + hi) / 2).tolist(),
            bbox_extent=(hi - lo).tolist(),
            evidence_refs=evidence,
        ))
    status = "ok" if objects else ("no_valid_depth" if any_mask_pixels else "empty")
    return StageSnapshot(
        schema_version="stage1.v1", dataset_id=spec.dataset_id, session_id=spec.session_id,
        map_version=spec.map_version, region_id=spec.region_id, observation_id=spec.observation_id,
        observed_at_ns=spec.observed_at_ns, coordinate_frame=coordinate_frame, length_unit="m",
        source_kind=spec.source_kind, identity_scope="frame_local", status=status,
        calibration_id=spec.calibration_id, pose_source=spec.pose_source if coordinate_frame == "world" else None,
        objects=objects,
    )


def atomic_save_snapshot(snapshot: StageSnapshot, output: str | Path) -> None:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(snapshot.model_dump_json(indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
