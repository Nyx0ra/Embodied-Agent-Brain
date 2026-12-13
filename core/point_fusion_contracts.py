"""Explicit dataset point-cloud evidence; legacy rendered fusion.v1 is unchanged.

This schema validates declarations and linkage. A source adapter must verify the
declared fingerprints against actual files before admitting a snapshot.
"""
import re
from pathlib import PurePosixPath
from typing import Literal

from pydantic import Field, StrictStr, field_validator, model_validator

from core.fusion_contracts import FusedObject, _Strict


class SourceFile(_Strict):
    path: StrictStr
    sha256: StrictStr
    byte_size: int = Field(gt=0)

    @field_validator("path")
    @classmethod
    def relative_path(cls, value):
        path = PurePosixPath(value)
        if (not value.strip() or path.is_absolute() or ".." in path.parts
                or "\\" in value or ":" in value or "#" in value):
            raise ValueError("source file requires a nonblank relative POSIX path")
        return value

    @field_validator("sha256")
    @classmethod
    def fingerprint(cls, value):
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("source requires a lowercase SHA256 fingerprint")
        return value


class PointObservationReference(_Strict):
    observation_id: StrictStr
    frame_index: int = Field(ge=0)
    observed_at_ns: None = Field(...)
    points_ref: SourceFile
    points_dtype: Literal["float32_le"]
    points_shape: tuple[int, int] = Field(strict=False)
    instance_mask_ref: SourceFile
    instance_mask_dtype: Literal["int64_le"]
    instance_mask_shape: tuple[int] = Field(strict=False)
    point_order_basis: StrictStr

    @field_validator("observation_id", "point_order_basis")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("observation and point-order basis must be nonblank")
        return value

    @model_validator(mode="after")
    def matching_rows(self):
        rows, columns = self.points_shape
        if rows <= 0 or columns != 6 or self.instance_mask_shape != (rows,):
            raise ValueError("XYZRGB points and instance mask require matching row order/shape")
        if self.points_ref.byte_size != rows * 6 * 4 or self.instance_mask_ref.byte_size != rows * 8:
            raise ValueError("point/mask byte sizes disagree with declared formats")
        return self


class PointCloudSnapshot(_Strict):
    schema_version: Literal["pointcloud-fusion.v1"]
    dataset_id: StrictStr
    session_id: StrictStr
    map_version: StrictStr
    region_id: StrictStr
    observation_id: StrictStr
    observed_at_ns: None = Field(...)
    time_basis: Literal["unknown"]
    timestamp_source: StrictStr
    coordinate_frame: Literal["dataset_world"]
    length_unit: Literal["m"]
    source_kind: Literal["real_dataset_pointcloud_controlled_instance_mask"]
    identity_scope: Literal["session_local"]
    status: Literal["ok", "empty"]
    coordinate_basis: StrictStr
    coordinate_source_refs: list[SourceFile] = Field(min_length=1)
    input_lineage_refs: list[SourceFile] = Field(min_length=1)
    fused_points_ref: SourceFile
    geometry_scope: Literal["observed_surface_only"]
    feature_kind: Literal["none"]
    association_mode: Literal["geometry"]
    voxel_size_m: float = Field(gt=0)
    selection_scope: Literal["controlled_subset_not_scene_exhaustive"]
    additional_pose_applications: Literal[0]
    additional_axis_alignment_applications: Literal[0]
    unobserved_fields: list[StrictStr]
    observations: list[PointObservationReference] = Field(min_length=1)
    objects: list[FusedObject]

    @field_validator("dataset_id", "session_id", "map_version", "region_id", "observation_id",
                     "timestamp_source", "coordinate_basis")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("source identity and coordinate basis must be nonblank")
        return value

    @model_validator(mode="after")
    def evidence_linkage(self):
        if (self.status == "ok") != bool(self.objects):
            raise ValueError("status and object count disagree")
        ids = [item.observation_id for item in self.observations]
        frames = [item.frame_index for item in self.observations]
        if len(ids) != len(set(ids)) or len(frames) != len(set(frames)) or frames != sorted(frames):
            raise ValueError("observations require unique IDs and increasing frame indices")
        names = [obj.object_id for obj in self.objects]
        if len(names) != len(set(names)):
            raise ValueError("duplicate object ID")
        observations = {item.observation_id: item for item in self.observations}
        for obj in self.objects:
            if re.fullmatch(re.escape(self.session_id) + r"/track-\d{6}", obj.object_id) is None:
                raise ValueError("invalid session-local track ID")
            if obj.label != "unknown" or not set(obj.support_observation_ids).issubset(observations):
                raise ValueError("point-cloud objects require unknown semantics and known support")
            key = obj.object_id.rsplit("/", 1)[1]
            required = {self.fused_points_ref.path + "#" + key}
            for support in obj.support_observation_ids:
                ref = observations[support]
                required.update((ref.points_ref.path, ref.instance_mask_ref.path))
            if not required.issubset(obj.evidence_refs):
                raise ValueError("object lost its fused point key or source point/mask evidence")
        unknown = {"semantic_category", "color", "support", "graspable", "capture_time",
                   "robot_map_registration", "independent_metric_accuracy"}
        if set(self.unobserved_fields) != unknown or len(self.unobserved_fields) != len(unknown):
            raise ValueError("point-cloud source unknowns must be retained")
        return self
