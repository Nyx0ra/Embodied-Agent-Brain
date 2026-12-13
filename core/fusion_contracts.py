"""Independent S7 session-local fusion delivery contract."""
from math import isfinite
from typing import Literal
from pydantic import ConfigDict, Field, StrictStr, field_validator, model_validator
from core.stage_contracts import StageObject
from pydantic import BaseModel


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ObservationReference(_Strict):
    observation_id: StrictStr
    frame_index: int = Field(ge=0)
    observed_at_ns: None = Field(...)
    rgb_ref: StrictStr
    depth_ref: StrictStr
    mask_ref: StrictStr
    pose_ref: StrictStr

    @field_validator("observation_id", "rgb_ref", "depth_ref", "mask_ref", "pose_ref")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reference must be nonblank")
        return value


class FusedObject(StageObject):
    support_observation_ids: list[StrictStr] = Field(min_length=1)
    support_point_count: int = Field(gt=0)
    voxel_count: int = Field(gt=0)

    @field_validator("support_observation_ids")
    @classmethod
    def valid_support(cls, values: list[str]) -> list[str]:
        if any(not x.strip() for x in values) or len(values) != len(set(values)):
            raise ValueError("support IDs must be nonblank and unique")
        return values

    @model_validator(mode="after")
    def count_consistency(self):
        if self.voxel_count > self.support_point_count:
            raise ValueError("voxel_count exceeds support_point_count")
        return self


class FusedSnapshot(_Strict):
    schema_version: Literal["fusion.v1"]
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
    source_kind: Literal["public_rendered_manual_mask"]
    identity_scope: Literal["session_local"]
    status: Literal["ok", "empty", "no_valid_depth"]
    calibration_id: StrictStr
    calibration_source: StrictStr
    pose_source: StrictStr
    calibration_status: Literal["dataset_reference"]
    geometry_scope: Literal["observed_surface_only"]
    feature_kind: Literal["none", "rgb_histogram_v1"]
    association_mode: Literal["none", "geometry", "geometry_rgb"]
    voxel_size_m: float = Field(gt=0)
    observations: list[ObservationReference] = Field(min_length=1)
    objects: list[FusedObject]

    @field_validator("dataset_id", "session_id", "map_version", "region_id", "observation_id",
                     "timestamp_source", "calibration_id", "calibration_source", "pose_source")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field must be nonblank")
        return value

    @model_validator(mode="after")
    def consistent(self):
        if not isfinite(self.voxel_size_m):
            raise ValueError("invalid voxel size")
        if (self.status == "ok") != bool(self.objects):
            raise ValueError("status and object count disagree")
        if (self.association_mode == "geometry_rgb") != (self.feature_kind == "rgb_histogram_v1"):
            raise ValueError("feature kind and mode disagree")
        ids = [x.observation_id for x in self.observations]
        indices = [x.frame_index for x in self.observations]
        if len(ids) != len(set(ids)) or len(indices) != len(set(indices)) or indices != sorted(indices):
            raise ValueError("observations must have unique IDs and increasing indices")
        names = [x.object_id for x in self.objects]
        if len(names) != len(set(names)):
            raise ValueError("duplicate object ID")
        import re
        for obj in self.objects:
            if re.fullmatch(re.escape(self.session_id) + r"/track-\d{6}", obj.object_id) is None:
                raise ValueError("invalid track ID")
            if not set(obj.support_observation_ids).issubset(ids):
                raise ValueError("object references unknown observation")
        return self
