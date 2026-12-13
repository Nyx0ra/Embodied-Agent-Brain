"""Automatic XYZ/overlapping-mask offline source declarations.

File/array authenticity is checked by the fixed source adapter. This contract
checks full-batch linkage; it provides no semantic identity or execution grant.
"""
import re
from typing import Literal
from pydantic import ConfigDict, Field, StrictStr, field_validator, model_validator
from core.fusion_contracts import FusedObject, _Strict
from core.point_fusion_contracts import SourceFile

VERSION = 'automatic-point-replay.v1'
UNOBSERVED = {'semantic_category', 'color', 'support', 'graspable', 'capture_time',
              'robot_map_registration', 'independent_metric_accuracy', 'physical_identity'}

class AutomaticPointObservation(_Strict):
    observation_id: StrictStr = Field(min_length=1)
    frame_index: int = Field(ge=0)
    observed_at_ns: None = Field(...)
    source_npz: SourceFile
    points_shape: tuple[int, int] = Field(strict=False)
    points_dtype: Literal['float32_le']
    masks_shape: tuple[int, int] = Field(strict=False)
    masks_dtype: Literal['bool']
    scores_shape: tuple[int] = Field(strict=False)
    scores_dtype: Literal['float32_le']
    point_order_basis: StrictStr = Field(min_length=1)
    points_sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')
    masks_sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')
    scores_sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')

    @model_validator(mode='after')
    def formats(self):
        n, columns = self.points_shape
        m, mask_n = self.masks_shape
        if n <= 0 or columns != 3 or m <= 0 or mask_n != n or self.scores_shape != (m,):
            raise ValueError('automatic source requires XYZ Nx3, bool MxN and original M scores')
        return self

class AutomaticCandidate(_Strict):
    observation_id: StrictStr
    frame_index: int = Field(ge=0)
    row_index: int = Field(ge=0)
    object_id: StrictStr
    mask_point_count: int = Field(ge=0)
    score: float
    row_sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')
    association: Literal['new', 'matched']
    distance_m: float | None = Field(ge=0)
    feasible_candidate_count: int = Field(ge=0)

class AutomaticPointReplaySnapshot(_Strict):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False, revalidate_instances='always')
    schema_version: Literal['automatic-point-replay.v1']
    dataset_id: StrictStr
    session_id: StrictStr
    map_version: StrictStr
    region_id: StrictStr
    observation_id: StrictStr
    observed_at_ns: None = Field(...)
    time_basis: Literal['unknown']
    timestamp_source: StrictStr
    coordinate_frame: Literal['dataset_source_unregistered']
    length_unit: Literal['m']
    source_kind: Literal['real_dataset_automatic_point_candidates']
    identity_scope: Literal['program_track_not_physical_identity']
    status: Literal['ok']
    coordinate_basis: StrictStr
    coordinate_source_refs: list[SourceFile] = Field(min_length=1)
    input_lineage_refs: list[SourceFile] = Field(min_length=1)
    fused_points_ref: SourceFile
    geometry_scope: Literal['observed_surface_only']
    feature_kind: Literal['none']
    association_mode: Literal['geometry']
    voxel_size_m: float = Field(gt=0)
    selection_scope: Literal['all_native_fixed_batch_candidates']
    native_rgb: Literal[False]
    offline_replay_only: Literal[True]
    geometry_ready: Literal[False]
    robot_execution_authorized: Literal[False]
    API_execution_authorized: Literal[False]
    additional_pose_applications: Literal[0]
    additional_axis_alignment_applications: Literal[0]
    unobserved_fields: list[StrictStr]
    observations: list[AutomaticPointObservation] = Field(min_length=1)
    candidate_rows: list[AutomaticCandidate] = Field(min_length=1)
    candidate_count: int = Field(gt=0)
    program_track_count: int = Field(gt=0)
    objects: list[FusedObject] = Field(min_length=1)

    @field_validator('native_rgb', 'offline_replay_only', 'geometry_ready',
                     'robot_execution_authorized', 'API_execution_authorized', mode='before')
    @classmethod
    def original_boolean(cls, value):
        if type(value) is not bool: raise ValueError('automatic source flags require original booleans')
        return value

    @field_validator('additional_pose_applications', 'additional_axis_alignment_applications', mode='before')
    @classmethod
    def original_count(cls, value):
        if type(value) is not int: raise ValueError('transform application counts require original integers')
        return value

    @field_validator('dataset_id', 'session_id', 'map_version', 'region_id', 'observation_id', 'timestamp_source', 'coordinate_basis')
    @classmethod
    def nonblank(cls, value):
        if not value.strip(): raise ValueError('automatic source identity/basis must be nonblank')
        return value

    @model_validator(mode='after')
    def full_batch(self):
        observations = {o.observation_id: o for o in self.observations}
        frames = [o.frame_index for o in self.observations]
        if len(observations) != len(self.observations) or frames != sorted(set(frames)):
            raise ValueError('automatic observations require unique IDs and ordered frames')
        objects = {o.object_id: o for o in self.objects}
        if len(objects) != len(self.objects) or self.program_track_count != len(objects) or self.candidate_count != len(self.candidate_rows):
            raise ValueError('automatic full candidate/track counts disagree')
        keys = [(r.observation_id, r.row_index) for r in self.candidate_rows]
        expected = {(o.observation_id, i) for o in self.observations for i in range(o.masks_shape[0])}
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError('automatic source lost, duplicated or added a native candidate row')
        if {r.object_id for r in self.candidate_rows} != set(objects):
            raise ValueError('candidate mapping and program tracks disagree')
        for row in self.candidate_rows:
            obs = observations[row.observation_id]
            if row.frame_index != obs.frame_index or row.mask_point_count > obs.points_shape[0]:
                raise ValueError('candidate frame/point domain mismatch')
        for obj in self.objects:
            if re.fullmatch(re.escape(self.session_id)+r'/track-\d{6}', obj.object_id) is None or obj.label != 'unknown':
                raise ValueError('automatic objects require unknown semantics and original program IDs')
            rows = [r for r in self.candidate_rows if r.object_id == obj.object_id]
            support = list(dict.fromkeys(r.observation_id for r in rows))
            if obj.support_observation_ids != support or obj.support_point_count != sum(r.mask_point_count for r in rows):
                raise ValueError('automatic track support differs from its complete candidate mapping')
            required = {self.fused_points_ref.path+'#'+obj.object_id}
            required.update(observations[s].source_npz.path for s in support)
            if not required.issubset(obj.evidence_refs):
                raise ValueError('automatic source point evidence is missing')
        if len(self.unobserved_fields) != len(UNOBSERVED) or set(self.unobserved_fields) != UNOBSERVED:
            raise ValueError('automatic source unknowns were changed')
        return self
