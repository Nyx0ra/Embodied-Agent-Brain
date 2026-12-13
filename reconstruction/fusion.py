"""Deterministic visible-point voxel fusion and per-frame association."""
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from geometry.transforms import _apply_camera_pose

from reconstruction.inclusion import (
    MIN_TOPOLOGY_WITNESSES,
    associate_inclusion,
    confirms_tentative,
    has_consistent_fragment_topology,
)


def validate_pose(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (4, 4) or not np.isfinite(p).all() or not np.allclose(p[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("invalid c2w SE3")
    r = p[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1, atol=1e-4):
        raise ValueError("invalid c2w rotation")
    return p


def backproject(depth, mask, k, pose, scale, *, camera_convention="opencv", pose_convention="c2w"):
    """Backproject optical depth using the pose's declared camera basis/direction.

    Legacy OpenCV c2w defaults are retained for existing replay consumers.
    This is a mathematical convention, not calibration/registration evidence.
    """
    d = np.asarray(depth)
    m = np.asarray(mask)
    K = np.asarray(k, float)
    p = validate_pose(pose)
    if d.ndim != 2 or m.shape != d.shape or m.dtype != bool or d.dtype != np.uint16:
        raise ValueError("depth/mask shape or encoding invalid")
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0,0] <= 0 or K[1,1] <= 0 or not np.allclose(K[2], [0,0,1]) or not np.isclose(K[0,1], 0) or not np.isclose(K[1,0], 0) or not np.isclose(scale, .001):
        raise ValueError("K or depth scale invalid")
    y, x = np.nonzero(m & (d > 0))
    z = d[y, x].astype(float) * scale
    cam = np.column_stack(((x-K[0,2])*z/K[0,0], (y-K[1,2])*z/K[1,1], z))
    return _apply_camera_pose(cam, p, camera_convention=camera_convention,
                              pose_convention=pose_convention)


@dataclass
class Observation3D:
    observation_id: str
    local_id: int
    label: str
    points_world: np.ndarray
    appearance: np.ndarray | None
    evidence_refs: list[str]
    frame_index: int

    def __post_init__(self):
        self.points_world = np.asarray(self.points_world, float)
        if self.points_world.ndim != 2 or self.points_world.shape[1] != 3 or not np.isfinite(self.points_world).all():
            raise ValueError("points_world must be finite Nx3")
        if (type(self.observation_id) is not str or not self.observation_id.strip()
                or type(self.label) is not str or not self.label.strip()
                or type(self.local_id) is not int or self.local_id < 0
                or type(self.frame_index) is not int or self.frame_index < 0
                or type(self.evidence_refs) is not list or not self.evidence_refs
                or any(type(ref) is not str or not ref.strip() for ref in self.evidence_refs)):
            raise ValueError("invalid observation metadata")
        if self.appearance is not None:
            self.appearance = np.asarray(self.appearance, float)
            if self.appearance.ndim != 1 or not np.isfinite(self.appearance).all() or not np.isclose(np.linalg.norm(self.appearance), 1):
                raise ValueError("appearance must be finite normalized vector")


@dataclass
class Track:
    object_id: str
    label: str
    points: dict = field(default_factory=dict)
    support: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    support_point_count: int = 0
    appearance: np.ndarray | None = None

    def centroid(self):
        return np.mean(np.stack(list(self.points.values())), axis=0)


def _voxelize(points, voxel_size):
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.floor(points / voxel_size)
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) >= 2**62):
        raise ValueError("point exceeds voxel index range")
    keys = scaled.astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return keys, np.sort(first)


@dataclass(frozen=True)
class _PointCandidate:
    observation: Observation3D
    voxel_keys: np.ndarray
    first_indices: np.ndarray

    @property
    def representatives(self):
        return self.observation.points_world[self.first_indices]


class FusionEngine:
    def __init__(self, session_id, mode, voxel_size=.02, max_distance=.35, rgb_gate=.8,
                 max_voxels=20000, max_objects=32, max_frames=128):
        if mode not in ("none", "geometry", "geometry_rgb", "geometry_inclusion") or not session_id:
            raise ValueError("invalid mode/session")
        if not np.isfinite([voxel_size, max_distance, rgb_gate]).all() or voxel_size <= 0 or max_distance <= 0 or not 0 <= rgb_gate <= 1:
            raise ValueError("invalid fusion parameters")
        if any(type(x) is not int or x <= 0 for x in (max_voxels, max_objects, max_frames)):
            raise ValueError("capacity limits must be positive integers")
        self.session_id, self.mode, self.voxel_size = session_id, mode, voxel_size
        self.max_distance, self.rgb_gate = max_distance, rgb_gate
        self.max_voxels, self.max_objects, self.max_frames = max_voxels, max_objects, max_frames

    def run(self, frames):
        if len(frames) > self.max_frames:
            raise ValueError("frame capacity exceeded")
        tracks, assignments = [], []
        previous_frame_index = -1
        seen_observation_ids = set()
        pending = {}
        for frame in frames:
            if not frame:
                pending = {}
                continue
            if len({(o.observation_id, o.local_id) for o in frame}) != len(frame) or len({o.frame_index for o in frame}) != 1:
                raise ValueError("duplicate or mixed-frame observations")
            frame_index = frame[0].frame_index
            frame_id = frame[0].observation_id
            if len({o.observation_id for o in frame}) != 1 or frame_index <= previous_frame_index or frame_id in seen_observation_ids:
                raise ValueError("frame IDs/indices must be unique and increasing")
            previous_frame_index = frame_index
            seen_observation_ids.add(frame_id)
            if self.mode == "geometry_inclusion":
                pending = self._include_frame(frame, tracks, pending, assignments)
                continue
            if self.mode == "geometry_rgb" and any(o.appearance is None for o in frame):
                raise ValueError("geometry_rgb requires appearance")
            dims = {len(o.appearance) for o in frame if o.appearance is not None}
            if self.mode == "geometry_rgb" and (len(dims) != 1 or any(t.appearance is not None and len(t.appearance) not in dims for t in tracks)):
                raise ValueError("appearance dimensions differ")
            candidates = [(i, o) for i, o in enumerate(frame) if len(o.points_world)]
            previous = len(tracks)
            matched = {}
            metrics = {}
            ambiguous = set()
            feasible_counts = {}
            if self.mode != "none" and candidates and previous:
                costs = np.full((len(candidates), previous), 1e6)
                track_centers = [track.centroid() for track in tracks]
                for row, (_, obs) in enumerate(candidates):
                    center = obs.points_world.mean(axis=0)
                    for j, track in enumerate(tracks):
                        if obs.label != track.label:
                            continue
                        distance = np.linalg.norm(center-track_centers[j])
                        if distance > self.max_distance:
                            continue
                        similarity = None
                        if self.mode == "geometry_rgb":
                            similarity = float(np.dot(obs.appearance, track.appearance))
                            if similarity < self.rgb_gate:
                                continue
                        costs[row, j] = distance
                        metrics[(row, j)] = (float(distance), similarity)
                for row in range(len(candidates)):
                    feasible = np.flatnonzero(costs[row] < 1e6)
                    feasible_counts[candidates[row][0]] = len(feasible)
                    if len(feasible) > 1:
                        ordered = np.sort(costs[row, feasible])
                        if np.isclose(ordered[0], ordered[1], atol=1e-9, rtol=0):
                            ambiguous.add(candidates[row][0])
                            costs[row, :] = 1e6
                rows, cols = linear_sum_assignment(costs)
                matched = {candidates[r][0]: c for r, c in zip(rows, cols) if costs[r,c] < 1e6}
            for row, (i, obs) in enumerate(candidates):
                metadata = {"observation_id": obs.observation_id, "local_id": obs.local_id,
                            "frame_index": obs.frame_index}
                track_index = matched.get(i)
                if track_index is not None:
                    track = tracks[track_index]
                    distance, similarity = metrics[(row, track_index)]
                else:
                    track = self._new_track(tracks, obs.label)
                    distance, similarity = None, None
                self._write_observation(track, _PointCandidate(obs, *_voxelize(obs.points_world, self.voxel_size)))
                assignments.append({**metadata, "object_id": track.object_id,
                                    "association": "matched" if track_index is not None else "ambiguous" if i in ambiguous else "new",
                                    "distance_m": distance, "rgb_cosine_similarity": similarity,
                                    "feasible_candidate_count": feasible_counts.get(i, 0)})
        return tracks, assignments

    def _new_track(self, tracks, label):
        if len(tracks) >= self.max_objects:
            raise ValueError("object capacity exceeded")
        track = Track(f"{self.session_id}/track-{len(tracks)+1:06d}", label)
        tracks.append(track)
        return track

    def _write_observation(self, track, candidate):
        obs = candidate.observation
        for first in candidate.first_indices:
            key = tuple(candidate.voxel_keys[first])
            if key not in track.points and len(track.points) >= self.max_voxels:
                raise ValueError("voxel capacity exceeded")
            track.points.setdefault(key, obs.points_world[first].copy())
        track.support_point_count += len(obs.points_world)
        if obs.observation_id not in track.support:
            track.support.append(obs.observation_id)
        track.evidence.extend(obs.evidence_refs)
        if obs.appearance is not None:
            vec = obs.appearance if track.appearance is None else track.appearance + obs.appearance
            track.appearance = vec / np.linalg.norm(vec)

    def _buffer_observation(self, pending, candidate, row):
        obs = candidate.observation
        footprint = (obs.label, frozenset(map(tuple, candidate.voxel_keys[candidate.first_indices])))
        duplicate = pending.get(footprint)
        if duplicate is not None:
            row.update(association="tentative", tentative_id=duplicate[0][1]["tentative_id"])
            duplicate.append((candidate, row))
        elif len(candidate.first_indices) > self.max_voxels or len(pending) >= self.max_objects:
            row.update(association="unknown", unknown_reason="tentative_capacity")
        else:
            row.update(association="tentative", tentative_id=f"{self.session_id}/tentative-{obs.frame_index}-{obs.local_id}")
            pending[footprint] = [(candidate, row)]

    def _include_frame(self, frame, tracks, pending, assignments):
        if any(o.appearance is not None for o in frame):
            raise ValueError("geometry_inclusion requires point-only observations")
        candidates = [_PointCandidate(o, *_voxelize(o.points_world, self.voxel_size)) for o in frame]
        confirmed_count = len(tracks)
        pending_tracks = list(pending.values())
        pending_seeds = [group[0] for group in pending_tracks]
        history_points = [(t.label, np.stack(list(t.points.values()))) for t in tracks]
        history_points.extend((c.observation.label, c.representatives) for c, _ in pending_seeds)
        history_ids = [{"object_id": t.object_id} for t in tracks]
        history_ids.extend({"object_id": None, "tentative_id": row["tentative_id"]} for _, row in pending_seeds)
        decisions = associate_inclusion(
            [(i, c.observation.label, c.representatives) for i, c in enumerate(candidates)], history_points,
            confirmed_count=confirmed_count, voxel_size=self.voxel_size, max_distance=self.max_distance,
        )
        following, matched = {}, defaultdict(list)
        for i, candidate in enumerate(candidates):
            obs = candidate.observation
            decision = decisions[i]
            match = decision.match
            row = {"observation_id": obs.observation_id, "local_id": obs.local_id,
                   "frame_index": obs.frame_index, "object_id": None, "admitted_at_frame_index": None,
                   "distance_m": match.envelope_distance_m if match is not None else None,
                   "rgb_cosine_similarity": None, "feasible_candidate_count": sum(p.eligible for p in decision.pairs),
                   "history_support": [{**asdict(p), **history_ids[p.track_index]} for p in decision.pairs]}
            assignments.append(row)
            if decision.unknown_reason is not None:
                row.update(association="unknown", unknown_reason=decision.unknown_reason)
            elif match is None:
                self._buffer_observation(following, candidate, row)
            else:
                matched[match.track_index].append((candidate, row))

        weak_parts = [c.representatives for i, c in enumerate(candidates)
                      if len(c.first_indices) >= MIN_TOPOLOGY_WITNESSES
                      and decisions[i].unknown_reason in ("insufficient_support", "weak_surface_support")]
        for index, current in sorted(matched.items()):
            confirmed = index < confirmed_count
            prior_group = [] if confirmed else pending_tracks[index - confirmed_count]
            parts = [candidate.representatives for candidate, _ in current]
            if not has_consistent_fragment_topology(parts, history_points[index][1], weak_parts,
                                                    voxel_size=self.voxel_size, max_distance=self.max_distance):
                reason = "topology_ambiguous_confirmed" if confirmed else "topology_ambiguous_tentative"
                for _, row in [*prior_group, *current]:
                    row.update(association="unknown", unknown_reason=reason)
                continue
            if confirmed:
                track = tracks[index]
                for candidate, row in current:
                    self._write_observation(track, candidate)
                    row.update(association="matched", object_id=track.object_id,
                               admitted_at_frame_index=frame[0].frame_index)
                continue

            # Only the prior frame's seed can be confirmed. Connected pieces
            # from the same new view supply one observation of its union.
            prior, prior_row = prior_group[0]
            points = np.concatenate(parts)
            _, first = _voxelize(points, self.voxel_size)
            if not confirms_tentative(prior.representatives, points[first],
                                      voxel_size=self.voxel_size, max_distance=self.max_distance):
                for candidate, row in current:
                    self._buffer_observation(following, candidate, row)
                continue
            track = self._new_track(tracks, prior.observation.label)
            for candidate, row in [*prior_group, *current]:
                self._write_observation(track, candidate)
                row.update(association="promoted", object_id=track.object_id, tentative_id=prior_row["tentative_id"],
                           admitted_at_frame_index=frame[0].frame_index)
        return following
