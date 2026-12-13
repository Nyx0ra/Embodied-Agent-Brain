"""Read the native D3-619_v1 raw package without an instance/model contract.

This reader checks file/array and pose representation consistency. It does not
certify calibration, exposure, pixel registration, depth Z/range semantics or
world accuracy. No Stage/FusionSnapshot, projection or model is produced.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError


class D3InputError(ValueError):
    """Missing, inconsistent or unsupported native D3 input."""


@dataclass(frozen=True)
class D3FileEvidence:
    role: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class D3EvidenceLimits:
    """Unknowns cannot be promoted by adding an unverified manifest claim."""
    depth_quantity: Literal['unknown'] = field(default='unknown', init=False)
    rgb_exposure_time: None = field(default=None, init=False)
    depth_exposure_time: None = field(default=None, init=False)
    synchronization_error_bound_s: None = field(default=None, init=False)
    calibration_version: None = field(default=None, init=False)
    rgb_depth_registration_verified: None = field(default=None, init=False)
    camera_body_lidar_extrinsics_verified: None = field(default=None, init=False)
    world_zeroing_chain_verified: None = field(default=None, init=False)
    upstream_trajectory_hash_verified: Literal[False] = field(default=False, init=False)
    package_authenticity_verified: Literal[False] = field(default=False, init=False)


@dataclass(frozen=True)
class D3RawFrame:
    package_root: Path
    index: int
    record_id: str
    rgb: np.ndarray
    depth_raw: np.ndarray
    robot_mask: np.ndarray
    K: np.ndarray
    c2w: np.ndarray
    stamp_color: float
    interp_gap_s: float
    provider_valid_depth_ratio: float
    provider_pose_source: str
    provider_source_keyframes: str
    provider_slam_trajectory: str
    provider_slam_trajectory_sha256: str
    files: tuple[D3FileEvidence, ...]
    limits: D3EvidenceLimits = field(default_factory=D3EvidenceLimits, init=False)
    depth_unit: Literal['mm'] = field(default='mm', init=False)
    depth_scale_m: float = field(default=.001, init=False)
    depth_invalid_raw: int = field(default=0, init=False)
    camera_basis: Literal['opencv'] = field(default='opencv', init=False)
    pose_convention: Literal['c2w'] = field(default='c2w', init=False)
    robot_mask_meaning: str = field(default='255=robot body; 0=unmarked; not instance masks', init=False)
    time_basis: str = field(default='provider stamp_color; exposure unverified', init=False)
    pose_frame_claim: str = field(default='provider D3-619_v1 world/SLAM odom; zeroing chain unverified', init=False)

    @property
    def geometry_ready(self) -> Literal[False]:
        return False

    def require_geometry_ready(self) -> None:
        """Fail explicitly; correct mm units alone never establish metric geometry."""
        raise D3InputError(
            'geometry unavailable: unknown depth_quantity (Z/range), exposure, '
            'registration/calibration, synchronization and world/extrinsic chain'
        )


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise D3InputError(f'{name} must be a finite number, not bool/string')
    try:
        result = float(value)
    except OverflowError as exc:
        raise D3InputError(f'{name} must be representable as a finite number') from exc
    if not math.isfinite(result):
        raise D3InputError(f'{name} must be a finite number')
    return result


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise D3InputError(f'{name} must be nonempty text')
    return value


def _keys(value: object, expected: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise D3InputError(f'{name} keys must be exactly {sorted(expected)}')
    return value


def _json(data: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise D3InputError(f'duplicate JSON key: {key}')
            result[key] = value
        return result

    def nonfinite(value):
        raise D3InputError(f'nonfinite JSON: {value}')

    try:
        return json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite)
    except (ValueError, UnicodeError) as exc:
        raise D3InputError(f'manifest JSON invalid: {exc}') from exc


def _intrinsics(value: object, name: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 3 or any(not isinstance(r, list) or len(r) != 3 for r in value):
        raise D3InputError(f'{name} must be 3x3')
    k = np.array([[_number(x, name) for x in row] for row in value])
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or abs(k[0, 1]) > 1e-9 or abs(k[1, 0]) > 1e-9
            or not np.allclose(k[2], [0, 0, 1], rtol=0, atol=1e-9)
            or not 0 <= k[0, 2] < 1280 or not 0 <= k[1, 2] < 960):
        raise D3InputError(f'{name} invalid pinhole K')
    return k


def _manifest(data: bytes) -> tuple[dict, np.ndarray]:
    m = _keys(_json(data), {'source_keyframes', 'pose_source', 'slam_trajectory',
        'slam_trajectory_sha256', 'max_depth_m', 'frames', 'skipped', 'camera'}, 'manifest')
    for name in ['source_keyframes', 'pose_source', 'slam_trajectory']:
        _text(m[name], name)
    if m['pose_source'] != 'slam':
        raise D3InputError('pose_source must be the provider SLAM source')
    if not isinstance(m['slam_trajectory_sha256'], str) or not re.fullmatch(r'[0-9a-fA-F]{64}', m['slam_trajectory_sha256']):
        raise D3InputError('provider slam_trajectory_sha256 must be a SHA256 claim')
    if _number(m['max_depth_m'], 'max_depth_m') <= 0:
        raise D3InputError('max_depth_m must be positive; not a reader filtering rule')
    camera = _keys(m['camera'], {'K_undistorted', 'K_raw', 'D_raw', 'width', 'height'}, 'camera')
    if type(camera['width']) is not int or type(camera['height']) is not int or (camera['width'], camera['height']) != (1280, 960):
        raise D3InputError('camera dimensions must be 1280x960')
    k = _intrinsics(camera['K_undistorted'], 'K_undistorted')
    _intrinsics(camera['K_raw'], 'K_raw')
    if not isinstance(camera['D_raw'], list) or len(camera['D_raw']) != 8:
        raise D3InputError('camera D_raw must contain eight coefficients')
    for value in camera['D_raw']:
        _number(value, 'D_raw')
    if not isinstance(m['frames'], list) or len(m['frames']) != 483:
        raise D3InputError('native D3-619_v1 requires 483 frame entries')
    session = PurePosixPath(m['source_keyframes']).name
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}_\d{6}', session):
        raise D3InputError('source_keyframes must identify the native capture session')
    previous = -math.inf
    for index, item in enumerate(m['frames']):
        f = _keys(item, {'index', 'record_id', 'stamp_color', 'interp_gap_s', 'valid_depth_ratio'}, 'frame')
        if type(f['index']) is not int or f['index'] != index:
            raise D3InputError('frame index must be the ordered sequence 0..482')
        # Native v1 omitted source 000000. Output index 0 is source 000001.
        if f['record_id'] != f'{session}/{index+1:06d}':
            raise D3InputError('record_id does not match the native v1 index/source correspondence')
        stamp = _number(f['stamp_color'], 'stamp_color')
        if stamp <= 0 or stamp <= previous:
            raise D3InputError('stamp_color must be positive and strictly increasing')
        previous = stamp
        if _number(f['interp_gap_s'], 'interp_gap_s') < 0:
            raise D3InputError('interp_gap_s must be nonnegative; not a sync error bound')
        if not 0 <= _number(f['valid_depth_ratio'], 'valid_depth_ratio') <= 1:
            raise D3InputError('valid_depth_ratio must be within [0,1]')
    skipped = m['skipped']
    if (not isinstance(skipped, list) or len(skipped) != 1 or not isinstance(skipped[0], list)
            or len(skipped[0]) != 2 or skipped[0][0] != f'{session}/000000'):
        raise D3InputError('native v1 skipped/source correspondence invalid')
    _text(skipped[0][1], 'skipped reason')
    return m, k


def _config(data: bytes, k: np.ndarray) -> None:
    """Parse only the fixed, flat native camera config; no YAML dependency."""
    try:
        fields = {}
        for line in data.decode('utf8').splitlines():
            if not line.strip():
                continue
            key, value = line.strip().split(':', 1)
            if key in fields:
                raise ValueError('duplicate config key')
            fields[key] = value.strip()
        expected = {'dataset_name', 'camera_params', 'image_height', 'image_width', 'fx', 'fy', 'cx', 'cy', 'png_depth_scale', 'crop_edge'}
        if set(fields) != expected or fields['dataset_name'] != 'replica' or fields['camera_params']:
            raise ValueError('unsupported native config')
        for name, value in {'fx': k[0,0], 'fy': k[1,1], 'cx': k[0,2], 'cy': k[1,2],
            'image_width': 1280, 'image_height': 960, 'png_depth_scale': 1000, 'crop_edge': 0}.items():
            actual = float(fields[name])
            if not math.isfinite(actual) or abs(actual-value) > 1e-9:
                raise ValueError(f'{name} mismatch')
    except (ValueError, UnicodeError) as exc:
        raise D3InputError(f'config invalid: {exc}') from exc


def _table(data: bytes, columns: int, name: str) -> np.ndarray:
    try:
        lines = [line.split() for line in data.decode('utf8').splitlines() if line.strip() and not line.lstrip().startswith('#')]
        if len(lines) != 483 or any(len(line) != columns for line in lines):
            raise ValueError(f'expected 483 rows x {columns} columns')
        result = np.array(lines, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite pose data')
        return result
    except (ValueError, UnicodeError) as exc:
        raise D3InputError(f'{name} invalid: {exc}') from exc


def _poses(traj: bytes, tum: bytes, frames: list[dict]) -> np.ndarray:
    poses = _table(traj, 16, 'camera traj pose').reshape(483,4,4)
    r = poses[:,:3,:3]
    if (not np.allclose(poses[:,3,:], [0,0,0,1], rtol=0, atol=1e-9)
            or not np.allclose(np.swapaxes(r,1,2) @ r, np.eye(3), rtol=0, atol=1e-6)
            or not np.allclose(np.linalg.det(r), 1, rtol=0, atol=1e-6)):
        raise D3InputError('camera pose must be a finite proper homogeneous rigid transform')
    t = _table(tum, 8, 'camera traj_tum pose')
    if not np.allclose(t[:,0], [f['stamp_color'] for f in frames], rtol=0, atol=1e-6):
        raise D3InputError('camera TUM timestamp/frame correspondence mismatch')
    q = t[:,4:8]
    norms = np.linalg.norm(q, axis=1)
    if not np.allclose(norms, 1, rtol=0, atol=2e-6):
        raise D3InputError('camera TUM pose quaternion is not unit length')
    x,y,z,w = (q / norms[:,None]).T
    qr = np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                   2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                   2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(483,3,3)
    if (not np.allclose(poses[:,:3,3], t[:,1:4], rtol=0, atol=1e-6)
            or not np.allclose(r, qr, rtol=0, atol=3e-6)):
        raise D3InputError('camera pose traj/TUM frame correspondence mismatch')
    return poses


def _image(data: bytes, role: str, shape: tuple, dtype: type, mode: str, fmt: str) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as im:
            if im.size != (1280,960) or im.mode != mode or im.format != fmt:
                raise D3InputError(f'{role} must be native 1280x960 {mode} {fmt}')
            im.load()
            a = np.array(im)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise D3InputError(f'{role} image invalid: {exc}') from exc
    if a.shape != shape or a.dtype != dtype:
        raise D3InputError(f'{role} shape/dtype mismatch')
    return a


def load_d3_frame(dataset_root: str | Path, index: int) -> D3RawFrame:
    """Read output index 0..482 from a native package root (not its RGB-D subdir).

    Fixed filenames and native source offsets are checked. Eight file hashes
    identify the bytes actually read, not archive authenticity. Upstream /mnt
    paths and their SHA claim are returned as provider provenance only. They are
    never opened. No other-day robot trajectory or cached model mask is read.
    """
    if type(index) is not int or not 0 <= index < 483:
        raise D3InputError('index must be an integer in 0..482 (not bool/string)')
    try:
        root = Path(dataset_root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError('not a directory')
    except (OSError, ValueError, TypeError) as exc:
        raise D3InputError(f'package root missing/invalid: {exc}') from exc
    evidence = []

    def read(relative: str, role: str) -> bytes:
        try:
            path = (root/relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('file must remain inside package root')
            data = path.read_bytes()
        except (OSError, ValueError) as exc:
            raise D3InputError(f'{role} missing/invalid: {relative}: {exc}') from exc
        if not data:
            raise D3InputError(f'{role} missing content: {relative}')
        evidence.append(D3FileEvidence(role, path, sha256(data).hexdigest()))
        return data

    base = 'rgbd_conceptgraphs/'
    m, k = _manifest(read(base+'manifest.json','manifest'))
    read('README.md','provider_readme')
    _config(read(base+'replica_config.yaml','camera_config'), k)
    poses = _poses(read(base+'traj.txt','camera_c2w'), read(base+'traj_tum.txt','camera_tum'), m['frames'])
    rgb = _image(read(base+f'results/frame{index:06d}.jpg','rgb'), 'RGB', (960,1280,3), np.uint8, 'RGB', 'JPEG')
    depth = _image(read(base+f'results/depth{index:06d}.png','depth_raw'), 'depth', (960,1280), np.uint16, 'I;16', 'PNG')
    mask = _image(read(base+f'results/mask{index:06d}.png','robot_mask'), 'mask', (960,1280), np.uint8, 'L', 'PNG')
    if not np.isin(mask, [0,255]).all():
        raise D3InputError('robot mask must use only 0/255; not an instance label map')
    pose = poses[index].copy()
    for a in (rgb, depth, mask, k, pose):
        a.setflags(write=False)
    f = m['frames'][index]
    return D3RawFrame(
        package_root=root, index=index, record_id=f['record_id'], rgb=rgb,
        depth_raw=depth, robot_mask=mask, K=k, c2w=pose,
        stamp_color=float(f['stamp_color']), interp_gap_s=float(f['interp_gap_s']),
        provider_valid_depth_ratio=float(f['valid_depth_ratio']),
        provider_pose_source=m['pose_source'], provider_source_keyframes=m['source_keyframes'],
        provider_slam_trajectory=m['slam_trajectory'],
        provider_slam_trajectory_sha256=m['slam_trajectory_sha256'], files=tuple(evidence),
    )
