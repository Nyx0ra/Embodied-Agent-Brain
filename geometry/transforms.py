"""
geometry/transforms.py -- 严谨的 3D 几何与坐标系链式仿射变换模块
严格遵循 Spec 4.1 约定与 M2 裁令 NAIG-ORDER-PERCEPTION-2026-A01:
- 严禁“碰运气试凑”坐标系正负号
- 显式声明外参的相机基底/方向；旧默认保留 OpenCV -> OpenGL -> 外参世界系
- 确保 SE(3) 刚体变换正交性 (det(R) = 1, R^T R = I) 与保距性
"""
from typing import Union, List
import numpy as np


def validate_se3_matrix(t_mat: np.ndarray, tol: float = 1e-5) -> bool:
    """
    校验 4x4 变换矩阵是否严格属于 SE(3) 特殊欧式群:
    1. 形状为 (4, 4)
    2. 最后一行必须为 [0, 0, 0, 1]
    3. 旋转分量 R 必须满足正交群 SO(3): R^T R = I, det(R) = 1
    """
    t_mat = np.asarray(t_mat, dtype=np.float64)
    if not np.isfinite(t_mat).all():
        raise ValueError("SE(3) matrix must contain finite values")
    if t_mat.shape != (4, 4):
        raise ValueError(f"变换矩阵形状必须为 (4, 4)，当前为 {t_mat.shape}")

    if not np.allclose(t_mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol):
        raise ValueError(f"SE(3) 矩阵第四行必须为 [0, 0, 0, 1]，当前为 {t_mat[3, :]}")

    R = t_mat[:3, :3]
    # 正交性检查 R^T R = I
    ortho_diff = np.max(np.abs(R.T @ R - np.eye(3)))
    if ortho_diff > tol:
        raise ValueError(f"旋转矩阵违反正交性约束 R^T R = I, 最大偏差: {ortho_diff:.2e}")

    # 行列式必须为 +1 (右手系，非反射)
    det = np.linalg.det(R)
    if not np.isclose(det, 1.0, atol=tol):
        raise ValueError(f"旋转矩阵行列式必须为 1.0 (右手系)，当前 det(R) = {det:.6f}")

    return True


def opencv_to_opengl(pts_cv: np.ndarray) -> np.ndarray:
    """
    将点云从 OpenCV 相机系转换为 OpenGL 相机系:
    - OpenCV: X 右, Y 下, Z 前
    - OpenGL: X 右, Y 上, Z 后 (P_gl = P_cv * diag(1, -1, -1))

    参数:
        pts_cv: (N, 3) 相机系点云坐标
    返回:
        (N, 3) OpenGL 坐标系点云
    """
    pts = np.asarray(pts_cv, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError(f"点云最后一维必须为 3，当前形状: {pts.shape}")

    pts_gl = pts.copy()
    pts_gl[:, 1] *= -1.0
    pts_gl[:, 2] *= -1.0
    return pts_gl


def opengl_to_opencv(pts_gl: np.ndarray) -> np.ndarray:
    """
    OpenGL 相机系转回 OpenCV 相机系 (互逆变换，同样乘以 diag(1, -1, -1))
    """
    return opencv_to_opengl(pts_gl)


def _apply_camera_pose(pts_cv, pose, *, camera_convention, pose_convention):
    """Apply a caller-validated pose; camera_convention is its camera basis.

    Input points are OpenCV optical XYZ. The pose defines the world frame;
    this operation does not infer gravity alignment or robot registration.
    """
    if camera_convention not in ("opencv", "opengl"):
        raise ValueError("camera_convention must be opencv or opengl")
    if pose_convention not in ("c2w", "w2c"):
        raise ValueError("pose_convention must be c2w or w2c")
    points = np.asarray(pts_cv, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be finite Nx3 OpenCV coordinates")
    points = opencv_to_opengl(points) if camera_convention == "opengl" else points
    world_from_camera = np.linalg.inv(pose) if pose_convention == "w2c" else pose
    return points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def transform_camera_to_world(
    pts_cam: Union[np.ndarray, List[List[float]]],
    t_world_cam: Union[np.ndarray, List[float]],
    *, camera_convention: str = "opengl", pose_convention: str = "c2w",
) -> np.ndarray:
    """Transform OpenCV optical points using an explicitly declared pose.

    camera_convention names the POSE's camera axes, not the input point axes.
    Legacy defaults remain OpenGL c2w: flip Y/Z then apply R,t. For OpenCV
    c2w (e.g. a source declaring that basis), pass camera_convention="opencv";
    no flip is applied. A w2c pose is inverted before use. A pose alone cannot
    establish ROS/world gravity alignment or certify real calibration.
    """
    pts = np.asarray(pts_cam, dtype=np.float64)
    single_point = pts.ndim == 1
    if single_point:
        pts = pts.reshape(1, -1)
    t_mat = np.asarray(t_world_cam, dtype=np.float64).reshape(4, 4)
    validate_se3_matrix(t_mat)
    result = _apply_camera_pose(pts, t_mat, camera_convention=camera_convention,
                                pose_convention=pose_convention)
    return result[0] if single_point else result
