"""
tests/test_geometry.py -- 三维几何变换与反投影数理严谨性断言测试
依据 M2 架构裁令 NAIG-ORDER-PERCEPTION-2026-A01 终局规范:
- 断言 SE(3) 刚体变换正交性: det(R) = 1.0 +- 1e-6, R^T R = I
- 断言保距性: ||T(p1) - T(p2)|| = ||p1 - p2|| (彻底封死物体尺寸变形漏洞)
- 断言深度硬截断掩膜 d in [0.3m, 8.0m] 及有效性
- 断言 AABB 全尺寸计算与分位数去噪
"""
import pytest
import numpy as np
from scipy.spatial.transform import Rotation

from geometry.transforms import (
    validate_se3_matrix,
    opencv_to_opengl,
    opengl_to_opencv,
    transform_camera_to_world
)
from geometry.backprojection import (
    filter_depth_mask,
    backproject_pixels_to_camera,
    compute_aabb_extent_and_center
)


def test_se3_orthogonality_and_distance_preservation():
    """
    数学严谨性测试 1: 验证 SE(3) 正交性与保距性
    det(R) = 1.0 +- 1e-6, R^T R = I, ||T(p1) - T(p2)|| = ||p1 - p2||
    """
    # 随机生成一个三维旋转与平移
    rng = np.random.RandomState(42)
    rot = Rotation.from_euler('zyx', [30, 45, 60], degrees=True)
    R = rot.as_matrix()
    t = np.array([1.5, -2.0, 0.8])

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    # 1. 检验 SE(3) 正交性
    assert validate_se3_matrix(T) is True
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)

    # 2. 检验保距性: 生成两组随机空间点
    p1 = rng.uniform(-5.0, 5.0, size=(10, 3))
    p2 = rng.uniform(-5.0, 5.0, size=(10, 3))
    dist_original = np.linalg.norm(p1 - p2, axis=-1)

    # 经过 transform_camera_to_world 刚体变换
    p1_trans = transform_camera_to_world(p1, T)
    p2_trans = transform_camera_to_world(p2, T)
    dist_transformed = np.linalg.norm(p1_trans - p2_trans, axis=-1)

    # 断言距离严格不变 (误差 < 1e-6m)
    assert np.allclose(dist_original, dist_transformed, atol=1e-6)
    print("\n[PASS] SE(3) 刚体变换正交性与欧式距离保距性严格成立！")


def test_invalid_se3_matrix_raises_error():
    """
    测试 2: 检验非 SE(3) 矩阵（如带反射、尺度缩放、非零剪切）被严格拦截
    """
    # 反射矩阵 det(R) = -1
    T_reflect = np.eye(4)
    T_reflect[0, 0] = -1.0
    with pytest.raises(ValueError, match="旋转矩阵行列式必须为 1.0"):
        validate_se3_matrix(T_reflect)

    # 缩放矩阵 (尺度不为 1)
    T_scale = np.eye(4) * 2.0
    with pytest.raises(ValueError):
        validate_se3_matrix(T_scale)


def test_opencv_opengl_involution():
    """
    测试 3: 验证 OpenCV <-> OpenGL 互逆对合性质: f(f(p)) = p
    """
    p = np.array([[1.0, 2.0, 3.0], [-0.5, 1.2, 4.0]])
    p_gl = opencv_to_opengl(p)
    assert np.allclose(p_gl, [[1.0, -2.0, -3.0], [-0.5, -1.2, -4.0]])
    p_rec = opengl_to_opencv(p_gl)
    assert np.allclose(p, p_rec)


def test_depth_hard_mask_filtering():
    """
    测试 4: 验证有效深度硬截断掩膜 d in [0.3m, 8.0m]，严格剔除 0、NaN、Inf 与超限值
    """
    depths = np.array([0.0, 0.25, 0.30, 1.5, 7.99, 8.0, 8.05, -1.0, np.nan, np.inf])
    mask = filter_depth_mask(depths, d_min=0.3, d_max=8.0)

    # 只有索引 2, 3, 4, 5 (0.30, 1.5, 7.99, 8.0) 有效
    expected = [False, False, True, True, True, True, False, False, False, False]
    assert np.array_equal(mask, expected)


def test_aabb_full_extent_formula():
    """
    测试 5: 验证 AABB 全尺寸计算与 1%~99% 分位数去噪
    断言: e = p_hi - p_lo (严格满足 e_i > 0 且消除飞点)
    """
    # 构造在 [1.0, 2.0] x [0.0, 1.0] x [-0.5, 0.5] 内的致密点云，注入 5 个外层极端飞点
    rng = np.random.RandomState(42)
    inliers = rng.uniform(
        low=[1.0, 0.0, -0.5],
        high=[2.0, 1.0, 0.5],
        size=(500, 3)
    )
    outliers = np.array([
        [100.0, 100.0, 100.0],
        [-50.0, -50.0, -50.0],
    ])
    all_pts = np.vstack([inliers, outliers])

    center, extent, valid_count = compute_aabb_extent_and_center(all_pts, lo_pct=1.0, hi_pct=99.0)

    # 飞点已被分位数消除，尺寸应接近 [1.0, 1.0, 1.0]
    assert np.all(extent > 0.0)
    assert np.all(extent <= 1.1)
    assert np.all(extent >= 0.9)
    # 中心点应接近 [1.5, 0.5, 0.0]
    assert np.allclose(center, [1.5, 0.5, 0.0], atol=0.08)
    assert valid_count >= 460
