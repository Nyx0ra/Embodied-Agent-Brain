"""
geometry/backprojection.py -- 纯几何与深度反投影引擎
依据 Spec 1.2 导师红线与 M2 裁令 NAIG-ORDER-PERCEPTION-2026-A01:
- 严禁无掩膜 (Unmasked) 深度反投影: 严格执行 d in [0.3m, 8.0m] 及 NaN/Inf 过滤
- 严禁半尺寸冒充全尺寸: 严格输出 e = p_hi - p_lo (绝对全长全宽全高)
- 集成 1% ~ 99% 分位数滤波以消除传感器飞点噪声
- 仅依赖 NumPy/SciPy，实现与深度学习推理框架的彻底物理隔离
"""
from typing import Optional, Tuple
import numpy as np


def filter_depth_mask(
    depth_m: np.ndarray,
    d_min: float = 0.3,
    d_max: float = 8.0
) -> np.ndarray:
    """
    构造深度有效性布尔掩膜:
    Mask_valid = (D >= d_min) & (D <= d_max) & ~isnan(D) & ~isinf(D) & (D > 0)
    """
    return (
        np.isfinite(depth_m) &
        (depth_m >= d_min) &
        (depth_m <= d_max) &
        (depth_m > 0.0)
    )


def backproject_pixels_to_camera(
    us: np.ndarray,
    vs: np.ndarray,
    depths: np.ndarray,
    K: np.ndarray
) -> np.ndarray:
    """
    单目/RGB-D 针孔相机像素坐标反投影到 OpenCV 相机系:
    X = (u - cx) * d / fx
    Y = (v - cy) * d / fy
    Z = d

    参数:
        us: 像素 x 坐标 (一维或浮点数)
        vs: 像素 y 坐标 (一维或浮点数)
        depths: 公制米深度值 (与 us, vs 等长)
        K: 3x3 相机内参矩阵 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    返回:
        (N, 3) 形状的相机系 3D 点云
    """
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"相机焦距 fx, fy 必须大于 0: fx={fx}, fy={fy}")

    X = (us - cx) * depths / fx
    Y = (vs - cy) * depths / fy
    Z = depths
    return np.stack([X, Y, Z], axis=-1)


def backproject_instance_mask(
    mask_2d: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    d_min: float = 0.3,
    d_max: float = 8.0,
    min_points: int = 10,
    scale_x: float = 1.0,
    scale_y: float = 1.0
) -> Optional[np.ndarray]:
    """
    从单个 2D 实例二值掩膜中提取有效点，并反投影为 OpenCV 相机系点云:

    参数:
        mask_2d: (H_color, W_color) 二值布尔掩膜
        depth_m: (H_depth, W_depth) 公制米深度图
        K: (3, 3) 深度相机内参
        scale_x: W_depth / W_color
        scale_y: H_depth / H_color
        min_points: 最少有效支撑点数 (规格书要求 >= 10)
    返回:
        (N, 3) 相机系点云，若有效点不足 min_points 则返回 None
    """
    ys, xs = np.where(mask_2d)
    if len(xs) < min_points:
        return None

    # 映射到深度分辨率
    us_depth = np.clip((xs * scale_x).astype(np.int32), 0, depth_m.shape[1] - 1)
    vs_depth = np.clip((ys * scale_y).astype(np.int32), 0, depth_m.shape[0] - 1)
    d = depth_m[vs_depth, us_depth]

    # 硬掩膜过滤
    valid_mask = filter_depth_mask(d, d_min=d_min, d_max=d_max)
    if valid_mask.sum() < min_points:
        return None

    xs_valid = xs[valid_mask]
    ys_valid = ys[valid_mask]
    d_valid = d[valid_mask]

    # 按内参反投影 (像素坐标按缩放比例还原为深度相机坐标系对应像素)
    us_float = (xs_valid * scale_x).astype(np.float64)
    vs_float = (ys_valid * scale_y).astype(np.float64)

    return backproject_pixels_to_camera(us_float, vs_float, d_valid, K)


def compute_aabb_extent_and_center(
    pts: np.ndarray,
    lo_pct: float = 1.0,
    hi_pct: float = 99.0
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    对点云执行 1% ~ 99% 分位数去噪，计算全尺寸 (Full Extent) 包围盒与中心点:

    公式约定 (严格遵循 Spec 1.2 & 3.1):
        p_lo = Percentile(P, 1.0)
        p_hi = Percentile(P, 99.0)
        c = (p_hi + p_lo) / 2
        e = p_hi - p_lo  (严格满足 e_i > 0)

    返回:
        center: (3,) 包围盒中心 [x, y, z]
        extent: (3,) 绝对全尺寸 [l, w, h] (米)
        points_count: 有效去噪后的支撑点数量
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    if len(pts_arr) < 2:
        raise ValueError(f"计算 AABB 至少需要 2 个点，当前仅有 {len(pts_arr)} 个点")

    p_lo = np.percentile(pts_arr, lo_pct, axis=0)
    p_hi = np.percentile(pts_arr, hi_pct, axis=0)

    # 去除飞点后保留的核心点集
    inlier_mask = np.all((pts_arr >= p_lo) & (pts_arr <= p_hi), axis=1)
    inliers = pts_arr[inlier_mask]
    count = int(len(inliers)) if len(inliers) >= 2 else int(len(pts_arr))

    # 全尺寸公式: e = p_hi - p_lo, c = (p_hi + p_lo) / 2
    extent = p_hi - p_lo
    center = (p_hi + p_lo) / 2.0

    # 严禁任何维度为 0 或负数 (物理下限保护)
    extent = np.maximum(extent, 0.02)

    return center, extent, count
