"""Read-only local geometry diagnostics for one measured, Z-up point set in metres.

No instance labels, footprint requirement, interpolation or reachability test.
The caller must not pool observations to fill holes or infer a free surface.
"""
import numpy as np
from scipy import ndimage


CELL_M = .01
INLIER_M = .008
SEED = 619


def _plane(points):
    center = points.mean(axis=0)
    delta = points - center
    normal = np.linalg.eigh(delta.T @ delta)[1][:, 0]
    return center, normal


def _consensus(points, rng):
    # Bound the proposal cost. Refit with measured points, not the random triples.
    sample = points[rng.choice(len(points), min(len(points), 1024), replace=False)]
    a, b, c = sample[rng.integers(len(sample), size=(3, 128))]
    normals = np.cross(b-a, c-a)
    length = np.linalg.norm(normals, axis=1)
    valid = length > 1e-5
    if not valid.any():
        return None
    normals = normals[valid] / length[valid, None]
    offsets = (a[valid] * normals).sum(axis=1)
    votes = (abs(sample @ normals.T - offsets) <= INLIER_M).sum(axis=0)
    best = votes.argmax()
    mask = abs(points @ normals[best] - offsets[best]) <= INLIER_M
    if mask.sum() < 24:
        return None
    center, normal = _plane(points[mask])
    return abs((points-center) @ normal) <= INLIER_M


def _connected(points, normal):
    # Orthonormal coordinates on the fitted plane. No dilation or gap filling.
    axis = [0, 0, 1] if abs(normal[2]) < .8 else [0, 1, 0]
    u = np.cross(axis, normal)
    u /= np.linalg.norm(u)
    cells = np.floor(points @ np.column_stack([u, np.cross(normal, u)]) / CELL_M).astype(int)
    cells -= cells.min(axis=0)
    grid = np.zeros(cells.max(axis=0) + 1, dtype=bool)
    grid[tuple(cells.T)] = True
    labels, _ = ndimage.label(grid)  # four-neighbour adjacency
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return labels[tuple(cells.T)] == largest, labels == largest


def _measure(points, floor_z_m):
    # An initial plane can include disconnected islands. Estimate local tilt
    # and flatness only on the largest island, then recheck its occupied cells.
    center, normal = _plane(points)
    keep, _ = _connected(points, normal)
    if keep.sum() < 24:
        return None
    points = points[keep]
    center, normal = _plane(points)
    keep, occupied = _connected(points, normal)
    points = points[keep]
    if len(points) < 24 or occupied.sum() < 6:
        return None
    angle = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
    residual = float(np.quantile(abs((points-center) @ normal), .9))
    low, height, high = np.quantile(points[:, 2] - floor_z_m, [.1, .5, .9]).tolist()
    # Largest fully occupied odd-sided square. A thin strip cannot pass on area alone.
    radius = int(ndimage.distance_transform_cdt(np.pad(occupied, 1), metric="chessboard").max())
    side = 2 * radius - 1
    kind = "local_only"
    if occupied.sum() >= 30 and side >= 5 and residual <= INLIER_M:
        if angle >= 75:
            kind = "vertical"
        elif angle <= 10 and low >= -.10 and high <= .10:
            kind = "ground_level"
        elif angle <= 10 and low >= .15:
            kind = "elevated_horizontal"
    return dict(kind=kind, sample_count=len(points), tilt_from_horizontal_deg=angle,
                abs_residual_p90_m=residual, relative_z_p10_p50_p90_m=[low, height, high],
                connected_cells=int(occupied.sum()), occupied_area_m2=int(occupied.sum()) * CELL_M**2,
                filled_square_side_m=side * CELL_M, centroid_m=points.mean(axis=0).tolist())


def review_patch(points_m, *, floor_z_m):
    """Inspect at most three dominant patches. All reported areas are sampled footprints."""
    p = np.asarray(points_m)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf" or not np.isfinite(p).all()
            or type(floor_z_m) not in (float, int) or not np.isfinite(floor_z_m)):
        raise ValueError("expected finite local XYZ points and a floor datum in metres")
    p = p.astype(float, copy=False)
    if len(p) and np.ptp(p, axis=0).max() > 3:
        raise ValueError("expected an object-local crop no larger than 3 m per axis")
    # Retain one real point per 5 mm voxel to limit image-density bias.
    if len(p):
        _, index = np.unique(np.floor(p / .005), axis=0, return_index=True)
        p = p[index]
    result = dict(input_count=len(points_m), voxel_samples=len(p), patches=[],
                  status="unknown", reason="insufficient_connected_geometry")
    rng = np.random.default_rng(SEED)
    for _ in range(3):
        if len(p) < 24:
            break
        mask = _consensus(p, rng)
        if mask is None or mask.sum() < 24:
            break
        patch = _measure(p[mask], floor_z_m)
        if patch:
            result["patches"].append(patch)
        p = p[~mask]
    if result["patches"]:
        result.update(status="local_evidence", reason="measured_geometry_only")
    return result
