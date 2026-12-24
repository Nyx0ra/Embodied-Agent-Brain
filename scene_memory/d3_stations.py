"""Observation hypotheses from a D3 export, with optional owner-supplied checks.

No motion, automatic target selection, invented scene registration or default
camera model. The projected point is the centre of a historical bounding box.
"""
from math import atan2, cos, hypot, sin
from pathlib import Path

import numpy as np

from core.structured_output import strict_json
from geometry.transforms import validate_se3_matrix
from .action_evidence import _id
from .desk_placement import _number, _vector
from .household_grounding import _bbox
from .target_visibility import project
from .v6_alignment import _transform_pose, validate_alignment
from .v6_log import _matches, _require


def saved_camera_lens(folder):
    """Recover a verified A/B frame's pinhole parameters, without assuming its mounting pose."""
    from .field_rack_review import _read
    from .topagent_readonly import validate_saved_capture

    folder = Path(folder)
    capture = strict_json(_read(folder / "capture.json"))
    _require(_matches(capture, source_kind="dexhand") and "depth_file" in capture,
             "dexhand_capture_required")
    frame = validate_saved_capture(folder, capture, _read(folder / "color.jpg"))
    meta = capture["dexhand"]["meta"]
    k = meta.get("intrinsics")
    _require(isinstance(k, dict) and k == capture["baseline_dexhand"]["meta"].get("intrinsics")
             and meta.get("aligned_to_color") is True
             and _vector(k.get("coeffs"), 5) and not any(k["coeffs"])
             and _matches(k, distortion="distortion.inverse_brown_conrady")
             and [k.get("width"), k.get("height")] == capture["image_size"]
             and all(_number(k.get(key)) for key in ("fx", "fy", "cx", "cy")),
             "consistent_rectified_intrinsics_required")
    intrinsics = dict(image_width=k["width"], image_height=k["height"],
                      **{key: k[key] for key in ("fx", "fy", "cx", "cy")})
    project([[0, 0, 1]], intrinsics)  # Share projection's numeric and optical-centre checks.
    # Pixel centres run from 0 to size - 1, image boundaries are half a pixel farther out.
    fov = [atan2(c + .5, f) + atan2(size - .5 - c, f)
           for size, c, f in ((k["width"], k["cx"], k["fx"]), (k["height"], k["cy"], k["fy"]))]
    return dict(intrinsics=intrinsics, fov_xy_rad=fov, source_id=capture["serial"],
                image_sha256=frame["image_sha256"], frame_id=frame["frame_id"],
                extrinsics_verified=False)


def _project_centres(poses, centre, floor_z, camera):
    """OpenCV optical frame from level FLU at the radar IMU's floor projection."""
    matrix = camera.get("optical_from_floor_flu")
    intrinsics = camera.get("intrinsics")
    _require(_id(camera.get("source_id")) and _id(camera.get("calibration_ref"))
             and _matches(camera, unit="m", optical_axes="right_down_forward")
             and isinstance(matrix, list) and len(matrix) == 4 and all(_vector(row, 4) for row in matrix)
             and isinstance(intrinsics, dict)
             and all(_number(intrinsics.get(k)) for k in ("fx", "fy", "cx", "cy")),
             "fixed_camera_calibration_required")
    transform = np.asarray(matrix, dtype=float)
    validate_se3_matrix(transform)
    xyz = []
    for pose in poses:
        angle = pose["yaw"]
        dx, dy = centre[0] - pose["x"], centre[1] - pose["y"]
        xyz.append([cos(angle)*dx + sin(angle)*dy, -sin(angle)*dx + cos(angle)*dy, centre[2] - floor_z])
    return project(np.asarray(xyz) @ transform[:3, :3].T + transform[:3, 3], intrinsics)


def _registration(scene, registration):
    alignment = registration["alignment"]
    _require(_vector(registration["interval_s"], 2) and registration["interval_s"][0] >= 0
             and _id(registration["map_version"]) and _id(registration["frame_id"]),
             "invalid_station_registration")
    validate_alignment(alignment, clock_id=registration["clock_id"],
                       frame_id=registration["frame_id"], map_version=registration["map_version"])
    _require(alignment and scene.coordinate_frame in alignment["frames"], "scene_registration_required")
    return dict(source_frame=scene.coordinate_frame, source_map=scene.map_id, target=registration,
                interval=registration["interval_s"], alignment=alignment, source_ref=scene.map_id)


def _screen(grid, backoff, registration):
    """Use desktop.goal_filter.backoff on the exact candidate. Do not silently move it."""
    cells = np.asarray(grid["cells"])
    radius = grid["fmm_inflation_cells"]
    start, end = registration["interval_s"]
    _require(callable(backoff) and cells.ndim == 2 and cells.size and cells.dtype.kind in "iu"
             and type(radius) is int and 0 <= radius <= max(cells.shape)
             and _vector(grid.get("origin"), 2) and _number(grid.get("resolution"))
             and _matches(grid, frame_id=registration["frame_id"], map_version=registration["map_version"],
                          clock_id=registration["clock_id"], unit="m", resolution=.05)
             and type(grid.get("map_stamp_ns")) is int and grid["map_stamp_ns"] > 0
             and start * 1_000_000_000 <= grid["map_stamp_ns"] <= end * 1_000_000_000,
             "matching_owner_grid_and_filter_required")

    def check(pose):
        point = pose["x"], pose["y"], pose["yaw"]
        answer = backoff(cells, grid["origin"], grid["resolution"], point, radius=radius, limit=0.)
        return (answer is not None and _number(answer[1]) and answer[1] == 0
                and tuple(answer[0]) == point)

    return check


def observation_stations(scene, target_id, *, clearance_m=None, camera=None, registration=None,
                         grid=None, backoff=None):
    """Sample V5 stand points around a mapped object or its recorded support.

    A mapped support controls the stand-off, the target controls yaw. Exact XY
    overlaps with other map boxes are a negative heuristic only. The optional
    owner filter checks one grid snapshot, never dynamic feasibility.
    """
    from embodied_pipeline.execution.navigation_free_space import ring_candidates
    from embodied_pipeline.execution.navigation_points import BBOX_CLEARANCE_M, clearance_value

    nodes = {n["id"]: n for n in scene.nodes}
    _require(type(target_id) is int and target_id in nodes, "mapped_instance_required")
    supports = [r["target"] for r in scene.edges if r["source"] == target_id and r["relation"] == "a on b"]
    _require(len(supports) <= 1, "ambiguous_support")
    anchor = supports[0] if supports else target_id
    centre = nodes[target_id]["bbox_center"]
    distance = clearance_value(BBOX_CLEARANCE_M if clearance_m is None else clearance_m)
    poses = list(ring_candidates(nodes[anchor], distance))
    for pose in poses:
        pose["yaw"] = atan2(centre[1] - pose["y"], centre[0] - pose["x"])
    projection = None
    if camera is not None:
        projection = _project_centres(poses, centre, scene.metadata["coordinate_frame"]["floor_z_median_m"], camera)
    transform = _registration(scene, registration) if registration is not None else None
    check = None
    if grid is not None or backoff is not None:
        _require(transform and grid is not None, "registered_grid_required")
        check = _screen(grid, backoff, registration)
    boxes = [_bbox(n) for n in scene.nodes if n["id"] != anchor]
    excluded = dict(map_box_overlap=0, projected_centre_outside=0, grid_rejected=0)
    candidates = []
    for i, pose in enumerate(poses):
        x, y = pose["x"], pose["y"]
        if any(b[0][0] <= x <= b[0][1] and b[1][0] <= y <= b[1][1] for b in boxes):
            excluded["map_box_overlap"] += 1
            continue
        if projection is not None and not projection.in_frame[i]:
            excluded["projected_centre_outside"] += 1
            continue
        mapped = errors = None
        if transform:
            mapped, errors = _transform_pose(pose, **transform)
            if check and not check(mapped):
                excluded["grid_rejected"] += 1
                continue
        candidates.append(dict(sample=i, scene_pose=pose, target_xy_distance_m=hypot(centre[0]-x, centre[1]-y),
                               projected_centre_px=projection.uv[i].tolist() if projection is not None else None,
                               map_pose=mapped, alignment_error_m_rad=errors))
    return dict(map_id=scene.map_id, scene_frame=scene.coordinate_frame, target_id=target_id, anchor_id=anchor,
                target_centre_m=centre, clearance_m=distance, sampled=len(poses), excluded=excluded,
                candidates=candidates, candidate_count=len(candidates),
                camera_source=camera["source_id"] if camera else None,
                calibration_ref=camera["calibration_ref"] if camera else None,
                navigation_frame=registration["frame_id"] if transform else None,
                navigation_map=registration["map_version"] if transform else None,
                alignment_ref=transform["alignment"]["frames"][scene.coordinate_frame]["source_ref"] if transform else None,
                grid_stamp_ns=grid["map_stamp_ns"] if check else None, grid_screened=bool(check),
                status="review_candidates" if candidates else "no_candidate", visible=None, reachable=None,
                sent=False, physical_result_verified=False, execution_authorized=False)
