"""Offline migration between the two named 619 map exports and the 12/22 map.

These are map coordinates in metres/radians. No timestamp, robot reference
point, Action frame binding or calibration error bound is inferred here.
"""
from dataclasses import dataclass
from math import atan2, pi, remainder, tau

import numpy as np

from Go2_Embodied_Navigation.navigation_feedback import validate_final_pose
from geometry.transforms import validate_se3_matrix
from .d3_nav_pack import OFFLINE_MAP_ID, OFFLINE_SOURCE, SOURCE_PCD_SHA256
from .desk_placement import _vector
from .v6_log import _matches, _require, digest


OCTOBER = "from_D3-619_v1_v1.1_v1.2_20261021"
DECEMBER_08 = "from_D3-619_auto_v1_20261208"
_PLANAR = "se2_recommended_for_2d_nav"
# Pin each original record except the unrelated full 3D solution. A pair of
# mutually inverse planar matrices can still belong to the wrong old map.
_RECORDS = {
    OCTOBER: "66c8d98be308365588108031a4735e4b48823c4e5f9810c5fdfa378104df2e29",
    DECEMBER_08: "f423190b9ac9c1e4f2b8caa42b7933dcdb0b78f5a67fb1e8a7fcaaf76bcb21cf",
}


def _planar(rows):
    _require(isinstance(rows, list) and len(rows) == 4 and all(_vector(row, 4) for row in rows)
             and rows[2:] == [[0, 0, 1, 0], [0, 0, 0, 1]] and rows[0][2] == rows[1][2] == 0,
             "planar_matrix_required")
    matrix = np.asarray(rows, dtype=float)
    validate_se3_matrix(matrix)
    return matrix


def _apply(matrix, pose):
    point = validate_final_pose(pose)
    _require(point.keys() == {"x", "y", "yaw"} and abs(point["yaw"]) <= pi, "expected_xy_yaw_m_rad")
    (a, b, _, tx), (c, d, _, ty) = matrix[:2]
    x, y = point["x"], point["y"]
    return validate_final_pose(dict(x=a*x + b*y + tx, y=c*x + d*y + ty,
                                    yaw=remainder(point["yaw"] + atan2(c, a), tau)))


@dataclass(frozen=True, slots=True)
class _PlanarTransform:
    _new_from_old: tuple
    _old_from_new: tuple
    report: dict

    def to_new(self, pose):
        """Map a pose on the selected old export into the December 22 frame."""
        return _apply(self._new_from_old, pose)

    def to_old(self, pose):
        """Map a December 22 pose back into the selected old export."""
        return _apply(self._old_from_new, pose)


def load_planar_transform(transforms, coordinates, *, source):
    """Check one explicit source from old_to_new_transforms.json, never guess it."""
    _require(isinstance(source, str) and source in _RECORDS, "unknown_old_map")
    _require(_matches(coordinates, id=OFFLINE_MAP_ID, frame_id="map", source=OFFLINE_SOURCE,
                      source_map_pcd_sha256=SOURCE_PCD_SHA256, deployed=False)
             and isinstance(transforms, dict)
             and _matches(transforms.get("target_new_map"), name="2026-12-22 D3-619 epoch_0002",
                          frame_id="map", pcd_sha256=SOURCE_PCD_SHA256), "target_map_mismatch")
    records = transforms.get("transforms")
    _require(isinstance(records, dict) and isinstance(records.get(source), dict), "missing_old_map")
    record = {k: v for k, v in records[source].items() if k != "se3_full_3d"}
    plane = record.get(_PLANAR)
    _require(isinstance(plane, dict), "missing_planar_solution")
    forward = _planar(plane.get("T_new_from_old_4x4"))
    inverse = _planar(plane.get("T_old_from_new_4x4"))
    # Check both published matrices, retaining the producer's rounding in each.
    residual = max(float(np.abs(product - np.eye(4)).max())
                   for product in (forward @ inverse, inverse @ forward))
    _require(residual <= 1e-5, "inconsistent_planar_inverse")
    _require(digest(record) == _RECORDS[source], "old_map_transform_mismatch")
    report = dict(source=source, target_map_id=OFFLINE_MAP_ID, target_pcd_sha256=SOURCE_PCD_SHA256,
                  method=_PLANAR, matrix_inverse_max_abs=residual, reported_metrics=dict(plane["metrics"]),
                  registration_verified=False, execution_authorized=False,
                  position_error_bound_m=None, yaw_error_bound_rad=None,
                  **{k: record[k] for k in ("old_map_pcd_md5", "old_map_source") if k in record})
    return _PlanarTransform(tuple(map(tuple, forward.tolist())), tuple(map(tuple, inverse.tolist())), report)
