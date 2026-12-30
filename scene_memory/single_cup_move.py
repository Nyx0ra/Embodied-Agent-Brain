"""Evaluate one G1config body pulse for an empty-handed approach. No motion port."""
from math import cos, isclose, sin

import numpy as np

from .action_evidence import _id, EvidenceError, require_evidence as _require, review_fault
from .desk_placement import _number, _vector
from .operation_view import review_arrived_view
from .v6_log import _matches

# Both reviewed adapters distinguish connect refusal from an interrupted write.
# The later one adds a duration multiplier. This story only proposes one unit.
MOVE_SOURCE = "a2e7b0527ed17f1d11c9983d8fc8bfa3942c12923f93f4d7cb4b9b1fba736066"
MOVE_2104 = "f632b5bacd96666a1f39f6123702e8068b2e9d2f5c082eae3e7060b0256d5add"
TRANSPORT_SOURCE = "aa19ee141135181d7b83277cb08623e9463182f2e4b2925f627b4581025dfac3"

# Body +X forward, +Y left, +yaw left. Published velocity, duration;
# these describe requests, not measured displacements or a collision model.
PULSES = {
    "forward": ((.16, 0., 0.), .30), "backward": ((-.16, 0., 0.), .30),
    "left": ((0., .16, 0.), 1.20), "right": ((0., -.16, 0.), 1.20),
    "turn-left": ((0., 0., .30), .30), "turn-right": ((0., 0., -.30), .30),
}
_CLOSED = dict(sent=False, execution_authorized=False, allows_motion=False,
               physical_result_verified=False, retry_allowed=False)


def _projected(uv, z, fx, fy, cx, cy, transform, direction):
    """Fixed world point reprojected into the moved optical frame."""
    r, t = transform[:3, :3], transform[:3, 3]
    point = r @ np.array([(uv[0]-cx)*z/fx, (uv[1]-cy)*z/fy, z]) + t
    velocity, duration = PULSES[direction]
    dx, dy, yaw = [v * duration for v in velocity]
    inverse = np.array([[cos(yaw), sin(yaw), 0], [-sin(yaw), cos(yaw), 0], [0, 0, 1]])
    x, y, depth = r.T @ (inverse @ (point - [dx, dy, 0]) - t)
    if depth <= 0:
        return None
    return [float(cx + fx*x/depth), float(cy + fy*y/depth), float(depth)]


def _candidate(view, profile, context, inventory):
    _require(_matches(context, empty_hands=True, fixed_window_open=False,
                      interlock=False, nav_idle=True,
                      observation_call_id=inventory["observation_call_id"],
                      image_sha256=inventory["image_sha256"], station_id=inventory["robot_station"],
                      calibration_ref=profile["calibration_ref"]),
             "independent_move_channel_or_calibration_unconfirmed")
    stale = context.get("transport_socket_exists") is True
    _require(context.get("transport_socket_exists") is False or (
        stale and _matches(context.get("transport_review"), socket_listener=False, session_active=False,
                           transport_cli_sha256=TRANSPORT_SOURCE,
                           observation_call_id=inventory["observation_call_id"])
        and context["transport_review"].get("movement_sha256") in (MOVE_SOURCE, MOVE_2104)
        and _id(context["transport_review"].get("source_ref"))),
        "transport_route_unknown")
    safe = context["clearance_refs"]
    _require(isinstance(safe, dict) and set(safe) <= set(PULSES)
             and all(_id(x) for x in safe.values()), "invalid_swept_clearance")
    intr = context["intrinsics"]
    matrix = context["optical_to_body_m"]
    _require(_vector(intr, 4) and min(intr[:2]) > 0 and
             all(0 <= v < size for v, size in zip(intr[2:], profile["image_size"]))
             and isinstance(matrix, list) and len(matrix) == 4 and all(_vector(row, 4) for row in matrix)
             and matrix[3] == [0, 0, 0, 1], "invalid_camera_geometry")
    tr = np.asarray(matrix, dtype=float)
    rot = tr[:3, :3]
    _require(np.allclose(rot.T @ rot, np.eye(3), atol=1e-6, rtol=0)
             and np.linalg.det(rot) > 0, "invalid_optical_to_body")
    a, b, c, d = profile["center_xyxy_px"]
    near, far = profile["depth_range_m"]
    m = profile["measurement"]
    # Independent residual bounds include gait error; never assume zero error
    # from a successful velocity response.
    du, dz = context["prediction_error_px_m"]
    _require(_number(du) and _number(dz) and du > 0 and dz > 0, "pulse_error_bounds_required")
    du += m["center_error_px"]
    dz += m["depth_error_m"]
    box = inventory["objects"][view["target_id"]]["bbox_xyxy"]
    w, h = profile["image_size"]
    choices = []
    for direction in safe:
        projected = _projected(view["center_px"], m["depth_m"], *intr, tr, direction)
        if not projected or not _vector(projected, 3):
            continue
        x, y, z = projected
        half = (np.array(box[2:])-box[:2]) * m["depth_m"] / (2*z)
        if (min(x-a, c-x, y-b, d-y) < du or min(z-near, far-z) < dz
                or min(x, w-x) <= half[0]+du or min(y, h-y) <= half[1]+du):
            continue
        score = ((2*x-a-c)/(c-a))**2 + ((2*y-b-d)/(d-b))**2 + ((2*z-near-far)/(far-near))**2
        choices.append((score, direction, projected))
    _require(choices, "no_single_pulse_fits")
    _, direction, predicted = min(choices)
    return dict(direction=direction, predicted_uv_depth_m=predicted,
                route="original_cli_connect_check" if stale else "original_cli",
                clearance_ref=safe[direction], argv=["bash", "run.sh", "move", direction],
                invalidates_arrival=True, requires_new_stop_and_view=True)


def approach(inventory, *, object_id, navigation, envelope, context=None, adjusted=False):
    """Return one advisory only. A second adjustment requires a different station."""
    view = review_arrived_view(inventory, skill="fixed_transfer", object_id=object_id,
                               arrival=navigation, envelope=envelope)
    result = dict(_CLOSED, status=view["status"], reason=view["reason"], view=view)
    if view["status"] != "reselect_station" or adjusted is not False:
        return result
    try:
        advice = _candidate(view, envelope, context, inventory)
    except EvidenceError as exc:
        return dict(result, adjustment_issue=str(exc))
    except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as exc:
        return dict(result, status="paused", reason="invalid_pulse_evidence", **review_fault(exc))
    return dict(result, status="review_adjustment", **advice)


def review_move_reply(advice, reply):
    """A pulse cannot establish a second arrival, even on a clean response."""
    direction = advice.get("direction")
    ok = False
    if advice.get("status") == "review_adjustment" and isinstance(direction, str) and direction in PULSES:
        velocity, duration = PULSES[direction]
        # Tolerate serialization noise in the echoed command only. A real
        # displacement, standstill and new approach still require observation.
        ok = (_matches(reply, status="completed", direction=direction, stop_verified=False)
              and _vector(reply.get("velocity"), 3)
              and all(isclose(v, nominal, rel_tol=0, abs_tol=1e-6) for v, nominal in zip(reply["velocity"], velocity))
              and type(reply.get("multiplier", 1)) is int and reply.get("multiplier", 1) == 1
              and _number(reply.get("duration_s")) and isclose(reply["duration_s"], duration, rel_tol=0, abs_tol=1e-6)
              and reply.get("interlock", False) is False)
    return dict(_CLOSED, status="new_arrival_required" if ok else "query_original_only",
                previous_view_valid=False, stop_verified=False)
