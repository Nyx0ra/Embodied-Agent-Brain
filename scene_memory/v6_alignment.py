"""Owner-registered clock and planar frame alignments for the V6 input adapters."""

from math import cos, fsum, hypot, inf, nextafter, pi, remainder, sin, tau

from Go2_Embodied_Navigation.navigation_feedback import validate_final_pose

from .action_evidence import _id
from .desk_placement import _number, _vector
from .v6_log import _matches, _require


_CLOCK_FIELDS = {"target_clock_id", "source_ref", "valid_source_s", "offset_s", "uncertainty_s"}
_FRAME_FIELDS = {"source_map_version", "target_frame_id", "target_map_version", "unit", "angle_unit",
                 "reference_point", "source_ref", "valid_interval_s", "translation_m", "yaw_rad",
                 "position_error_m", "yaw_error_rad"}


def _interval(span):
    return _vector(span, 2) and 0 <= span[0] <= span[1]


def validate_alignment(alignment, *, clock_id, frame_id=None, map_version=None):
    """Validate direct registrations targeting one run clock and one navigation map.

    `clocks` is keyed by source clock ID. `frames` is keyed by source frame ID
    and also binds both map versions. Frame validity is in run-clock seconds.
    The registered pose errors are upper bounds at the covered radar IMU poses.
    The deployment owner supplies independent calibration sources and bounds.
    """
    _require(_id(clock_id), "invalid unified clock ID")
    if alignment is None:
        return
    _require(isinstance(alignment, dict) and alignment.keys() == {"clocks", "frames"}
             and all(isinstance(alignment[k], dict) for k in alignment), "invalid owner alignment registry")
    for source, clock in alignment["clocks"].items():
        _require(_id(source) and source != clock_id and isinstance(clock, dict) and clock.keys() == _CLOCK_FIELDS
                 and _matches(clock, target_clock_id=clock_id) and _id(clock["source_ref"])
                 and _interval(clock["valid_source_s"]) and clock["valid_source_s"][0] < clock["valid_source_s"][1]
                 and _number(clock["offset_s"]) and _number(clock["uncertainty_s"]) and clock["uncertainty_s"] >= 0,
                 "invalid clock alignment registration")
    for source, frame in alignment["frames"].items():
        _require(_id(source) and isinstance(frame, dict) and frame.keys() == _FRAME_FIELDS
                 and all(_id(frame[k]) for k in ("source_map_version", "target_frame_id", "target_map_version", "source_ref"))
                 and (source, frame["source_map_version"]) != (frame["target_frame_id"], frame["target_map_version"])
                 and (frame_id is None or frame["target_frame_id"] == frame_id)
                 and (map_version is None or frame["target_map_version"] == map_version)
                 and _matches(frame, unit="m", angle_unit="rad", reference_point="radar_imu")
                 and _interval(frame["valid_interval_s"]) and frame["valid_interval_s"][0] < frame["valid_interval_s"][1]
                 and _vector(frame["translation_m"], 2) and _number(frame["yaw_rad"]) and abs(frame["yaw_rad"]) <= pi
                 and _number(frame["position_error_m"]) and frame["position_error_m"] >= 0
                 and _number(frame["yaw_error_rad"]) and 0 <= frame["yaw_error_rad"] <= pi,
                 "invalid navigation frame alignment registration")


def _convert_interval(interval, *, source_clock_id, clock_id, alignment, source_ref, inner=False):
    _require(_id(source_clock_id) and _id(clock_id) and _interval(interval), "invalid source clock or interval")
    if source_clock_id == clock_id:
        return list(interval)
    registration = (alignment or {}).get("clocks", {}).get(source_clock_id)
    _require(registration is not None, "source clock has no owner alignment")
    _require(_id(source_ref) and registration["source_ref"] != source_ref, "clock alignment source is not independent")
    start, end = interval
    low, high = registration["valid_source_s"]
    _require(low <= start <= end <= high, "source interval exceeds clock alignment validity")
    offset, error = registration["offset_s"], registration["uncertainty_s"]
    try:
        left = fsum((start, offset, error if inner else -error))
        right = fsum((end, offset, -error if inner else error))
    except OverflowError:
        raise ValueError("aligned clock interval is not finite") from None
    _require(_interval([left, right]), "aligned clock interval is negative or unresolved")
    if offset or error:
        # Account for rounding at each reported bound in the conservative direction.
        left = max(0., nextafter(left, inf if inner else -inf))
        right = nextafter(right, -inf if inner else inf)
    _require(_interval([left, right]), "aligned clock interval is negative or unresolved")
    return [left, right]


def normalize_interval(interval, *, source_clock_id, clock_id, alignment=None, source_ref=None):
    """Convert seconds to the run clock and widen the interval by the registered error bound.

    A constant offset is valid only within the source interval, where the owner
    must bound the total time error, including drift and capture timestamp error.
    Both endpoints are included. Causal consumers must compare disjoint bounds.
    """
    validate_alignment(alignment, clock_id=clock_id)
    return _convert_interval(interval, source_clock_id=source_clock_id, clock_id=clock_id,
                             alignment=alignment, source_ref=source_ref)


def _transform_pose(pose, *, source_frame, source_map, target, interval, alignment, source_ref):
    if (source_frame, source_map) == (target["frame_id"], target["map_version"]):
        return pose, (0., 0.)
    rule = alignment["frames"].get(source_frame)
    _require(_matches(rule, source_map_version=source_map, target_frame_id=target["frame_id"],
                      target_map_version=target["map_version"]), "source frame or map has no owner alignment")
    _require(rule["source_ref"] != source_ref, "navigation frame alignment source is not independent")
    low, high = rule["valid_interval_s"]
    _require(low <= interval[0] <= interval[1] <= high, "navigation interval exceeds frame alignment validity")
    yaw = rule["yaw_rad"]
    tx, ty = rule["translation_m"]
    x, y = pose["x"], pose["y"]
    converted = validate_final_pose(dict(x=cos(yaw) * x - sin(yaw) * y + tx,
                                         y=sin(yaw) * x + cos(yaw) * y + ty,
                                         yaw=remainder(pose["yaw"] + yaw, tau)))
    # An uncertain rotation also displaces off-origin points. The chord
    # length bounds that displacement in addition to the translation error.
    angle_error = rule["yaw_error_rad"]
    position_error = rule["position_error_m"] + hypot(x, y) * (2 * sin(angle_error / 2))
    _require(_number(position_error), "invalid spatial uncertainty")
    return converted, (position_error, angle_error)
