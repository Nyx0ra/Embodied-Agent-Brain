"""Pure numeric pose checks. No source, frame, time, map or physical authentication."""
from math import isfinite
from numbers import Real


def validate_pose_fields(pose) -> dict[str, float]:
    """Preserve empty/partial/extra numeric fields; return a fresh finite copy."""
    if not isinstance(pose, dict):
        raise ValueError("pose must be a dict")
    result = {}
    for key, value in pose.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("pose keys must be strings and values original real numbers")
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("pose value is outside finite numeric range") from error
        if not isfinite(number):
            raise ValueError("pose values must be finite")
        result[key] = number
    return result


def validate_final_pose(pose) -> dict[str, float]:
    """Require reported x/y/yaw. Never fill missing fields from goals or defaults."""
    result = validate_pose_fields(pose)
    if not {"x", "y", "yaw"}.issubset(result):
        raise ValueError("final_pose must explicitly contain x, y and yaw")
    return result


__all__ = ["validate_pose_fields", "validate_final_pose"]
