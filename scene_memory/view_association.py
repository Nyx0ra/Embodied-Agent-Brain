"""Read-only, pairwise review of two detector outputs. Never assign object IDs.

The optional host proof is a contract for independently measured, registered
centres with *bounds* (including pose and calibration errors, not std. dev.).
Neither pixels nor a static scene graph certify these inputs. No chaining.
"""
import json
from math import dist, isclose, isfinite

from .nav_handoff_adapter import _named, _number


def _point(value):
    return type(value) is list and len(value) == 3 and all(map(_number, value))


def _positive(value):
    return _number(value) and value > 0


def _bound(proof, binding, frames):
    if (not isinstance(proof, dict) or not isinstance(binding, dict)
            or not all(_named(binding.get(k)) for k in ("scene_digest", "map_version", "coordinate_frame", "clock_id"))
            or type(binding.get("table_id")) is not int or binding["table_id"] < 0
            or not isinstance(binding.get("endpoints"), list) or len(binding["endpoints"]) != 2
            or binding.get("target_label") != frames[0]["target_label"]):
        return False
    for endpoint, frame in zip(binding["endpoints"], frames):
        if (not isinstance(endpoint, dict) or not _named(endpoint.get("observe_call_id"))
                or not _named(endpoint.get("hypothesis_id")) or not _positive(endpoint.get("exposure_start_ms"))
                or endpoint.get("image_sha256") != frame["image_sha256"]
                or endpoint.get("bbox_xyxy") != frame["candidates"][0]["bbox_xyxy"]):
            return False
    a, b = binding["endpoints"]
    # Compare canonical JSON so True cannot stand in for an integer pixel or ID.
    return (a["observe_call_id"] != b["observe_call_id"] and a["hypothesis_id"] != b["hypothesis_id"]
            and json.dumps(binding, sort_keys=True) == json.dumps(proof.get("binding"), sort_keys=True))


def _compare(proof, binding, frames):
    """The static-set certificate covers both full exposures, including the gap."""
    if not _bound(proof, binding, frames):
        return "unknown", "unbound_pair"
    if (proof.get("unit") != "metre" or proof.get("unchanged_verified") is not True
            or not _named(proof.get("static_interval_ref")) or not _named(proof.get("separation_ref"))
            or not _positive(proof.get("min_separation_m"))):
        return "unknown", "missing_static_bounds"
    views = proof.get("measurements")
    if not isinstance(views, list) or len(views) != 2:
        return "unknown", "missing_measurements"
    for view, endpoint in zip(views, binding["endpoints"]):
        if (not isinstance(view, dict) or view.get("observe_call_id") != endpoint["observe_call_id"]
                or view.get("registered_verified") is not True
                or not _positive(view.get("exposure_end_upper_ms"))
                or view["exposure_end_upper_ms"] < endpoint["exposure_start_ms"]
                or not all(_named(view.get(k)) for k in ("source_ref", "calibration_ref", "pose_ref"))
                or not all(_point(view.get(k)) for k in ("camera_m", "center_m"))
                or not all(_positive(view.get(k)) for k in ("camera_error_m", "error_m"))):
            return "unknown", "unverified_localization"
    left, right = views
    if left["exposure_end_upper_ms"] >= binding["endpoints"][1]["exposure_start_ms"]:
        return "unknown", "exposure_order_unproven"
    if any(left[key] == right[key] for key in ("source_ref", "pose_ref")):
        return "unknown", "reused_measurement"
    baseline = dist(left["camera_m"], right["camera_m"])
    uncertainty = left["camera_error_m"] + right["camera_error_m"]
    if not isfinite(baseline) or baseline <= uncertainty or isclose(baseline, uncertainty):
        return "unknown", "view_change_unproven"
    d = dist(left["center_m"], right["center_m"])
    error = left["error_m"] + right["error_m"]
    separation = proof["min_separation_m"]
    # True distance must be either zero or >= the independent lower bound
    # on separation in this static set. Require exactly one feasible case.
    if not isfinite(d + error) or isclose(d, error) or isclose(d + error, separation):
        return "unknown", "uncertain_boundary"
    same_possible, distinct_possible = d < error, d + error > separation
    if same_possible and distinct_possible:
        return "unknown", "overlapping_bounds"
    if not same_possible and not distinct_possible:
        return "unknown", "inconsistent_bounds"
    return ("same", "only_same_feasible") if same_possible else ("different", "only_distinct_feasible")


def review_pair(first, second, *, proof=None, binding=None):
    """Count hypotheses for this pair only. Preserve both original detections."""
    frames = (first, second)
    sizes = [v.get("candidate_count") if v else None for v in frames]
    total = None if None in sizes else sum(sizes)
    relation = "unknown"
    if not all(v and v.get("scope") == "semantic_2d_only" and v["status"] == "unique"
               and v["candidate_count"] == len(v["candidates"]) == 1 for v in frames):
        reason = "need_two_unique_candidates"
    elif (first["image_sha256"] == second["image_sha256"] or first["profile_id"] != second["profile_id"]
          or first["target_label"] != second["target_label"]):
        reason = "repeated_or_incompatible_observation"
    elif proof is None:
        reason = "no_verified_pair_evidence"
    else:
        relation, reason = _compare(proof, binding, frames)
    return dict(relation=relation, reason=reason, candidate_counts=sizes, single_frame_candidates=total,
                grouped_candidates=None if total is None else total - int(relation == "same"), advisory_only=True)
