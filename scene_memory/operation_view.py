"""Read-only navigation-to-manipulation advice over one reviewed camera frame.

The host owns the attempt count, fresh-exposure check, and navigation review.
The operator's points can identify a target but cannot establish a calibrated
operating range. A positive view still requires the host's normal skill checks.
"""
from .action_evidence import _id
from .desk_placement import _margin, _number, _vector
from .topagent_effect import _coral, _external
from .topagent_memory import reviewed_identity
from .topagent_observation_needs import _candidate, _input_issue, _project, _sha, observation_needs
from .topagent_skills import SHELF
from .v6_log import _matches


_LINK = ("run_id", "task_id", "observation_call_id", "image_sha256")
_OPTIONAL_LINK = ("evidence_ref", "camera_session", "source_id", "frame_id", "scene_version", "web_frame_id")
_PROFILE = {"skill", "target_label", "source_id", "profile_ref", "calibration_ref",
            "image_size", "center_xyxy_px", "depth_range_m", "measurement"}


def _consistent(data, row):
    return all(_matches(data, **{k: row[k]}) for k in _OPTIONAL_LINK if k in row)


def _view(data, query, result):
    """Keep unknown candidates in the ambiguity check, even for an empty-box query."""
    data = _project(data)
    noun = query["target_label"]
    attrs = query.get("attributes", {})
    uid = query.get("instance_id")
    candidates = {}
    for oid, obj in data["objects"].items():
        if (not _consistent(data, obj) or any(type(obj[k]) is not bool for k in ("visible", "occluded")
                                             if k in obj)):
            return "invalid_object_evidence"
        if obj["noun"] != noun:
            continue
        # A known disagreement can rule out an instance. Missing facts cannot.
        if any(obj.get(k) not in (None, "unknown", "") and not _matches(obj, **{k: v})
               for k, v in attrs.items()):
            continue
        if uid and reviewed_identity(data, dict(obj, object_id=oid)) and obj["instance_id"] != uid:
            continue
        candidates[oid] = obj
    result["candidate_ids"] = list(candidates)
    sighting = _candidate(dict(data, objects=candidates), noun)
    if sighting["status"] != "established":
        if sighting["reason"] == "candidate_occluded" and len(candidates) == 1:
            oid, obj = next(iter(candidates.items()))
            if _matches(obj, **attrs) and (not uid or reviewed_identity(data, dict(obj, object_id=oid))):
                result["visible"] = False
        return sighting["reason"]
    oid = sighting["value"]
    obj = candidates[oid]
    if not _matches(obj, **attrs):
        return "missing_target_attributes"
    if uid and not reviewed_identity(data, dict(obj, object_id=oid)):
        return "unverified_instance"
    # A CPU inventory may also contain operator-supplied surfaces. Positive
    # detections must still occur in the receipt, before any projection.
    if "detector_receipt" in data and sighting["source"] == "automatic":
        original = data["detector_receipt"]["semantic"]["objects"].get(oid)
        if not original or not _matches(obj, **original) or original.get("color") != obj.get("color"):
            return "invalid_detector_candidate"
    result.update(target_id=oid, target_source=sighting["source"], visible=True)
    if data["relation_review"]["placement"].get(oid) == "conflict":
        return "placement_conflict"
    if obj.get("inside") or obj.get("held_by"):
        return "target_not_available"
    box, size = obj.get("bbox_xyxy"), data.get("image_size")
    if box is None:
        return "frame_local_candidate"
    if (not _vector(box, 4) or not _vector(size, 2) or not all(type(v) is int for v in size)
            or not (0 < box[0] < box[2] < size[0] and 0 < box[1] < box[3] < size[1])):
        return "incomplete_target_bounds"
    center = [box[0] / 2 + box[2] / 2, box[1] / 2 + box[3] / 2]
    result.update(center_px=center, center_offset_px=[p - span / 2 for p, span in zip(center, size)])
    return "frame_local_candidate"


def _within(profile, data, result):
    """Check the entire observed uncertainty interval against a skill's declared limits."""
    if (not isinstance(profile, dict) or set(profile) != _PROFILE
            or not _matches(profile, skill=result["skill"], target_label=result["target_label"],
                            source_id=data["source_id"], image_size=data["image_size"])
            or any(type(n) is not int for n in profile["image_size"])
            or not _id(profile["profile_ref"]) or not _id(profile["calibration_ref"])):
        return None, "skill_profile_required"
    bounds = profile["center_xyxy_px"]
    depth = profile["depth_range_m"]
    width, height = data["image_size"]
    if (not _vector(bounds, 4) or not (0 <= bounds[0] < bounds[2] <= width
                                      and 0 <= bounds[1] < bounds[3] <= height)
            or not _vector(depth, 2) or not 0 < depth[0] < depth[1]):
        return None, "invalid_skill_limits"
    link = {k: data.get(k) for k in (*_LINK, "receipt_sha256", "evidence_ref")}
    reading = profile["measurement"]
    if (not _sha(link["receipt_sha256"]) or not _external(reading)
            or not _matches(reading, **link, source_kind="rgbd", synthetic=False,
                            calibration_ref=profile["calibration_ref"], object_id=result["target_id"])
            or not _consistent(data, reading) or reading.get("depth_unit", "m") != "m"
            or reading.get("unit", "m") != "m" or reading.get("pixel_unit", "px") != "px"
            or not _id(reading.get("measurement_ref"))
            or not all(_number(reading.get(k)) and reading[k] >= 0
                       for k in ("depth_m", "depth_error_m", "center_error_px"))
            or reading["depth_m"] <= reading["depth_error_m"]):
        return None, "calibrated_measurement_required"
    x, y = result["center_px"]
    z = reading["depth_m"]
    center_ok = _margin(min(x - bounds[0], y - bounds[1], bounds[2] - x, bounds[3] - y),
                        reading["center_error_px"])
    depth_ok = _margin(min(z - depth[0], depth[1] - z), reading["depth_error_m"])
    result.update(profile_ref=profile["profile_ref"], measurement_ref=reading["measurement_ref"],
                  center_in_window=center_ok, depth_in_range=depth_ok)
    if center_ok is False or depth_ok is False:
        return False, "center_outside_profile" if center_ok is False else "depth_outside_profile"
    if center_ok is None or depth_ok is None:
        return None, "measurement_straddles_limit"
    return True, "view_within_skill_limits"


def review_operation_view(inventory, *, skill, target, navigation=None, envelope=None, attempts=0, budget=1):
    """Assess one reviewed TopAgent camera inventory or review_rack_frame result.

    target uses target_label, optional scalar attributes and optional instance_id.
    navigation is the trusted same-request stop/handoff/fresh-frame review.
    attempts counts prior follow-up observations or changes of station, never
    the first view. All returned followups are suggestions for the host.

    The optional envelope contains a trusted, camera-specific skill profile
    (see _PROFILE) and its matching independent RGB-D measurement. Limits use
    detector box centre (pixels, top left origin) and optical depth (metres).
    Measurement binds the camera and detector receipts to one object and gives
    depth_m, depth_error_m and center_error_px. There are no default tolerances.
    """
    if (not _id(skill) or not isinstance(target, dict) or not _id(target.get("target_label"))
            or not target.keys() <= {"target_label", "attributes", "instance_id"}
            or "instance_id" in target and not _id(target["instance_id"])
            or not isinstance(target.get("attributes", {}), dict)
            or any(not _id(k) or k in ("id", "object_id", "instance_id", "row")
                   or not (_id(v) and v != "unknown" or type(v) in (bool, int))
                   for k, v in target.get("attributes", {}).items())
            or any(type(n) is not int or n < 0 for n in (attempts, budget))):
        raise ValueError("invalid skill, target or observation budget")
    report = dict(skill=skill, target_label=target["target_label"], target_id=None, target_source=None,
                  visible=None, within_envelope=None, candidate_ids=[], center_offset_px=None,
                  attempts_remaining=max(0, budget - attempts), execution_authorized=False,
                  sent=False, physical_result_verified=False, allows_motion=False)

    def finish(status, reason, followup=None):
        if status in ("needs_observation", "reselect_station", "needs_skill_evidence") and attempts >= budget:
            return dict(report, status="paused", reason="budget_exhausted", blocked_reason=reason, followup=None)
        return dict(report, status=status, reason=reason, followup=followup)

    # Keep visual diagnostics even when the frame predates the stop or no
    # navigation took place (e.g. the independent read-only B trial).
    rack = inventory if isinstance(inventory, dict) and "inventory" in inventory else None
    data = rack["inventory"] if rack else inventory
    issue = "missing_camera_frame"
    if isinstance(data, dict):
        try:
            issue = _input_issue(data)
            if not issue and not _coral(data):
                issue = "unlinked_camera_frame"
            if not issue:
                report.update({k: data[k] for k in (*_LINK, "evidence_ref")})
                issue = _view(data, target, report)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            issue = "invalid_camera_evidence"
    report["visual_reason"] = issue
    if (not _external(navigation) or not _id(navigation.get("request_id"))
            or navigation.get("execution_authorized") is not False):
        return finish("paused", "navigation_review_required")
    report["request_id"] = navigation["request_id"]
    for key in ("arrival_verified", "stop_verified", "control_returned"):
        if navigation.get(key) is not True:
            return finish("paused", key + "_required")
    if navigation.get("status") != "confirmed":
        return finish("paused", "navigation_unconfirmed")
    if "image_sha256" not in report:
        return finish("needs_observation", issue, "request_fresh_frame")
    if (not _matches(navigation, **{k: report[k] for k in _LINK}) or not _consistent(data, navigation)
            or data.get("after_call_id") not in (None, navigation["request_id"])):
        return finish("paused", "navigation_frame_mismatch")
    if navigation.get("fresh_frame") is not True:
        return finish("needs_observation", "post_stop_exposure_unverified", "request_fresh_frame")
    if issue in ("placement_conflict", "target_not_available"):
        return finish("paused", issue)
    if issue != "frame_local_candidate":
        if issue in ("no_matching_detection", "candidate_occluded", "incomplete_target_bounds"):
            return finish("needs_observation", issue, "change_view")
        if issue in ("detector_category_unsupported", "detector_does_not_list_colored_cup_instances"):
            return finish("needs_observation", issue, "change_recognition_source")
        return finish("needs_observation", issue, "review_target")
    if skill in (SHELF, "shelve_bowl"):
        # Recompute the task facts from the inventory. Ignore any attached
        # summary that claims vacancy or support without linked evidence.
        needs = observation_needs(data, "05")
        for fact in needs["facts"].values():
            if fact["status"] == "conflict":
                return finish("paused", fact["reason"])
        if rack and rack.get("reason"):
            return finish("needs_observation", rack["reason"], "review_rack_frame")
        if needs["followups"]:
            first = needs["followups"][0]
            return finish("needs_observation", needs["facts"][first["fact"]]["reason"], first["kind"])
        if needs["facts"]["pink_bowl_candidate"]["value"] != report["target_id"]:
            return finish("paused", "shelf_target_mismatch")
    if "center_px" not in report or report["target_source"] != "automatic":
        return finish("needs_skill_evidence", "independent_target_bounds_required")
    inside, reason = _within(envelope, data, report)
    report["within_envelope"] = inside
    if inside is None:
        return finish("needs_skill_evidence", reason)
    if not inside:
        return finish("reselect_station", reason, "review_new_station")
    return finish("host_review", reason, "review_skill_preconditions")
