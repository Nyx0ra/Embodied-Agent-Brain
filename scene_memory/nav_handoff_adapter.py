"""Host-side intake for Cai's ROS2 NavigateTo TCP bridge. No network operations.

The request shape (goal.g_x/g_y/g_yaw in m/rad, coordinate_frame) and the
PoseStamped result are the supported bridge contract. The map revision and
TCP/Action/native-call correspondence come from the host's same-run capture.
In particular a ROS Goal UUID is not inferred from a TCP request ID. This
adapter records the navigation estimate at the radar IMU, without converting
it to a base or manipulation frame. Records are written by the one Memory
owner, outside the planner tool registry.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import atan2, hypot, isfinite, pi
from threading import RLock
from uuid import NAMESPACE_URL, UUID, uuid5

from primitive_vla.contracts import Domain, Record
from primitive_vla.memory import Memory

from .handoff_review import HandoffScope, pose_errors
from .station_frame import validate_rgb_image


SOURCE = "state.brain.nav_handoff_adapter"
_WRITER = RLock()
_BOOL_CHECKS = {"standstill", "control_released", "handoff_accepted", "manually_aligned"}
_TEXT_CHECKS = {"end_effector", "posture", "load"}


@dataclass(frozen=True)
class NavigationCorrelation:
    """Host-side matched identifiers and reference to the original mapping."""

    navigation_call_id: str
    source_action_id: str
    request_id: str
    ros_goal_uuid: str
    source_ref: str


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def verified_blob(memory, ref):
    try:
        return (ref.uri.startswith("blob:") and memory.get_resource(ref.id) == ref
                and sha256(memory.read_resource(ref.id)).hexdigest() == ref.uri[5:])
    except (KeyError, OSError, ValueError):
        return False


def _result_payload(record):
    return (record.payload.get("result") or {}).get("payload", {})


def check_parking_pose(goal, final_pose, position_tolerance_m, yaw_tolerance_rad):
    """Compare a measured pose with the configured station in a common frame."""
    try:
        position, yaw = pose_errors(goal, final_pose)
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ValueError("navigation final_pose is invalid") from None
    if position > position_tolerance_m or yaw > yaw_tolerance_rad:
        raise ValueError("measured parking pose exceeds station tolerance")
    return position, yaw


def check_station_image(memory, refs, payload):
    if len(refs) != 1 or not verified_blob(memory, refs[0]):
        raise ValueError("missing or changed original camera frame")
    image = refs[0]
    validate_rgb_image(memory.read_resource(image.id), image.media_type)
    if ("image_sha256" in payload or "coral_meta" in payload) and payload.get("image_sha256") != image.uri[5:]:
        raise ValueError("camera evidence and image digest differ")


def review_household_station(memory, station, rows, end, stop, frame, scope):
    """Resolve arrival, independent standstill and a centered fresh frame at one station."""
    parked, stopped, captured = map(_result_payload, (end, stop, frame))
    for path in memory.journal.glob("*.json"):
        row = memory.evidence(path.stem)
        if (row.domain == Domain.EXECUTION and row.event_type == "tool_started" and row.call_id != end.call_id
                and row.payload.get("robot_id") == scope["robot_id"] and row.timestamp >= end.timestamp):
            raise ValueError("station superseded by motion")
    if (end.status != "completed" or parked.get("status") != "arrived"
            or parked.get("stop_confirmed") is not True or parked.get("control_released") is not True):
        raise ValueError("navigation did not confirm arrival, stop and control release")
    if any(source.get(k) != v for source in (parked, stopped, captured) for k, v in scope.items()):
        raise ValueError("station evidence belongs to another robot, request, map or frame")
    tolerances = station.position_tolerance_m, station.yaw_tolerance_rad
    check_parking_pose(station.parking_goal, parked.get("final_pose"), *tolerances)
    position, yaw = check_parking_pose(station.parking_goal, stopped.get("final_pose"), *tolerances)
    if (stopped.get("standstill") is not True or not stop.resource_refs
            or not all(verified_blob(memory, r) for r in stop.resource_refs)):
        raise ValueError("independent standstill missing")
    stand_off = stopped.get("stand_off_m")
    low, high = station.stand_off_range_m
    if stopped.get("table_id") != station.table_id or not _number(stand_off) or not low <= stand_off <= high:
        raise ValueError("measured stand-off outside station limits or table unbound")
    if stopped.get("navigation_call_id") != end.call_id or captured.get("navigation_call_id") != end.call_id:
        raise ValueError("standstill or frame attached to another native navigation call")
    freshness = captured.get("freshness_evidence_level")
    if freshness == "host_order_and_dedup_only":
        raise ValueError("fresh frame unproven: host order and deduplication alone cannot confirm freshness")
    if freshness != "provider_post_settled_verified":
        raise ValueError("post-stop freshness proof missing")
    proof = _object(captured.get("provider_frame_proof"))
    if (type(stopped.get("host_received_ns")) is not int or type(captured.get("host_requested_ns")) is not int
            or stopped["host_received_ns"] >= captured["host_requested_ns"]
            or not end.timestamp <= stop.timestamp <= frame.timestamp
            or type(proof.get("frame_seq")) is not int or proof["frame_seq"] < 0
            or not _named(proof.get("frame_seq_scope")) or not _named(proof.get("timestamp_source"))
            or captured.get("host_stop_record_id") != stop.id or proof.get("stop_record_id") != stop.id
            or not _number(proof.get("captured_at")) or proof["captured_at"] < 0
            or proof.get("post_settled_verified") is not True or proof.get("buffer_refreshed") is not True):
        raise ValueError("incomplete post-stop frame causality")
    check_station_image(memory, frame.resource_refs, captured)
    if (captured.get("table_id") != station.table_id or captured.get("item_id") != station.item_id
            or captured.get("table_correspondence_verified") is not True or captured.get("target_centered") is not True):
        raise ValueError("target table or centered target unconfirmed")
    for earlier in rows[:rows.index(frame)]:
        if earlier.source != station.camera_tool or earlier.event_type != "tool_finished":
            continue
        prior = _object(_result_payload(earlier).get("provider_frame_proof"))
        if any(ref.uri == frame.resource_refs[0].uri for ref in earlier.resource_refs) or (
                prior.get("frame_seq_scope") == proof["frame_seq_scope"]
                and type(prior.get("frame_seq")) is int and proof["frame_seq"] <= prior["frame_seq"]):
            raise ValueError("duplicate or regressed station frame")
    return {"position_error_m": position, "yaw_error_rad": yaw, "stand_off_m": stand_off,
            "final_pose": {k: stopped["final_pose"][k] for k in ("x", "y", "yaw")},
            "map_version": scope["map_version"], "coordinate_frame": scope["coordinate_frame"],
            "camera_resource_id": frame.resource_refs[0].id}


def _object(value):
    return value if isinstance(value, dict) else {}


def _record_id(session_id, scope, *parts):
    key = json.dumps([SOURCE, session_id, asdict(scope), *parts], sort_keys=True, ensure_ascii=False)
    return str(uuid5(NAMESPACE_URL, key))


def _journal(memory, session_id, task_id):
    records = (memory.evidence(path.stem) for path in memory.journal.glob("*.json"))
    return sorted((r for r in records if r.session_id == session_id and r.task_id == task_id),
                  key=lambda r: (r.timestamp, r.id))


def _navigation_events(records, scope, source):
    events = [r for r in records if r.domain == Domain.EXECUTION and
              r.event_type in ("tool_started", "tool_finished") and r.call_id == scope.navigation_call_id]
    if ([r.event_type for r in events] != ["tool_started", "tool_finished"]
            or any(r.source != source for r in events)):
        raise ValueError("matching native navigation start and finish required")
    return events


def _superseded(records, end):
    return any(r.event_type in ("user_input", "task_finished") or
               (r.domain == Domain.EXECUTION and r.event_type in ("tool_started", "tool_finished"))
               for r in records[records.index(end) + 1:])


def _append_once(memory, record):
    try:
        old = memory.evidence(record.id)
    except KeyError:
        memory.write(record)
        return
    if (old.payload != record.payload or old.source != record.source or old.event_type != record.event_type
            or old.session_id != record.session_id or old.task_id != record.task_id):
        raise ValueError("conflicting immutable handoff record")


def _evidence(memory, session_id, scope, check, value, origin, source_ref, *key, alignment_ros_stamp=None):
    fact = dict(scope=asdict(scope), check=check, value=value, origin=origin)
    payload = {"handoff_evidence": fact, "source_ref": source_ref}
    if alignment_ros_stamp is not None:
        payload["alignment_ros_stamp"] = alignment_ros_stamp
    record = Record(session_id, scope.task_id, SOURCE, Domain.STATE, "handoff_evidence", "recorded",
                    payload, id=_record_id(session_id, scope, check, *key))
    _append_once(memory, record)
    return record.id


def _pose(frame, revision, x, y, yaw):
    if not _named(frame) or not all(_number(v) for v in (x, y, yaw)) or abs(yaw) > pi:
        return None
    return dict(frame_id=frame, map_version=revision, reference_point="radar_imu",
                pose=dict(x=x, y=y, yaw=yaw))


def _ros_ns(stamp):
    stamp = _object(stamp)
    if (type(stamp.get("sec")) is not int or type(stamp.get("nanosec")) is not int
            or not 0 <= stamp["nanosec"] < 1_000_000_000):
        return None
    return stamp["sec"] * 1_000_000_000 + stamp["nanosec"]


def _measured_pose(stamped, revision):
    header = _object(stamped.get("header"))
    if _ros_ns(header.get("stamp")) is None:
        return None
    pose = _object(stamped.get("pose"))
    pos, rot = _object(pose.get("position")), _object(pose.get("orientation"))
    q = [rot.get(k) for k in ("x", "y", "z", "w")]
    if not all(_number(v) for v in q):
        return None
    # Scale before normalizing: both subnormals and very large, finite inputs
    # can otherwise round a norm to zero/inf or lose meaningful direction.
    scale = max(abs(v) for v in q)
    if scale == 0 or not isfinite(hypot(*q)):
        return None
    q = [v / scale for v in q]
    norm = hypot(*q)
    x, y, z, w = (v / norm for v in q)
    yaw = atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return _pose(header.get("frame_id"), revision, pos.get("x"), pos.get("y"), yaw)


def _wire(value):
    # Preserve wire scalar types (in particular JSON booleans versus integers).
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _invalidate(memory, session_id, declaration, reason, source):
    """Persist contradicting evidence against the active pose, including on retry."""
    scope = HandoffScope(**declaration.payload["handoff_snapshot"]["scope"])
    digest = sha256(source.encode()).hexdigest()
    record = Record(session_id, scope.task_id, SOURCE, Domain.STATE, "handoff_evidence", "conflict",
                    {"handoff_evidence": dict(scope=asdict(scope), check="measured_pose", value=None, origin="system"),
                     "invalidated_navigation_call_id": scope.navigation_call_id, "reason": reason,
                     "source": source, "capture_record_id": declaration.id},
                    id=_record_id(session_id, scope, "invalidated", reason, digest))
    _append_once(memory, record)


def write_navigation_snapshot(memory: Memory, *, session_id: str, scope: HandoffScope,
                              map_version: str, request: dict, response: dict,
                              correlation: NavigationCorrelation,
                              navigation_source: str = "execution.g1.navigate_to_station") -> int:
    """Publish one host-selected snapshot and its two independent pose records.

    Serialize snapshot admission in the single-process host. The declaration
    reserves the generation and retains the raw capture before pose records are
    written: an interrupted write stays unknown and can be replayed verbatim.
    Confirmation facts arrive separately. Missing/failed terminal poses are
    left absent; requested tolerances are retained solely in the raw packet.
    """
    if not all(_named(v) for v in (session_id, map_version, navigation_source, *asdict(scope).values(),
                                   *asdict(correlation).values())):
        raise ValueError("incomplete navigation capture identity")
    if (scope.navigation_call_id != correlation.navigation_call_id
            or scope.navigation_goal_id != correlation.ros_goal_uuid
            or UUID(correlation.ros_goal_uuid).int == 0
            or request.get("type") != "navigate" or response.get("type") != "result"
            or request.get("source_action_id") != correlation.source_action_id
            or request.get("request_id") != correlation.request_id
            or response.get("request_id") != correlation.request_id):
        raise ValueError("navigation capture identities do not match")
    data = _object(response.get("data"))
    result = _object(data.get("result"))
    for packet in (request, response, data):
        for key in ("request_id", "source_action_id", "ros_goal_uuid"):
            if key in packet and packet[key] != getattr(correlation, key):
                raise ValueError(f"conflicting captured {key}")
    stamped = _object(result.get("final_pose"))
    goal = _object(request.get("goal"))
    pose_metadata = dict(position_unit="m", angle_unit="rad", reference_point="radar_imu", map_version=map_version)
    requested = _pose(request.get("coordinate_frame"), map_version,
                      goal.get("g_x"), goal.get("g_y"), goal.get("g_yaw"))
    measured = _measured_pose(stamped, map_version)
    declaration_id = _record_id(session_id, scope, "declaration")
    with _WRITER:
        records = _journal(memory, session_id, scope.task_id)
        start, end = _navigation_events(records, scope, navigation_source)
        trace = dict(action="/nav/navigate_to", correlation=asdict(correlation), request=request,
                     response=response, execution_end_record_id=end.id, **pose_metadata)
        declarations = [r for r in records if r.domain == Domain.STATE and r.event_type == "handoff_snapshot"]
        old = next((r for r in declarations if r.id == declaration_id), None)
        for row in declarations:
            if row.source == SOURCE:
                linked = row.payload["capture"]["correlation"]
                if linked["navigation_call_id"] != correlation.navigation_call_id and (
                        linked["ros_goal_uuid"] == correlation.ros_goal_uuid or linked["request_id"] == correlation.request_id):
                    raise ValueError("transport IDs already belong to another native navigation call")
        replay = old is not None and _wire(old.payload.get("capture")) == _wire(trace)
        if _superseded(records, end):
            if replay:
                return old.payload["handoff_snapshot"]["generation"]
            raise ValueError("navigation interval has already been superseded")

        same_nav = [r for r in declarations if r.source == SOURCE and
                    r.payload["handoff_snapshot"]["scope"]["navigation_call_id"] == scope.navigation_call_id]
        active = max(same_nav, key=lambda r: r.payload["handoff_snapshot"]["generation"], default=None)
        native_request = _object(start.payload.get("arguments"))
        native_response = _object(_object(end.payload.get("result")).get("payload"))
        for native, incoming in ((native_request, request), (native_response, response)):
            if "type" in native and _wire(native) != _wire(incoming):
                raise ValueError("packet differs from native navigation execution record")
        if active is not None and _wire(active.payload["capture"]) != _wire(trace):
            _invalidate(memory, session_id, active, "conflicting terminal packet", _wire(trace))
            raise ValueError("conflicting packet for immutable navigation call")
        for node in (request, goal, response, data, result, stamped,
                     _object(stamped.get("header")), _object(stamped.get("pose"))):
            for key, expected in pose_metadata.items():
                if key in node and node[key] != expected:
                    raise ValueError(f"captured {key} disagrees with the navigation contract")
        if old is not None:
            if not replay:
                raise ValueError("snapshot id already owned by another capture")
            generation = old.payload["handoff_snapshot"]["generation"]
        else:
            if any(r.payload.get("invalidated_navigation_call_id") == scope.navigation_call_id
                   for r in records if r.source == SOURCE):
                raise ValueError("navigation measurement invalidated; obtain a fresh measured pose")
            generation = 1
            for row in declarations:
                decl = _object(row.payload.get("handoff_snapshot"))
                prior = _object(decl.get("scope"))
                if (prior.get("navigation_call_id") == scope.navigation_call_id
                        and prior.get("snapshot_id") == scope.snapshot_id):
                    raise ValueError("snapshot id already owned by another declaration")
                if type(decl.get("generation")) is not int or decl["generation"] <= 0:
                    raise ValueError("prior declaration lacks valid generation")
                generation = max(generation, decl["generation"] + 1)
            _append_once(memory, Record(session_id, scope.task_id, SOURCE, Domain.STATE,
                                        "handoff_snapshot", "recorded",
                                        {"handoff_snapshot": dict(scope=asdict(scope), generation=generation),
                                         "capture": trace}, id=declaration_id))
        if requested is not None:
            _evidence(memory, session_id, scope, "requested_goal", requested, "system", declaration_id, "request")
        if (end.status == "completed" and type(data.get("ros_goal_status")) is int and data["ros_goal_status"] == 4 and
                result.get("success") is True and result.get("reason") == "arrived" and measured is not None):
            _evidence(memory, session_id, scope, "measured_pose", measured, "system", declaration_id, "result")
        return generation


def write_handoff_confirmation(memory: Memory, *, session_id: str, scope: HandoffScope,
                               check: str, value: str | bool, origin: str, source_ref: str,
                               alignment_ros_stamp: dict | None = None) -> str:
    """Host callback for an independent system observation or signed human report.

    source_ref identifies the original acknowledgement/record for this exact
    snapshot. A physical adjustment requires a new measurement and snapshot.
    """
    if origin not in ("system", "human") or not _named(source_ref):
        raise ValueError("confirmation requires a system/human source and its original reference")
    if not ((check in _BOOL_CHECKS and type(value) is bool) or (check in _TEXT_CHECKS and _named(value))):
        raise ValueError("invalid handoff confirmation check or value")
    with _WRITER:
        declaration = memory.evidence(_record_id(session_id, scope, "declaration"))
        end = memory.evidence(declaration.payload["capture"]["execution_end_record_id"])
        records = _journal(memory, session_id, scope.task_id)
        if _superseded(records, end):
            raise ValueError("navigation interval has already been superseded")
        if check == "manually_aligned" and value is True:
            # A human movement after (or not orderable against) the recorded
            # pose invalidates that pose across all snapshots of the same call.
            bridge_data = _object(declaration.payload["capture"]["response"].get("data"))
            stamped = _object(_object(bridge_data.get("result")).get("final_pose"))
            pose_ns = _ros_ns(_object(stamped.get("header")).get("stamp"))
            aligned_ns = _ros_ns(alignment_ros_stamp)
            if pose_ns is None or aligned_ns is None or aligned_ns >= pose_ns:
                active = max((r for r in records if r.source == SOURCE and r.event_type == "handoff_snapshot"
                              and r.payload["handoff_snapshot"]["scope"]["navigation_call_id"] == scope.navigation_call_id),
                             key=lambda r: r.payload["handoff_snapshot"]["generation"])
                _invalidate(memory, session_id, active, "measurement predates or cannot be ordered against alignment",
                            _wire({"source_ref": source_ref, "origin": origin, "alignment_ros_stamp": alignment_ros_stamp}))
        return _evidence(memory, session_id, scope, check, value, origin, source_ref,
                         "confirmation", source_ref, origin, value, alignment_ros_stamp=alignment_ros_stamp)
