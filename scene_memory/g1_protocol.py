"""Pure RealWorldG1 command descriptions and conservative local receipt replay.

No ROS/SDK imports, publishing, services, control, or semantic task feedback.
Local ordering/binding cannot authenticate remote ownership or physical success.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from copy import deepcopy
import json
import math
from typing import Any, TypedDict


class ReviewedMapTarget(TypedDict):
    frame_id: str
    reference_point: str
    x: float
    y: float
    yaw: float
    stamp_sec: int
    stamp_nanosec: int
    reviewed: bool


class LocalBinding(TypedDict):
    task_id: str
    step_id: str
    object_id: str
    context_digest: str
    map_version: str


class CommandBundle(TypedDict):
    goal: dict[str, Any]
    start: dict[str, Any]
    stop: dict[str, Any]
    cancel: dict[str, Any]
    sidecar: dict[str, Any]


_ACTIVE = {"plan", "plan_wait", "turn", "turn_settle", "turn_out", "turn_out_settle", "walk", "walk_settle", "obstacle"}
_ARRIVED = "Arrived within 0.50 m"
_TARGET_KEYS = {"frame_id", "reference_point", "x", "y", "yaw", "stamp_sec", "stamp_nanosec", "reviewed"}
_BINDING_KEYS = {"task_id", "step_id", "object_id", "context_digest", "map_version"}


def _shape(value, keys):
    if type(value) is not dict or not all(type(key) is str for key in value) or set(value) != keys:
        raise ValueError("unexpected protocol fields")


def _text(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected an original nonblank string")
    return value


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("expected an original int/float, not bool or coerced text")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("number outside finite range") from error
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


def _integer(value, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError("expected an original integer in range")
    return value


def _stamp(value):
    _shape(value, {"sec", "nanosec"})
    _integer(value["sec"], 0, 2147483647)
    _integer(value["nanosec"], 0, 999999999)


def _encode(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("expected finite JSON data") from error


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite JSON constant")


def _copy_json(value):
    if type(value) is dict:
        # Validate original Python values before any JSON encoder can coerce them.
        try:
            return deepcopy(value)
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            raise ValueError("invalid protocol dict") from error
    if type(value) is not str:
        raise ValueError("expected JSON string or dict")
    try:
        return json.loads(value, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("invalid protocol JSON") from error


def build_command_bundle(target: ReviewedMapTarget, binding: LocalBinding) -> CommandBundle:
    """Describe map/IMU-XY commands from an independently reviewed explicit target."""
    _shape(target, _TARGET_KEYS)
    _shape(binding, _BINDING_KEYS)
    if type(target["frame_id"]) is not str or target["frame_id"] != "map":
        raise ValueError("target must explicitly use map; no frame conversion is performed")
    if type(target["reference_point"]) is not str or target["reference_point"] != "imu_xy":
        raise ValueError("target must explicitly be reviewed for the IMU XY reference point")
    if target["reviewed"] is not True:
        raise ValueError("independent target review is required")
    x, y, yaw = (_number(target[key]) for key in ("x", "y", "yaw"))
    stamp = {"sec": target["stamp_sec"], "nanosec": target["stamp_nanosec"]}
    _stamp(stamp)
    for value in binding.values():
        _text(value)
    return {
        "goal": {"topic": "/g1/live_bev/goal_2d", "type": "geometry_msgs/msg/PoseStamped", "payload": {
            "header": {"frame_id": "map", "stamp": dict(stamp)},
            "pose": {"position": {"x": x, "y": y, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}},
        "start": {"service": "/g1/navigation/start", "type": "std_srvs/srv/Trigger", "request": {}},
        "stop": {"service": "/g1/navigation/stop", "type": "std_srvs/srv/Trigger", "request": {}},
        "cancel": {"topic": "/g1/navigation/cancel", "type": "std_msgs/msg/Empty", "payload": {}},
        "sidecar": {"binding": dict(binding), "reviewed_target": dict(target), "reference_point": "imu_xy",
                    "binding_scope": "local_only_not_remote_echo", "goal_z_scope": "2d_wire_convention_not_measurement",
                    "robot_pose_z_scope": "upstream_display_height_not_measurement",
                    "yaw_scope": "input_orientation_not_terminal_yaw_guarantee",
                    "association_verified": False, "physical_completion_verified": False}}


def _trigger(response):
    response = _copy_json(response)
    _shape(response, {"success", "message"})
    if type(response["success"]) is not bool:
        raise ValueError("Trigger success must be an original bool")
    _text(response["message"])
    return response


def _status(value):
    status = _copy_json(value)
    _shape(status, {"active", "state", "message", "stg"})
    if type(status["active"]) is not bool:
        raise ValueError("active must be an original bool")
    state, message = _text(status["state"]), _text(status["message"])
    if state not in _ACTIVE | {"idle"} or status["active"] != (state != "idle"):
        raise ValueError("unknown or contradictory Navigation state")
    if status["active"] and (message == _ARRIVED or message in {
            "Stopped by user", "Goal redrawn; press Start Navigation", "Localization stopped or map reset",
            "No valid STG; navigation stopped"} or message.startswith("Navigation stopped:")):
        raise ValueError("active state conflicts with terminal message")
    if status["stg"] is not None:
        if type(status["stg"]) is not list or len(status["stg"]) != 2:
            raise ValueError("stg must be null or a two-number JSON array")
        for number in status["stg"]:
            _number(number)
    return status


def _pose(value):
    pose = _copy_json(value)
    _shape(pose, {"header", "pose"})
    _shape(pose["header"], {"stamp", "frame_id"})
    if type(pose["header"]["frame_id"]) is not str or pose["header"]["frame_id"] != "map":
        raise ValueError("robot pose must explicitly use map")
    _stamp(pose["header"]["stamp"])
    _shape(pose["pose"], {"position", "orientation"})
    _shape(pose["pose"]["position"], {"x", "y", "z"})
    _shape(pose["pose"]["orientation"], {"x", "y", "z", "w"})
    xyz = {key: _number(value) for key, value in pose["pose"]["position"].items()}
    qx, qy, qz, qw = (_number(pose["pose"]["orientation"][key]) for key in ("x", "y", "z", "w"))
    norm = math.hypot(qx, qy, qz, qw)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("quaternion norm must be finite and at least 1e-9, matching the node threshold")
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return pose, (xyz["x"], xyz["y"], yaw)  # z is upstream display height, not a measurement.


@dataclass(frozen=True)
class _State:
    sequence: int = 0
    start_sequence: int | None = None
    start_accepted: bool | None = None
    activity_sequence: int | None = None
    arrival_sequence: int | None = None
    pose_sequence: int | None = None
    pose_json: str | None = None
    pose_planar: tuple[float, float, float] | None = None
    status_json: str | None = None
    phase: str = "awaiting_start_response"
    closed: bool = False
    navigation_reported_arrival: bool = False
    goal_distance: float | None = None
    start_response_json: str | None = None
    stop_response_json: str | None = None
    cancel_sequence: int | None = None


class G1ReplaySession:
    """One local attempt. Sequence is receipt order, never remote attribution."""
    def __init__(self, bundle: CommandBundle):
        incoming = _copy_json(bundle)
        _shape(incoming, {"goal", "start", "stop", "cancel", "sidecar"})
        if type(incoming["sidecar"]) is not dict:
            raise ValueError("missing local sidecar")
        sidecar = incoming["sidecar"]
        if not {"reviewed_target", "binding"}.issubset(sidecar):
            raise ValueError("missing reviewed target or local binding")
        rebuilt = build_command_bundle(sidecar["reviewed_target"], sidecar["binding"])
        if _encode(incoming) != _encode(rebuilt):
            raise ValueError("bundle differs from its validated local target/binding")
        self._bundle_json = _encode(rebuilt)
        self._target_xy = tuple(float(sidecar["reviewed_target"][key]) for key in ("x", "y"))
        self._state = _State()

    def _next(self, sequence):
        _integer(sequence, 1)
        if sequence <= self._state.sequence:
            raise ValueError("local sequence must strictly increase; duplicates/rollback rejected")
        return replace(self._state, sequence=sequence)

    def _arrival(self, state):
        eligible = not state.closed or state.navigation_reported_arrival or state.phase == "arrival_pose_conflict"
        if (eligible and state.start_accepted is True and state.activity_sequence is not None
                and state.arrival_sequence is not None and state.pose_sequence is not None
                and state.pose_sequence > state.activity_sequence):
            distance = math.hypot(state.pose_planar[0] - self._target_xy[0], state.pose_planar[1] - self._target_xy[1])
            if not math.isfinite(distance) or distance > .50:
                return replace(state, phase="arrival_pose_conflict", navigation_reported_arrival=False,
                    goal_distance=distance if math.isfinite(distance) else None)
            return replace(state, phase="navigation_reported_arrival", navigation_reported_arrival=True,
                closed=True, goal_distance=distance)
        return state

    def _commit(self, state):
        self._state = state
        return self.snapshot()

    def record_start_response(self, response: dict, *, sequence: int) -> dict:
        state = self._next(sequence)
        response = _trigger(response)
        if state.start_sequence is not None:
            raise ValueError("one start response per session; use a new session for a new attempt")
        if state.cancel_sequence is not None or (state.stop_response_json is not None
                and json.loads(state.stop_response_json)["success"] is True):
            raise ValueError("attempt already locally cancelled/stopped; a late start response cannot revive it")
        return self._commit(replace(state, start_sequence=sequence, start_accepted=response["success"],
            start_response_json=_encode(response), activity_sequence=None, arrival_sequence=None,
            phase="start_accepted" if response["success"] else "start_rejected", closed=not response["success"]))

    def record_status(self, status: str | dict, *, sequence: int) -> dict:
        state = self._next(sequence)
        status = _status(status)
        state = replace(state, status_json=_encode(status))
        message = status["message"]
        if status["active"]:
            waiting = status["state"] in {"obstacle", "plan_wait"} or message in {"Waiting for pose", "Waiting for map update"}
            if state.start_accepted is True and not state.closed:
                state = replace(state, activity_sequence=state.activity_sequence or sequence, arrival_sequence=None,
                    phase="active_waiting" if waiting else "active", navigation_reported_arrival=False, goal_distance=None)
            else:
                state = replace(state, phase="activity_unassociated", navigation_reported_arrival=False, arrival_sequence=None)
        elif message == _ARRIVED:
            if not state.navigation_reported_arrival:
                if state.start_accepted is True and state.activity_sequence is not None and not state.closed:
                    state = replace(state, arrival_sequence=sequence, phase="arrival_insufficient_pose")
                else:
                    state = replace(state, arrival_sequence=None, phase="arrival_unassociated")
        else:
            phases = {"Goal redrawn; press Start Navigation": "goal_redrawn_reported",
                "No valid STG; navigation stopped": "no_stg_reported", "Stopped by user": "stop_reported",
                "Localization stopped or map reset": "cancel_reported"}
            phase = phases.get(message, "source_error_reported" if message.startswith("Navigation stopped:") else "idle_unassociated")
            state = replace(state, phase=phase, activity_sequence=None, arrival_sequence=None,
                navigation_reported_arrival=False, closed=state.closed or state.activity_sequence is not None or phase != "idle_unassociated")
        return self._commit(self._arrival(state))

    def record_pose(self, pose_stamped: dict, *, sequence: int) -> dict:
        state = self._next(sequence)
        pose, planar = _pose(pose_stamped)
        state = replace(state, pose_sequence=sequence, pose_json=_encode(pose), pose_planar=planar)
        return self._commit(self._arrival(state))

    def record_stop_response(self, response: dict, *, sequence: int) -> dict:
        state = self._next(sequence)
        response = _trigger(response)
        state = replace(state, stop_response_json=_encode(response), phase="stop_reported" if response["success"] else "stop_rejected")
        if response["success"]:
            state = replace(state, closed=True, activity_sequence=None, arrival_sequence=None, navigation_reported_arrival=False)
        return self._commit(state)

    def record_cancel_request(self, *, sequence: int) -> dict:
        state = self._next(sequence)
        return self._commit(replace(state, cancel_sequence=sequence, phase="cancel_requested", closed=True,
            activity_sequence=None, arrival_sequence=None, navigation_reported_arrival=False))

    def snapshot(self) -> dict:
        state = self._state
        return {"bundle": json.loads(self._bundle_json), "sequence": state.sequence, "phase": state.phase,
            "start_accepted": state.start_accepted, "start_sequence": state.start_sequence,
            "activity_sequence": state.activity_sequence, "arrival_sequence": state.arrival_sequence,
            "pose_sequence": state.pose_sequence, "last_status": json.loads(state.status_json) if state.status_json else None,
            "last_pose_stamped": json.loads(state.pose_json) if state.pose_json else None,
            "reported_planar_pose": dict(zip(("x", "y", "yaw"), state.pose_planar)) if state.pose_planar else None,
            "reported_goal_distance_m": state.goal_distance, "pose_z_scope": "upstream_display_height_not_measurement",
            "session_closed": state.closed, "start_response": json.loads(state.start_response_json) if state.start_response_json else None,
            "stop_response": json.loads(state.stop_response_json) if state.stop_response_json else None,
            "cancel_request_sequence": state.cancel_sequence, "cancel_acknowledged": False,
            "navigation_reported_arrival": state.navigation_reported_arrival, "high_level_task_feedback": None,
            "association_verified": False, "physical_completion_verified": False,
            "evidence_scope": "local reception ordering only; no remote ID/time/map echo or physical authentication"}


__all__ = ["ReviewedMapTarget", "LocalBinding", "CommandBundle", "build_command_bundle", "G1ReplaySession"]
