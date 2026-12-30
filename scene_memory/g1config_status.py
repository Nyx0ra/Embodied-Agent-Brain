"""Use the existing field dashboard as diagnostics. It has no controller FSM."""
import re

from .desk_placement import _number
from .topagent_effect import _external
from .v6_log import _require


_FEEDBACK = {
    "G1 本体": "body", "双臂反馈": "arms", "Inspire": "hands", "D435i": "camera",
    "MID-360": "imu", "雷达点云": "cloud_publisher", "FAST-LIO": "odometry",
    "手臂桥": "arm_bridge", "DexHand": "skill_socket",
}
_LOCK = ("exclusive", "shared", "not_observed", "unknown")


def _signals(rows):
    _require(isinstance(rows, list) and len(rows) == len(_FEEDBACK), "incomplete_dashboard")
    result = {}
    for row in rows:
        _require(isinstance(row, (tuple, list)) and len(row) == 3, "invalid_dashboard_row")
        label, state, detail = row
        _require(label in _FEEDBACK and _FEEDBACK[label] not in result and isinstance(detail, str)
                 and (type(state) is bool or state is None), "invalid_dashboard_row")
        name = _FEEDBACK[label]
        if name in ("skill_socket", "arm_bridge"):
            if state is True:
                _require(detail == ("监听中" if name == "arm_bridge" else "Skill 接口"),
                         "conflicting_listener_state")
                value = "listening"
            else:
                value = "absent" if state is None and detail == "未监听" else "unknown"
        elif state is True:
            if name in ("body", "arms", "hands", "imu", "odometry"):
                match = re.fullmatch(r"([0-9]{1,3}) ms", detail)
                _require(match and int(match[1]) <= 500, "conflicting_feedback_age")
            value = "online"
        else:
            value = "offline" if state is False else "unknown"
        result[name] = value
    return result


def review_g1config_status(snapshot, *, now=None, clock_id=None, fixed_click=False):
    """Review raw read_status.py output. Without a local clock this is archival.

    A host passes its own current monotonic time and boot clock id. They
    must not be copied from an incoming file. Readiness is limited to the
    observed channel, even if every service is present.
    """
    result = dict(status="unknown", current=False, sent=False, retry_allowed=False,
                  execution_authorized=False, physical_result_verified=False,
                  control_owner="unknown", stop_verified=False, control_returned=False)
    try:
        _require(_external(snapshot), "original_dashboard_required")
        if fixed_click is True and snapshot.get("source") == "g1config.dashboard.fixed_click":
            omitted = {"MID-360", "雷达点云", "FAST-LIO"}
            _require(all([name, None, "not_sampled"] in snapshot["rows"] for name in omitted),
                     "invalid_fixed_diagnostic_scope")
        else:
            _require(snapshot.get("source") == "g1config.dashboard.sample", "original_dashboard_required")
        start, end = snapshot["started_s"], snapshot["sampled_s"]
        _require(_number(start) and _number(end) and 0 <= start <= end
                 and type(snapshot["observed_unix_ns"]) is int and snapshot["observed_unix_ns"] > 0
                 and re.fullmatch("[0-9a-f]{16}", snapshot["clock_id"]), "invalid_status_clock")
        signals = _signals(snapshot["rows"])
        ports = [signals[k] for k in ("arm_bridge", "skill_socket")]
        channels = snapshot["channels"]
        _require(isinstance(channels, dict) and all(channels[k] in _LOCK for k in ("body", "arm", "nav"))
                 and all(type(channels[k]) is bool for k in ("interlock", "field_pending"))
                 and (channels["handoff_session"] is None or type(channels["handoff_session"]) is bool),
                 "invalid_channel_evidence")
        blockers = [k for k in ("interlock", "field_pending", "handoff_session") if channels[k] is not False]
        if channels["body"] == "exclusive":
            blockers.append("body_reserved")
        if "unknown" in (channels["body"], channels["arm"], channels["nav"]):
            blockers.append("channel_status_unknown")
        if channels["arm"] != "exclusive" and "listening" in ports:
            blockers.append("arm_ownership_unconfirmed")
        if channels["body"] != "shared" and "exclusive" in (channels["nav"], channels["arm"]):
            blockers.append("inconsistent_channel_locks")
        result.update(
            signals=signals, channels=channels.copy(), blockers=blockers,
            observed_unix_ns=snapshot["observed_unix_ns"],
            dexhand_service=("unknown" if "unknown" in ports else
                             "offline" if "absent" in ports else "online"),
            camera_reported_online=signals["camera"] == "online",
        )
        if now is None and clock_id is None:
            return dict(result, status="archived", reason="current_state_not_checked")
        _require(clock_id == snapshot["clock_id"], "different_status_clock")
        _require(_number(now) and end <= now and now - start <= .25, "status_not_current")
        # A listener and a local lock do not demonstrate standstill or SDK ownership.
        return dict(result, current=True, status="hold" if blockers else "observed")
    except ValueError as exc:
        return dict(result, reason=str(exc))
    except (AttributeError, KeyError, TypeError, OverflowError):
        return dict(result, reason="invalid_status_snapshot")
