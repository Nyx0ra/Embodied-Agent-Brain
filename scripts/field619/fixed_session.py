"""Passive live selection for one host-owned fixed trial. No execution endpoint."""
from copy import deepcopy
from pathlib import Path
from time import monotonic, time_ns

from scene_memory.action_evidence import _id
from scene_memory.field_camera import FieldCamera
from scene_memory.field_cup_return import _identity, _owner
from scene_memory.fixed_bridge import _foreground
from scene_memory.fixed_pixel import fixed_selection
from scene_memory.v6_log import _matches, _require
from . import fixed_probe as probe
from .read_status import _channels, prepare_snapshot, workstation_clock_id


def current_ownership(window):
    """Recheck the original socket, foreground process, arm lock and interlocks.

    Never acquire the lock or connect to the bridge. A lock with an absent,
    inherited or different PID cannot establish this bridge's ownership.
    """
    start = monotonic()
    root = Path.home() / "robot"
    socket = root / "grasp" / ".arm.sock"
    identity = _identity(socket)
    pid = _owner(socket)
    _require(_matches(window, pid=pid, bridge_id=identity), "bridge_changed")
    channels, arm_owner = _channels(root / "g1config", with_arm_owner=True)
    ticks = None
    if window["source"] == "bridge_tmux":
        log_id, ticks = _foreground(pid, window["pane"]["tty"])
        _require(log_id == window["log_id"], "bridge_changed")
    _require(_identity(socket) == identity, "bridge_changed")
    return dict(source="workstation_bridge", pid=pid, bridge_id=identity, process_ticks=ticks,
                arm_owner_pid=arm_owner, channels=channels, clock_id=workstation_clock_id(),
                started_s=start, sampled_s=monotonic(), observed_unix_ns=time_ns())


class SelectedCamera(FieldCamera):
    """Keep the displayed pair. Only view3 is a normal post-handoff read."""
    prompt = click = None

    def _dexhand_pair(self, on_event):
        if self.log.attempt == 3 and self.prompt is None:
            return super()._dexhand_pair(on_event)
        _require(self.prompt is not None and self.log.attempt in (1, 2), "live_selection_required")
        action, note, bridge_ref = self.prompt
        self.prompt = None
        on_event(dict(phase="opening"))
        (meta, jpeg, depth), click = probe._live(
            action, title="619 | Fixed trial | Record selection only", note=note)
        self.click = dict(click, bridge_ref=bridge_ref, web_frame_id=meta["web_frame_id"],
                          image_sha256=meta["sha256"], depth_sha256=meta["depth_sha256"])
        # FieldCamera verifies both hashes, stream continuity and assigns
        # the actual per-view depth filename. No second socket read.
        return meta, jpeg, [depth]


def select_once(trial, observation_call_id, *, operator, noun, review_ref, register):
    """Attach the click to the host's unsent request in the same process.

    register(observation_id=..., frame=..., x=..., y=...) returns the host's
    request, invocation_ref and native_args. It must only register, never
    dispatch. State is supplied explicitly and reaffirmed by the operator's
    click. Any failure consumes this attempt, including a cancelled preview.
    """
    camera, meta = trial.camera, trial.meta
    try:
        _require(isinstance(camera, SelectedCamera) and meta.get("live_selection") is True
                 and trial.stage in ("view1", "view2"), "unexpected_live_step")
        picking = trial.stage == "view1"
        action = "grasp" if picking else "place"
        _require((noun in ("bowl", "cup") if picking else noun == "table")
                 and callable(register) and _id(review_ref) and _id(observation_call_id),
                 "invalid_live_selection")
        op = deepcopy(operator)
        _require(_matches(op, **{k: meta[k] for k in ("run_id", "task_id", "operator", "hand", "clock_id")},
                          activity="idle", source="operator_visual_review", action=action,
                          scene_version=1 if picking else 2, standing_confirmed=True, workspace_clear=True,
                          sole_operator=True, handoff="confirmed", hand_state="empty" if picking else "holding")
                 and _id(op.get("state_ref")) and _id(op.get("call_id")) and "observed_monotonic_s" not in op,
                 "explicit_operator_state_required")
        if not picking:
            _require(_id(op.get("holding_ref")) and op.get("holding_after_call_id") == trial.receipts[0]["call_id"],
                     "independent_holding_required")
        if hasattr(trial, "child"):
            child = trial.child(action)
            _require(child["call_id"] == op["call_id"]
                     and op.get("invocation_ref", child["invocation_ref"]) == child["invocation_ref"]
                     and trial.observation_call(child["scene_version"]) == observation_call_id,
                     "foreign_fixed_invocation")
            if not picking:
                trial.confirm_holding(op)
        pre = probe.preflight()
        _require(pre["status"] == "diagnostic_only" and not pre["blockers"] and pre["bridge_ref"],
                 "live_preflight_blocked")
        note = (f"{op['operator']} | {op['hand']} hand ({op['hand_state']}) | {noun}. "
                "Click reconfirms sole control, stable stance, idle state and clear workspace.")
        with prepare_snapshot() as sample:
            camera.prompt = action, note, pre["bridge_ref"]
            view = trial.observe(observation_call_id)
            click = camera.click
            op["observed_monotonic_s"] = click["clicked_s"]
            host = register(observation_id=view["observation"]["observation_id"],
                            frame=click["web_frame_id"], x=click["x"], y=click["y"])
            req = host["request"]
            fields = ("bbox_xyxy", "fully_visible", "single_empty_light_container",
                      "point_on_object", "clear_support")
            mark = fixed_selection(view, req, op, noun=noun, review_ref=review_ref,
                                   **{k: click[k] for k in fields if k in click})
            return trial.begin(req, op, mark, invocation_ref=host["invocation_ref"],
                               native_args=host["native_args"], live_click=click, snapshot_reader=sample)
    except BaseException as exc:
        if hasattr(trial, "pause"):
            trial.pause(str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier()
                        else type(exc).__name__)
        else:
            trial.stage = "paused"
        raise
    finally:
        camera.prompt = camera.click = None
