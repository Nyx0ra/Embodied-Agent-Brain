"""Passive live selection for one host-owned fixed trial. No execution endpoint."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic, time_ns

from scene_memory.action_evidence import _id
from scene_memory.field_camera import FieldCamera
from scene_memory.field_cup_return import _identity, _owner
from scene_memory.fixed_bridge import _foreground
from scene_memory.fixed_ownership import ARM_LOCK_FD, ARM_LOCK_SOURCE, BODY_LOCK_FD, read_bridge_locks
from scene_memory.fixed_pixel import fixed_selection
from scene_memory.fixed_window_evidence import validate_window_evidence
from scene_memory.v6_log import _matches, _require
from . import fixed_probe as probe
from .read_status import _carry_path, _channel_vetoes, _channels, prepare_snapshot, workstation_clock_id


def current_ownership(window, *, managed=None):
    """Sample a foreground bridge with the exact lock modes for its launcher."""
    _require((window.get("source") == "bridge_tmux" if managed is None else
              _matches(window, source="bridge_stdout", managed=True, exclusion_ref=managed.ref))
             and type(window.get("pid")) is int
             and window["pid"] > 0 and type(window.get("process_ticks")) is int
             and window["process_ticks"] > 0, "bridge_ownership_unconfirmed")
    start = monotonic()
    clock = workstation_clock_id()
    installation = Path.home() / "robot"
    socket = installation / "grasp" / ".arm.sock"
    root = installation / "g1config"
    pid, identity, ticks = window["pid"], window["bridge_id"], window["process_ticks"]

    def confirm_bridge():
        _require(_identity(socket) == identity and _owner(socket) == pid
                 and _foreground(pid, window["pane"]["tty"]) == (window["log_id"], ticks)
                 and _identity(socket) == identity, "bridge_changed")

    records = {}

    def record(channels, arm_first, body_first, arm_last, body_last):
        _require(_matches(channels, handoff_session=False, interlock=False, field_pending=False),
                 "channel_ownership_unconfirmed")
        records.update(channels=channels,
                       arm_lock=dict(source=ARM_LOCK_SOURCE, fd=ARM_LOCK_FD, checks=[arm_first, arm_last]),
                       body_lock=dict(source=ARM_LOCK_SOURCE, fd=BODY_LOCK_FD,
                                      mode="READ" if managed is None else "WRITE", checks=[body_first, body_last]))

    if managed is None:
        path = _carry_path(root) / "arm.lock"
        confirm_bridge()
        arm_first, body_first = read_bridge_locks(path, pid)
        channels = _channels(root)
        _require(_channels(root) == channels, "channels_changed_during_ownership")
        _require(_matches(channels, arm="exclusive", body="shared", nav="not_observed"),
                 "channel_ownership_unconfirmed")
        arm_last, body_last = read_bridge_locks(path, pid)
        _require(arm_first == arm_last, "arm_lock_changed")
        _require(body_first == body_last, "body_lock_changed")
        record(channels, arm_first, body_first, arm_last, body_last)
        confirm_bridge()
    else:
        def channel_vetoes():
            return _channel_vetoes(root, _carry_path(root))

        with ThreadPoolExecutor(max_workers=1) as checks:
            before = checks.submit(channel_vetoes)

            def sample_reserved():
                vetoes = before.result()
                # Both the listener and channel vetoes are read on both
                # sides of the keeper's complete double lock sample.
                proof = managed.evidence(returning=False)
                after = checks.submit(channel_vetoes)

                def verify_vetoes():
                    _require(after.result() == vetoes, "channels_changed_during_ownership")
                    channels = dict(vetoes, arm="exclusive", body="exclusive", nav="exclusive")
                    records["window_locks"] = proof
                    arm, body = (proof["locks"][k] for k in ("arm", "body"))
                    # read_window_locks only returns on equality of both
                    # complete snapshots. Project them into the original schema.
                    record(channels, arm, body, arm, body)

                return verify_vetoes

            managed.confirm(window, sample=sample_reserved)
        _require("window_locks" in records, "managed_window_lock_evidence_required")
    _require(workstation_clock_id() == clock, "bridge_changed")
    result = dict(source="workstation_bridge", pid=pid, bridge_id=identity, process_ticks=ticks,
                  arm_owner_pid=pid, clock_id=clock,
                  started_s=start, sampled_s=monotonic(), observed_unix_ns=time_ns(), **records)
    if managed is not None:
        validate_window_evidence(window, result, returning=False)
    return result


class SelectedCamera(FieldCamera):
    """Keep the displayed pair. Only view3 is a normal post-handoff read."""
    prompt = click = None
    agent_context = None

    def _suggest(self, pair):
        from scene_memory.cup_autonomy import proposal
        meta, jpeg, depth = pair
        context = self.agent_context
        return proposal(dict(capture=dict(meta, after_call_id=context.get("after_grasp")),
                             jpeg=jpeg, depth=depth), **context, now_s=monotonic)

    def _dexhand_pair(self, on_event):
        if self.log.attempt == 3 and self.prompt is None:
            return super()._dexhand_pair(on_event)
        _require(self.prompt is not None and self.log.attempt in (1, 2), "live_selection_required")
        action, note, bridge_ref = self.prompt
        self.prompt = None
        on_event(dict(phase="opening"))
        title = "619 | Fixed trial | Record selection only"
        if getattr(self, "web_preview", False):
            title = "619 | Original Web preview | No execution"
            note = "左键提交原版抓取预览，会运行本机模型，不会执行。Esc 取消。\n" + note
        if getattr(self, "physical_submission", False):
            title = "619 | REAL " + action.upper() + " | Click submits one action"
            note = ("真机。左键点击将立即提交本次" + ("抓取" if action == "grasp" else "放置")
                    + "。不确定请按 Esc 取消。\n" + note)
        if self.agent_context is None:
            (meta, jpeg, depth), click = probe._live(action, title=title, note=note)
        else:
            from .fixed_viewer import select_pair
            from scene_memory.cup_autonomy import check_confirmation
            _require((action == "place") == ("grasp" in self.agent_context), "wrong_agent_stage")
            what = ("同一只直立轻质空杯完整入框，点在杯身" if action == "grasp"
                    else "同一杯仍持稳，框内为体验者左侧净空桌面，退出路径净空")
            live = getattr(self, "physical_submission", False)
            mode = "按下方按钮立即提交真实动作" if live else "仅截断，不实动"
            title = "619 | Agent | " + ("REAL " if live else "NO SEND ") + action.upper()
            (meta, jpeg, depth), click = select_pair(
                probe._pair, seconds=probe._WINDOW, title=title,
                notice=f"{mode}。仅在{what}时确认。无需框选。\n"
                       "确认仍独占、站稳、空闲、净空且为原桌原杯。不符按 Esc 取消。",
                flags=probe._guide(action)[1], propose=self._suggest)
            check_confirmation(click, meta, action)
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
    action = None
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
        if camera.agent_context is not None:
            _require(getattr(trial, "managed", None) is not None and meta["method"] == "side"
                     and meta["hand"] == "right" and noun == ("cup" if picking else "table"),
                     "agent_cup_scope_changed")
            if not picking:
                camera.agent_context["after_grasp"] = trial.receipts[0]["call_id"]
        managed = getattr(trial, "managed", None)
        camera.physical_submission = managed is not None and managed.request["purpose"] == "transfer"
        pre = probe.preflight() if managed is None else managed.preflight(action=action)
        _require(pre["status"] == "diagnostic_only" and not pre["blockers"] and pre["bridge_ref"],
                 "live_preflight_blocked")
        if "bridge_ref" in op:
            _require(op["bridge_ref"] == pre["bridge_ref"], "bridge_changed_before_preview")
        note = (f"{op['operator']} | {op['hand']} hand ({op['hand_state']}) | {noun}. "
                "Click reconfirms sole control, stable stance, idle state and clear workspace.")
        if not picking and getattr(camera, "cup_destination", None):
            note = f"仅放在{camera.cup_destination}的净空落区。方向不清请取消。 " + note
        confirm_object = getattr(trial, "require_wire", False)
        if confirm_object:
            note += (" Click only if this is still the SAME container and table as in the approved view."
                     " If exchanged or uncertain, press Esc.")
        # Both fixed modes perform full preflight before entering this short click interval.
        fixed_click = managed is not None or getattr(camera, "web_preview", False)
        with (prepare_snapshot(fixed_click=True) if fixed_click else prepare_snapshot()) as sample:
            camera.prompt = action, note, pre["bridge_ref"]
            view = trial.observe(observation_call_id)
            click = camera.click
            if camera.agent_context is not None:
                from scene_memory.cup_autonomy import check_confirmation
                check_confirmation(click, view["capture"], action)
                if picking:
                    camera.agent_context["grasp"] = deepcopy(click["agent_proposal"])
            op["observed_monotonic_s"] = click["clicked_s"]
            if confirm_object:
                click["same_container"] = True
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
            if (action and getattr(trial, "require_wire", False) and camera.click is not None
                    and not (trial.folder / (action + ".json")).exists()):
                # Only a failure before the normal event journal needs this
                # raw click. Never turn it into a selection or reuse it.
                from scene_memory.fixed_trial import _save
                _save(trial.folder, action + "-interrupted-selection.json",
                      dict(**trial.child(action), click=camera.click, review_ref=review_ref,
                           clock_id=meta["clock_id"], observation_call_id=observation_call_id,
                           recorded_ns=time_ns(), status="interrupted"))
        else:
            trial.stage = "paused"
        raise
    finally:
        camera.prompt = camera.click = None
