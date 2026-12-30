"""Standalone, opt-in TopAgent host for ONE fixed table transfer.

The local driver uses the existing native observation, binding, approval and
receipt state machine. It has no planner service, skill transport or model.
Station checks are separate from the opt-in, authorized no-send observation.
"""
from argparse import ArgumentParser
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic
from uuid import uuid4

from scene_memory.field_camera import FieldCamera, observation_context
from scene_memory.cup_autonomy import SAMPLE, SOURCE, observe_table, sample_decision, strategy
from scene_memory.fixed_guard import FixedGuard, _mark
from scene_memory.fixed_sender import FixedInvocation
from scene_memory.fixed_trial import _save, bridge_identity
from scene_memory.topagent_entry import client_for, reviewed_bridge
from scene_memory.v6_log import _matches, _require, digest
from . import check_fixed, fixed_probe, fixed_session
from .fixed_client import CALLER, ExistingSkillOwner, OriginalClient, listener_identity
from .fixed_host import fixed_host, record_selection


def open_fixed_run(root, *, enabled=False, **ports):
    """An off switch must not load TopAgent, reserve a run, or touch providers."""
    _require(type(enabled) is bool, "explicit_fixed_switch_required")
    return FixedRun(Path(root), **ports) if enabled else None


class FixedRun:
    """Single writer. No resume method. Keep the pending checkpoint until handback."""

    def __init__(self, root, *, run_id, task_id, noun, hand, method, frame_for, inventory_for_frame,
                 lease, active_controllers, station_exclusion=None, on_event=None, cup_sample=None, cup_goal=None):
        from agent_v1.orchestrator import Limits

        _require(noun in ("cup", "bowl") and method in ("auto", "body", "rim", "side")
                 and root.is_dir() and not root.is_symlink(), "invalid_fixed_run")
        self.root, self.noun = root, noun
        self._guard = station_exclusion if isinstance(station_exclusion, FixedGuard) else None
        self.sample, self.comparison = deepcopy(cup_sample), None
        _require(self.sample is None or noun == "cup", "cup_comparison_is_observation_only")
        self._cup_goal = deepcopy(cup_goal)
        reference = self._cup_goal or self.sample
        self.automatic = isinstance(reference, dict) and reference.get("source") == SAMPLE
        if self.automatic:
            _require(hand == "right" and method == "side" and noun == "cup" and self._guard
                     and self._guard.managed is not None, "managed_agent_cup_required")
        self._goal_digest = None
        if cup_goal is not None:
            from scene_memory.single_cup_host import check_sample
            check_sample(cup_goal)
            _require(self.sample is None and noun == "cup" and task_id == "fixed"
                     and self._guard and self._guard.managed is not None
                     and _matches(self._guard.managed.request, ref=run_id, operator=cup_goal["operator"],
                                  purpose="transfer"), "separate_cup_transfer_required")
            self._goal_digest = digest(cup_goal)
        self.bridge, self.entry = reviewed_bridge()
        self.adapter = fixed_host(root, frame_for=frame_for, inventory_for_frame=inventory_for_frame,
                                  hand=hand, method=method, lease=lease, active_controllers=active_controllers,
                                  require_wire=True, station_exclusion=station_exclusion)
        self.folder = root / ("host-" + digest([run_id, task_id])[:32])
        self.folder.mkdir(mode=0o700)
        self.turns = deque()
        # TopAgent uses the noun phrase in this instruction as a required
        # binding. Cup detection does not certify contents or authorize motion.
        if self.sample is not None:
            from scene_memory.single_cup import INSTRUCTION
            self.instruction = INSTRUCTION
        else:
            self.instruction = f"Move the {noun}"
        self.session = self.adapter.start(self.instruction, client=client_for(self.turns),
                                          run_id=run_id, task_id=task_id, scene_version=0,
                                          limits=Limits(max_calls=24, max_turns=25), on_event=on_event,
                                          cup_sample=self.sample)
        _save(self.folder, "host.json", dict(run_id=run_id, task_id=task_id, entry=self.entry,
              hand=hand, method=method, noun=noun, driver="local_fixed_turns", model_requests=0,
              **({"sample": self.sample} if self.sample is not None else {}),
              **({"cup_goal": self._cup_goal} if self._cup_goal is not None else {})))
        self.stage = "new"
        self.checkpoint = None

    def _record(self, name):
        filename = name + ".json"
        save = _mark if self._guard and name == "handback" else _save
        save(self.folder, filename, self.session.checkpoint())
        self.checkpoint = self.folder / filename

    def cup_destination(self):
        """Recheck the separate transfer's original goal and both B frames before asking the operator."""
        if self._goal_digest is None:
            return None
        from scene_memory.single_cup_host import compare_fixed_cup
        goal, host = self._cup_goal, self.session
        _require(digest(goal) == self._goal_digest and self._guard.phase in ("new", "grasp", "place")
                 and _matches(self._guard.managed.request, ref=host.run_id, operator=goal["operator"],
                              purpose="transfer"), "cup_goal_changed")
        result = compare_fixed_cup(goal, host.state["observations"], run_id=host.run_id)
        _require(result["reason"] == "needs_transfer", "centered_cup_required")
        return result["sample_side"]

    def _compare_only(self):
        from scene_memory.single_cup_host import compare_fixed_cup
        host = self.session

        def check_observer():
            _require(self.sample and self._guard and self._guard.phase == "new"
                     and self._guard.managed is not None and self.adapter.trial is None
                     and _matches(self._guard.managed.request, ref=host.run_id,
                                  operator=self.sample["operator"], purpose="observe"),
                     "managed_cup_observation_required")

        # Ordinarily preflight triggers the second view. Request both explicitly
        # here so even a centre cup needs no action, approval or grasp click.
        for _ in range(2):
            check_observer()
            self.turns.extend([("observe", {}), ("cup_context", {})])
            host.run(2)
            _require(host.status == "ready" and not self.turns and host.pending is None,
                     "cup_context_unavailable")
        check_observer()
        decision = compare_fixed_cup(self.sample, host.state["observations"], run_id=host.run_id)
        facts = [e for e in host.audit if e.get("stage") == "cup_context"]
        _require(len(facts) == 2 and all(_matches(fact, sample_side=decision["sample_side"],
                 sample_sha256=decision["sample_sha256"], current_slot=decision["current_slot"],
                 current_observation=view["observation_id"], current_sha256=view["data"]["image_sha256"])
                 for fact, view in zip(facts, host.state["observations"])), "cup_context_changed")
        self.comparison = decision
        self.stage = "comparison_only"

    def request_approval(self, *, comparison_only=False):
        """Let the actual binding result supply the ID. Stop on any non-unique decision."""
        _require(self.stage == "new", "fixed_run_already_started")
        self.stage = "stopped"
        host = self.session
        try:
            _require(type(comparison_only) is bool, "explicit_comparison_mode_required")
            if comparison_only:
                return self._compare_only()
            self.turns.append(("observe", {}))
            if self.sample is not None:
                self.turns.append(("cup_context", {}))
                host.run(2)
                fact = next((e for e in host.audit if e.get("stage") == "cup_context"), None)
                _require(fact and host.status == "ready" and not self.turns, "cup_context_unavailable")
                side, slot = fact["sample_side"], fact["current_slot"]
                from scene_memory.single_cup_host import cup_position_decision
                self.comparison = dict(sample_side=side, current_slot=slot, source=fact["source"],
                                       current_observation=fact["current_observation"],
                                       **cup_position_decision(side, slot))
                if slot != "center":
                    if self.automatic:
                        from scene_memory.single_cup_host import compare_fixed_cup
                        self.turns.extend([("observe", {}), ("cup_context", {})])
                        host.run(2)
                        _require(host.status == "ready" and not self.turns, "cup_context_unavailable")
                        self.comparison = compare_fixed_cup(self.sample, host.state["observations"], run_id=host.run_id)
                    self.stage = "comparison_only"
                    return None  # Nothing to pick, or the opposite-side case is outside this task.
            self.turns.append(("bind_object", dict(target_label=self.noun)))
            host.run(len(self.turns))
            bindings = [c for c in host.state["calls"].values()
                        if _matches(c, skill="bind_object", status="ok") and c.get("bound")]
            _require(host.status == "ready" and not self.turns and len(bindings) == 1,
                     "fixed_binding_unconfirmed")
            oid = bindings[0]["bound"]
            args = dict(object_id=oid)
            self.turns.extend([("decompose", dict(goals=[dict(id="g", goal=self.instruction)])),
                               ("bind_skills", dict(steps=[dict(id="move", goal="g", skill="fixed_transfer",
                                                               args=args)])),
                               ("fixed_transfer", dict(step_id="move", **args))])
            host.run(3)
            _require(host.status == "waiting_approval" and not self.turns
                     and _matches(host.pending, kind="approval", skill="fixed_transfer", args=args),
                     "fixed_preflight_unconfirmed")
            self.cup_destination()
            if self.automatic:
                from scene_memory.single_cup_host import compare_fixed_cup
                self.comparison = compare_fixed_cup(self.sample or self._cup_goal, host.state["observations"],
                                                    run_id=host.run_id)
                _require(self.comparison["reason"] == "needs_transfer", "centered_cup_required")
            self.stage = "approval"
            return deepcopy(host.pending)
        finally:
            self._record("preflight")

    def approve(self, approval_id, granted, *, operator):
        _require(self.stage == "approval", "no_fixed_approval_pending")
        self.stage = "stopped"
        try:
            if granted and self.cup_destination() is not None:
                _require(operator == self._cup_goal["operator"], "cup_operator_changed")
            outcome = self.adapter.approve(approval_id, granted, operator=operator)
            if granted:
                self.adapter.current_approval()
                _require(self.adapter.trial.require_wire, "missing_first_write_hook")
                if self.automatic:
                    obj, = self.session.state["observations"][-1]["data"]["objects"].values()
                    camera = self.adapter.trial.camera
                    camera.agent_context = deepcopy(dict(sample=self.sample or self._cup_goal,
                                                        observed=obj["cup_detection"]))
                if self._guard:
                    self._guard.bind(self.adapter)
            self._record("pending" if granted else "denied")
            if granted:
                self.stage = "external"
            return outcome
        except BaseException:
            if self._guard:
                self._guard.fail_closed("fixed_approval_interrupted")
            if self.adapter.trial:
                self.adapter.trial.pause("fixed_approval_interrupted")
            self._record("approval-interrupted")
            raise

    def select(self, *, action, operator_record, review_ref):
        """Return the single callback for this invocation to its existing owner."""
        _require(self.stage == "external", "no_fixed_parent_pending")
        try:
            if self._guard:
                self._guard.check_stage(action)
            registration = record_selection(self.adapter, action=action, operator_record=operator_record,
                                            review_ref=review_ref)
            return FixedInvocation(self.adapter, registration, selection_ref=review_ref)
        except BaseException:
            if self._guard:
                self.pause("fixed_selection_interrupted")
            raise

    def deliver(self, inv, *, client, owner):
        """Synchronous dispatcher port, separate from the diagnostic CLI."""
        _require(self.sample is None and self.stage == "external"
                 and isinstance(inv, FixedInvocation) and inv.adapter is self.adapter,
                 "different_fixed_sender_call")
        try:
            _require(type(client) is OriginalClient and client._site, "original_station_client_required")
            _require(type(owner) is ExistingSkillOwner, "pinned_skill_listener_required")
            if self._guard:
                self._guard.check_stage(inv.call["request"]["action"])
                inv.attach_guard(self._guard)
            if inv.call["request"]["action"] == "grasp":
                self._delivery_client, self._delivery_owner = client, owner
            else:
                _require(getattr(self, "_delivery_client", None) is client
                         and getattr(self, "_delivery_owner", None) is owner, "different_fixed_client")
            result = client.invoke_owned(inv, owner=owner)
            if self._guard:
                self._guard.confirm(inv)
            return result
        except BaseException as exc:
            reason = str(exc) if type(exc) is ValueError and str(exc).isidentifier() else "fixed_client_interrupted"
            self.pause(reason)
            raise

    def handback(self, operator_record, *, review=None):
        """Only after actual release. Keep the lease until all originals have been checked."""
        _require(self.stage == "external", "no_fixed_parent_pending")
        trial = self.adapter.trial
        self.stage = "stopped"
        try:
            self.adapter.current_approval()
            _require(_matches(operator_record, **trial.child("place")), "different_place_handoff")
            if self._guard:
                self._guard.check_stage("handback")
            def reservation():
                self.adapter.current_approval()
                _require(self.adapter.active_controllers() == [] and callable(self.adapter.station_exclusion),
                         "missing_handback_reservation")
                return self.adapter.station_exclusion()

            trial.handoff(operator_record, reservation=reservation)
            trial.observe(trial.observation_call(3))
            if self._guard:
                self._guard.check_stage("handback")
            result = self.adapter.return_control(review=review)
            self._record("handback")
            if self._guard:
                self._guard.returned(self.checkpoint)
            self.stage = "returned"
            return result
        except BaseException:
            if self._guard:
                self._guard.fail_closed("fixed_handback_interrupted")
            trial.pause("fixed_handback_interrupted")
            self._record("handback-interrupted")
            raise

    def pause(self, reason, *, intervention_ref=None):
        _require(self.stage == "external", "no_fixed_parent_pending")
        if self._guard:
            self._guard.fail_closed(reason)
        self.stage = "stopped"
        self.adapter.trial.pause(reason, intervention_ref=intervention_ref)
        self._record("paused")

    def inspect(self):
        from core.structured_output import strict_json

        return self.bridge.inspect_fixed_host(strict_json(self.checkpoint.read_bytes()), self.root)


def check():
    """Verify import, pinned selector and the native registry. Do not invoke any provider."""
    import tkinter
    from PIL import Image, ImageTk
    from agent_v1 import integration
    from agent_v1.external import ControllerLease
    from agent_v1.orchestrator import Limits

    def disabled(*args, **kwargs):
        raise ValueError("provider_disabled_during_check")

    Image.init()
    _require({"JPEG", "PNG"} <= Image.OPEN.keys() and tkinter.TkVersion >= 8.5 and ImageTk.PhotoImage,
             "missing_fixed_viewer")
    adapter = fixed_host(None, frame_for=disabled, inventory_for_frame=disabled, hand="right", method="auto",
                         lease=ControllerLease(), active_controllers=disabled, require_wire=True)
    host = adapter.start("Check fixed host assembly.", client=client_for(deque()), run_id="check",
                         task_id="fixed", scene_version=0, limits=Limits(max_calls=24, max_turns=25))
    _require(not integration.problems(host.registry) and host.registry.get("fixed_transfer").requires_approval
             and host.status == "ready" and not host.state["calls"], "incomplete_fixed_host")
    return dict(status="assembled", entry=reviewed_bridge()[1], approvals=0, camera_checked=False,
                active_bridge_checked=False, native_sender_connected=False)


def _confirm(jpeg, noun, operator, *, physical_submission=False, table=None, view=None):
    """Manual inventory, never inferred from the requested noun alone."""
    from .fixed_viewer import review

    title = ("619 | REAL transfer | Review before approval" if physical_submission
             else "619 | No send | Review this frame")
    if view is not None:
        _require(view in (1, 2), "unexpected_review_number")
        title += f" | {view}/2"
    if table:
        _require(table in ("A", "B") and noun == "cup" and (not physical_submission or table == "B"),
                 "cup_comparison_is_observation_only")
        subject = ("样板桌 A 的原图" if table == "A" else "与 A 不同的桌 B，双手空，仍是 B 桌自己的杯子")
        notice = f"{operator}  确认{subject}。仅一只直立轻质空杯，槽位清晰。按体验者的左右选杯位。"
        options = [("left", "杯在左"), ("right", "杯在右")]
        if table == "B":
            options.insert(1, ("center", "杯在中间"))
    else:
        notice = f"{operator}  请核对当前画面，手为空且同桌仅有同一件完整轻质空容器"
        options = [("cup", "cup"), ("bowl", "bowl")]
    answer = review(jpeg, title=title, notice=notice, options=options, sample=table == "A")
    _require(answer in dict(options) and (table or answer == noun), "operator_did_not_confirm_singleton")
    return answer


def reviewed_sample(path, operator, *, automatic=False):
    """Review an authorized existing photo. It never becomes a camera observation."""
    from scene_memory.station_frame import validate_rgb_image
    _require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
             and 0 < path.stat().st_size <= 16_777_216, "local_sample_photo_required")
    raw = path.read_bytes()
    validate_rgb_image(raw, "image/png" if raw.startswith(b"\x89PNG") else "image/jpeg")
    if automatic:
        return sample_decision(raw, operator)
    return dict(table="A", noun="cup", side=_confirm(raw, "cup", operator, table="A"),
                operator=operator, source="operator_visual_review", image_sha256=sha256(raw).hexdigest())


def ownership_check():
    """Read station files, existing tmux pane and kernel tables only. No dashboard or image."""
    root = Path.home() / "robot"
    sources = check_fixed.source_check(root)
    window = check_fixed.begin_bridge(root / "grasp", dict(run_id="diagnostic-only", task_id="fixed-check",
                                                           call_id="bridge-read", scene_version=1))
    _require(not window.get("reason"), window.get("reason", "bridge_unconfirmed"))
    state = fixed_session.current_ownership(window)
    return dict(status="ownership_observed", bridge_ref=bridge_identity(window), sources=sources,
                evidence=state, camera_checked=False, dashboard_checked=False,
                sample_ms=round((state["sampled_s"]-state["started_s"])*1000, 3),
                cross_controller_exclusion_verified=False, real_dispatch_timing_verified=False)


def _stopped(run):
    """Show the original IDs even after a failed check. Never infer current control."""
    report = run.inspect()
    child = report["children"][0]
    result = dict(checkpoint=str(run.checkpoint), stage=report["stage"], reason=report.get("reason"),
                parent=report["parent"], call_id=child["call_id"], invocation_ref=child["invocation_ref"],
                pause=report.get("pause"), query=report["query"], next_action=report["next_action"],
                last_hand_state=report["last_hand_state"], holding=report["holding"],
                control_owner=report["control_owner"], control_returned=report["control_returned"],
                stopped_before_first_write=child.get("stopped_before_first_write") is True,
                recorded_frame_age_ms=child.get("recorded_frame_age_ms"), native_sender_connected=False,
                projection_only=False, client_connection=child.get("client_connection"), retry_allowed=False)
    if result["stopped_before_first_write"] and result["client_connection"] == "intercepted":
        ages = result["recorded_frame_age_ms"]
        result.update(click_to_cutoff_ms=round(ages["at_first_write"] - ages["clicked"], 3),
                      measured_scope="intercepted_client_only")
        if run.noun == "cup":
            # Do this only after the terminal cutoff, with the original frame and box.
            try:
                from scene_memory.single_cup_vision import compare_recorded_click
                trial = run.adapter.trial
                result["cup_geometry"] = compare_recorded_click(trial.views[0], trial.pending[0])
            except ImportError:
                result["cup_geometry"] = dict(decision="pause", reason="optional_vision_dependency_unavailable")
    return result


def console_observers(root, run_id, noun, operator, *, physical_submission=False,
                      cup_sample=None, cup_goal=None):
    """One pair of host observation ports for the two authorized console modes."""
    reference = cup_goal if cup_goal is not None else cup_sample
    if reference is not None:
        from scene_memory.single_cup_host import check_sample
        check_sample(reference)
        _require(noun == "cup" and reference["operator"] == operator
                 and (physical_submission is True and cup_sample is None
                      or physical_submission is False and cup_goal is None),
                 "separate_cup_review_required")
    camera = FieldCamera(root, "C", socket_path=fixed_probe._DEX / ".camera.sock")
    slots = []
    auto = reference is not None and reference["source"] == SAMPLE
    detections = []

    def frame(ctx):
        view = root / f"view{len(ctx.observations) + 1}"
        view.mkdir(mode=0o700)
        meta, jpeg = camera.capture(ctx, view=view)
        packet = dict(meta, **observation_context(ctx), map_version="local-view-" + run_id)
        with (view / "color.jpg").open("xb") as f:
            f.write(jpeg)
        _save(view, "camera.json", meta)
        _save(view, "capture.json", packet)
        if auto:
            _require(packet["depth_file"] == f"depth-{len(detections)+1:03}.png", "unexpected_depth_file")
            detection = observe_table(dict(capture=packet, jpeg=jpeg,
                                      depth=(view / packet["depth_file"]).read_bytes()),
                                      previous=detections[-1] if detections else None, now_s=monotonic)
            choice = strategy(reference, detection)
            if physical_submission:
                _require(choice["decision"] == "candidate", "centered_cup_required")
            detections.append(detection)
        return packet, jpeg

    def inventory(jpeg, data):
        if reference is not None:
            _require(data["image_sha256"] != reference["image_sha256"], "separate_reviewed_cup_view_required")
            if auto:
                _require(len(detections) == data["scene_version"] == len(slots) + 1
                         and detections[-1]["image_sha256"] == data["image_sha256"]
                         and sha256(jpeg).hexdigest() == data["image_sha256"], "foreign_cup_detection")
                slot = detections[-1]["slot"]
            else:
                slot = _confirm(jpeg, noun, operator, table="B", physical_submission=physical_submission,
                                view=data["scene_version"])
            _require(not slots or slots[-1] == slot, "cup_slot_changed_before_approval")
            _require(not physical_submission or slot == "center", "centered_cup_required")
            slots.append(slot)
            item = dict(noun="cup", participant_slot=slot, reviewed_table="B", operator=operator,
                        review_source="operator_visual_review")
            if auto:
                item.update(review_source=SOURCE, cup_detection=detections[-1])
        else:
            item = dict(noun=_confirm(jpeg, noun, operator, physical_submission=physical_submission,
                                      view=data["scene_version"]))
        row = dict(data, robot_station="table", held=None, inventory_scope="semantic_2d_only",
                   objects={"singleton": item}, review_source=SOURCE if auto else "operator_visual_review",
                   operator=operator)
        _save(root / f"view{data['scene_version']}", "operator-inventory.json", row)
        return row

    return frame, inventory


def _console_trial(root, confirmation, *, web_preview=False):
    """Two original camera reviews and a native TopAgent approval, before any click."""
    from agent_v1.external import ControllerLease

    ownership = ownership_check()
    checked = fixed_probe.preflight()
    _require(checked["status"] == "diagnostic_only" and not checked["blockers"], "live_preflight_blocked")
    _require(ownership["bridge_ref"] == checked["bridge_ref"], "bridge_changed_before_approval")
    operator, noun, hand = (confirmation[k] for k in ("operator", "noun", "hand"))
    run_id = "fixed-" + uuid4().hex
    root.mkdir(mode=0o700)
    print("记录目录", root, flush=True)
    _save(root, "ownership.json", ownership)
    frame, inventory = console_observers(root, run_id, noun, operator)

    # This isolated diagnostic has no station_exclusion provider. The
    # snapshots of the external locks cannot prove continuing exclusivity.
    run = open_fixed_run(root, enabled=True, run_id=run_id, task_id="fixed", noun=noun, hand=hand,
                         method="auto", frame_for=frame, inventory_for_frame=inventory,
                         lease=ControllerLease(), active_controllers=list)
    pending = run.request_approval()
    approval_id = pending["approval_id"]
    notice = ("本次连接原 Web，读取状态并提交一次抓取预览，会运行本机模型。不会执行抓取。"
              if web_preview else "本次仅核抓前边界，不发送。")
    print(notice, "请核对本人、容器与手侧", operator, noun, hand, approval_id)
    granted = input("同意本次范围，请原样输入审批号，其他输入停止 > ").strip() == approval_id
    run.approve(approval_id, granted, operator=operator)
    if not granted:
        return run, None
    print("宿主记录", run.checkpoint, flush=True)
    trial = run.adapter.trial
    op = dict(**trial.child("grasp"), operator=operator, hand_state="empty", clock_id=trial.meta["clock_id"],
              bridge_ref=ownership["bridge_ref"],
              source="operator_visual_review", state_ref="state-" + uuid4().hex, activity="idle",
              standing_confirmed=True, workspace_clear=True, sole_operator=True, handoff="confirmed")
    return run, op


def _observe_only(root, confirmation):
    """Authorized console only. Run the original client with no skill connection."""
    client = OriginalClient.workstation()
    run, op = _console_trial(root, confirmation)
    if op is None:
        return dict(status="denied", checkpoint=str(run.checkpoint))
    try:
        invocation = run.select(action="grasp", operator_record=op, review_ref="selection-" + uuid4().hex)
        packet = client.stop_before_write(invocation)
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc) if type(exc) is ValueError and str(exc).isidentifier() else "fixed_observation_interrupted"
        run.pause(reason)
        return dict(_stopped(run), status="hold")
    stopped = _stopped(run)
    _require(stopped["stopped_before_first_write"] and stopped["client_connection"] == "intercepted"
             and stopped["query"] is None
             and stopped["reason"] == "stopped_before_first_write"
             and stopped["invocation_ref"] == packet["invocation_ref"], "no_send_record_unconfirmed")
    return dict(stopped, status="stopped_before_first_write", input="operator_reviewed_frame",
                remaining_frame_ms=round((packet["frame_deadline_s"]-packet["at_write_s"])*1000, 2))


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Assemble only, the default")
    mode.add_argument("--sources-only", action="store_true",
                      help="Authorized station files only. No processes, devices or status checks.")
    mode.add_argument("--client-only", action="store_true",
                      help="Check the reviewed Python client and protocol. No sockets or devices.")
    mode.add_argument("--listener-only", action="store_true",
                      help="Read the skill listener identity via ss and /proc. No socket connection.")
    mode.add_argument("--ownership-only", action="store_true",
                      help="Authorized station only. No camera, dashboard, controller connection or acquisition.")
    mode.add_argument("--observe-only", metavar="NEW_DIRECTORY", type=Path,
                      help="Authorized local console only. Two preflight frames and one grasp click. No motion.")
    options = parser.parse_args(argv)
    try:
        result = check()
        if options.sources_only:
            result.update(status="sources_checked", sources=check_fixed.source_check(Path.home() / "robot"))
        if options.client_only:
            client = OriginalClient.workstation()
            result.update(status="client_loaded", caller_sources=CALLER,
                          protocol=client.protocol.REQUEST.__class__.__name__, socket_opened=False)
        if options.listener_only:
            OriginalClient.workstation()
            result.update(status="listener_observed", listener=listener_identity(),
                          socket_opened=False, cross_controller_exclusion_verified=False)
        if options.ownership_only:
            result = ownership_check()
        if options.observe_only is not None:
            _require(sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("DISPLAY"),
                     "local_console_required")
            import tkinter as tk
            try:
                window = tk.Tk()
                window.withdraw()
                window.destroy()
            except tk.TclError as error:
                raise ValueError("local_display_unavailable") from error
            print("仅在已获设备和采集许可后使用。将保存两张宿主观察与一次抓前选点。不连接技能端。"
                  "请确认本人唯一操作、已交接、站稳、空手、空闲、区域安全，桌面仅一件轻质空杯或空碗。")
            op = fixed_probe._assertion(input("同意后输入本人代号、手侧和容器类型，如 operator-a right cup，回车取消 > "))
            os.umask(0o077)
            result = _observe_only(options.observe_only.absolute(), op)
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc) if type(exc) is ValueError and str(exc).isidentifier() else type(exc).__name__
        result = dict(status="hold", reason=reason)
        if type(exc) is ValueError and str(exc).startswith("unreviewed_sources "):
            changed = str(exc).removeprefix("unreviewed_sources ").split(", ")
            result.update(reason="unreviewed_sources", changed=[p for p in changed if p in check_fixed.SOURCES or p in CALLER])
    result.update(execution_authorized=False, physical_result_verified=False, model_requests=0, sent=False)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] in ("assembled", "sources_checked", "client_loaded", "listener_observed", "ownership_observed",
                                     "stopped_before_first_write") else 2


if __name__ == "__main__":
    raise SystemExit(main())
