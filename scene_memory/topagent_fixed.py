"""An opt-in, single-container TopAgent adapter. There is deliberately no sender.

This is separate from the stock text-based dexhand_grasp handler and its result
format. A host-supplied observer must bind the singleton on the last preflight.
Only an approved owner can register its two live clicks in the same transfer.
"""
from copy import deepcopy
from pathlib import Path

from .action_evidence import _id
from .fixed_guard import FixedGuard, inspect_guard
from .fixed_transfer import review_fixed_transfer
from .fixed_trial import _load, _save
from .station_frame import same_camera_service
from .topagent_effect import _coral
from .topagent_handoff import _latest
from .v6_log import _matches, _require, digest


def _scope(host, call):
    return dict(run_id=host.run_id, task_id=host.task_id,
                **{k: call[k] for k in ("call_id", "step_id", "plan_version", "scene_version")})


def _key(parent):
    return tuple(parent[k] for k in ("run_id", "task_id", "call_id"))


def _envelope(report, folder):
    parent = report["parent"]
    data = dict(control_returned=True, transfer_id=folder.name, evidence_sha256=digest(report),
                child_calls=[c["call_id"] for c in report["children"]], physical_result_verified=False,
                review_status=report["status"])
    return dict(run_id=parent["run_id"], task_id=parent["task_id"], call_id=parent["call_id"],
                scene_version=parent["scene_version"], result=dict(status="ok", data=data))


class FixedHost:
    """One native session and one host approval. The caller serializes all callbacks.

    observe is the host's ordinary, trusted scene observer. open_trial(parent,
    operator) must create a new FixedTransfer with the agreed hand and method.
    The controller lease must be shared with the host's other controllers.
    active_controllers reports other owners. The selected bridge is checked
    separately at both boundaries. Restarts use inspect_fixed_host only.
    """

    def __init__(self, *, observe, open_trial, hand, lease, active_controllers, station_exclusion=None):
        _require(hand in ("left", "right") and all(callable(f) for f in
                 (open_trial, observe, active_controllers)), "fixed_host_ports_required")
        self.observe, self.open_trial, self.hand = observe, open_trial, hand
        self.lease, self.active_controllers = lease, active_controllers
        self.station_exclusion = station_exclusion
        self._guard = station_exclusion if isinstance(station_exclusion, FixedGuard) else None
        self.session = self.trial = self.approval = self._ticket = self._delivery = None
        self._comparison_only = False

    def start(self, instruction, *, client, run_id, task_id, scene_version, limits, cup_sample=None, **options):
        from agent_v1 import integration, object_binding
        from agent_v1.scene_bridge.binding import binding_specs
        from agent_v1.tools import SkillSpec, ToolRegistry
        from agent_v1.whole_body import parameters

        _require(self.session is None, "one_fixed_session_only")
        registry = ToolRegistry(binding_specs(object_binding.load_provider()))
        if cup_sample is not None:
            from .single_cup_host import cup_context_spec
            _require(self.station_exclusion is None or
                     self._guard and self._guard.managed and self._guard.managed.request["purpose"] == "observe",
                     "cup_comparison_is_observation_only")
            registry.register(cup_context_spec(cup_sample))
            self._comparison_only = True
        registry.register(SkillSpec(
            "fixed_transfer", "One approved empty container, same table, one grasp then one release.",
            parameters(("object_id",)), self._begin, requires_approval=True,
            meta=dict(provider="external", native_return=True, return_fields=dict(control_returned=True))))
        for name, role, handler in (("observe", "observe", self._observe),
                                    ("verify_effect", "verify", self._verify)):
            registry.register(SkillSpec(name, "Check the original fixed trial.", parameters(()), handler,
                                        role=role, meta=dict(provider="external")))
        registry.accept_return = self._accept
        self.session = integration.start(instruction, client=client, registry=registry, run_id=run_id,
                                         task_id=task_id, scene_version=scene_version, limits=limits, **options)
        return self.session

    def approve(self, approval_id, granted, *, operator):
        """Pass the original operator decision through TopAgent, without invoking a device."""
        pending = self.session.pending
        _require(pending and _matches(pending, kind="approval", skill="fixed_transfer",
                                     approval_id=approval_id), "different_host_approval")
        if granted is True:
            latest = _latest(self.session.state["observations"])
            _require(latest and latest["data"].get("source_kind") == "dexhand",
                     "fixed_dexhand_preflight_required")
        self._ticket = pending
        try:
            return self.session.approve(approval_id, granted, operator=operator)
        finally:
            self._ticket = None

    def _begin(self, args, ctx):
        host = self.session
        call = host.state["calls"][ctx.call_id]
        obs = _latest(ctx.observations)
        objects = obs["data"]["objects"]
        item = objects[args["object_id"]]
        noun = item.get("noun", item.get("label"))
        if (self.trial or ctx.retry or not _matches(self._ticket, call_id=ctx.call_id, args=args)
                or not _id(call.get("approved_by")) or not _matches(call["preflight"],
                    observation_id=obs["observation_id"], scene_version=ctx.scene_version)
                or not _coral(obs["data"]) or not _matches(obs["data"], run_id=host.run_id,
                    task_id=host.task_id, observation_call_id=obs["after_call"], after_call_id=None,
                    source_kind="dexhand", synthetic=False, scene_version=ctx.scene_version)
                or obs["data"].get("held", "unknown") is not None
                or item.get("held_by") or item.get("occluded") or item.get("visible", True) is not True
                or noun not in ("cup", "bowl")
                or sum(o.get("noun", o.get("label")) in ("cup", "bowl") for o in objects.values()) != 1
                or self.active_controllers() != []):
            return dict(status="rejected", data=dict(sent=False, reason="fixed_singleton_or_owner_unconfirmed"))
        parent = _scope(host, call)
        self.lease.claim(_key(parent))
        self.approval = dict(parent=parent, approval_id=self._ticket["approval_id"], granted=True,
                             approved_by=call["approved_by"], observation_id=obs["observation_id"],
                             image_sha256=obs["data"]["image_sha256"],
                             object_id=args["object_id"], noun=noun, hand=self.hand)
        self.trial = self.open_trial(deepcopy(parent), call["approved_by"])
        _require(self.trial.parent == parent and _matches(self.trial.meta, operator=call["approved_by"],
                                                         hand=self.hand), "different_fixed_trial")
        _save(self.trial.folder, "host-approval.json", self.approval)
        return dict(status="pending", data=dict(handoff=deepcopy(self.approval), control_returned=False))

    def current_approval(self):
        """Check the live parent again after the workstation's ownership read."""
        host = self.session
        _require(self.trial and self.approval, "missing_fixed_parent")
        parent = self.approval["parent"]
        _require(_matches(host.pending, kind="external", call_id=parent["call_id"],
                          scene_version=parent["scene_version"]), "query_original_fixed_call")
        call = host.state["calls"][parent["call_id"]]
        obs = _latest(host.state["observations"])
        _require(_scope(host, call) == parent and host.state["plan_version"] == parent["plan_version"]
                 and host.state["scene_version"] == parent["scene_version"]
                 and _load(self.trial.folder, "host-approval.json") == self.approval
                 and call["handoff"] == self.approval and host.status == "waiting_external"
                 and _matches(self.approval, approved_by=call["approved_by"], hand=self.hand,
                              observation_id=obs["observation_id"], image_sha256=obs["data"]["image_sha256"])
                 and self.lease.owner == _key(parent), "changed_fixed_host_context")
        return deepcopy(self.approval)

    def before_submit(self, *, selection_ref, no_send=False):
        """Call inside the sender after selection and any queue, never at enqueue time.

        selection_ref is the operator's same-object or empty-support review made
        on the selected frame. Never turn a host ID into a point automatically.
        """
        trial = self.trial
        try:
            _require(not self._comparison_only or no_send is True, "cup_comparison_is_observation_only")
            self.current_approval()
            _require(trial.pending, "no_pending_call")
            event = trial.pending[0]
            latest = _latest(self.session.state["observations"])["data"]
            first = trial.views[0]["capture"]
            _require(latest["source_kind"] == "dexhand" and same_camera_service(latest, first, capture=True)
                     and _matches(first, serial=latest["source_id"], session=latest["camera_session"])
                     and first["baseline_frame_id"] >= latest["frame_id"]
                     and first["baseline_timestamp_ms"] >= latest["device_timestamp_ms"]
                     and first["sha256"] != latest["image_sha256"], "foreign_fixed_selection_stream")
            noun = self.approval["noun"] if event["request"]["action"] == "grasp" else "table"
            _require(_id(selection_ref) and _matches(event["selection"], noun=noun, review_ref=selection_ref),
                     "different_fixed_selection")
            def ownership():
                active = self.active_controllers()
                row = dict(lease_owner=self.lease.owner, active_controllers=active)
                if trial.require_wire:
                    _require(type(no_send) is bool, "invalid_submission_mode")
                    # A local ControllerLease and momentary lock snapshots alone
                    # cannot exclude navigation starting in another process.
                    if not no_send:
                        _require(callable(self.station_exclusion), "workstation_exclusion_required")
                        row["station_exclusion"] = self.station_exclusion()
                    row["no_send"] = no_send
                return row

            return trial.before_submit(approval=self.current_approval, clock_id=trial.meta["clock_id"],
                                       ownership=ownership)
        except BaseException as exc:
            if trial and trial.stage != "paused":
                trial.pause(str(exc) if type(exc) is ValueError and str(exc).isidentifier()
                            else "fixed_host_submission_interrupted")
            raise

    def return_control(self, *, review=None):
        """Project the original child evidence onto one parent. This cannot prove an effect."""
        trial = self.trial
        report = review_fixed_transfer(trial.folder, review=review)
        _require(trial.stage == "done" and report.get("control_returned") is True
                 and (not trial.require_wire or _id(report.get("handback_exclusion_ref")))
                 and report.get("stage") == "independent_review" and report["status"] != "paused"
                 and report["approval"] == self.approval and report["parent"] == self.approval["parent"]
                 and report.get("query") is None and len(report["observations"]) == 3
                 and all(c["completed"] is True for c in report["children"]), "original_fixed_return_required")
        self.current_approval()
        envelope = _envelope(report, trial.folder)
        _save(trial.folder, "host-return.json", dict(envelope=envelope, review=review))
        self._delivery = (deepcopy(envelope), report)
        return self.session.deliver(envelope)

    def _accept(self, call, result, run_id, task_id):
        _require(self._delivery is not None, "missing_fixed_delivery")
        envelope, report = self._delivery
        parent = report["parent"]
        _require((run_id, task_id, call["call_id"]) == _key(parent) == self.lease.owner
                 and call["handoff"] == self.approval and _scope(self.session, call) == parent
                 and digest(result) == digest(envelope["result"]), "foreign_fixed_return")
        if self._guard:
            self._guard.check_stage("handback")
        else:
            self.lease.release(_key(parent))
        return result

    def _observe(self, args, ctx):
        if not ctx.target:
            return self.observe(args, ctx)
        if not self._delivery or ctx.target["call_id"] != self._delivery[0]["call_id"]:
            return dict(status="rejected", data=dict(reason="missing_fixed_parent"))
        view = self._delivery[1]["observations"][2]
        # Preserve the local place link and receipt time. The host observation
        # refers to the parent. There is no calibrated exposure claim here.
        data = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                    after_call_id=ctx.target["call_id"], scene_version=ctx.scene_version + 1,
                    source_kind="fixed_handoff_review", evidence_ref=view["observation_id"],
                    fixed_view=deepcopy(view), synthetic=False, objects={}, exposure_verified=False)
        return dict(status="ok", scene_version=data["scene_version"], observations=[dict(subject="world", data=data)])

    def _verify(self, args, ctx):
        return dict(status="ok", conclusion="uncertain", evidence=[],
                    reason=self._delivery[1]["status"] if self._delivery else "missing_fixed_parent")


def inspect_fixed_host(checkpoint, root):
    """Recover a display, never a writer, action, approval or controller release."""
    from .fixed_trial import transfer_id
    from agent_v1.orchestrator import _digest

    _require(_digest({k: v for k, v in checkpoint.items() if k != "sha256"}) == checkpoint["sha256"],
             "invalid_fixed_checkpoint")
    state = checkpoint["state"]
    calls = [c for c in state["calls"].values() if c["skill"] == "fixed_transfer" and c.get("attempted")]
    _require(len(calls) == 1, "one_original_fixed_call_required")
    call, = calls
    parent = dict(run_id=state["run_id"], task_id=state["task_id"],
                  **{k: call[k] for k in ("call_id", "step_id", "plan_version", "scene_version")})
    folder = Path(root) / transfer_id(parent)
    original = _load(folder, "host-approval.json")
    _require(original == call.get("handoff") and _matches(original, parent=parent, granted=True,
             approved_by=call["approved_by"], observation_id=call["preflight"]["observation_id"],
             object_id=call["args"]["object_id"]), "changed_fixed_approval")
    view = next((o for o in state["observations"] if o["observation_id"] == original["observation_id"]), None)
    _require(view and _matches(view["data"], image_sha256=original["image_sha256"]), "changed_fixed_observation")
    saved = _load(folder, "host-return.json") if (folder / "host-return.json").exists() else None
    report = review_fixed_transfer(folder, review=saved["review"] if saved else None)
    _require(report.get("parent") == parent, "missing_original_transfer")
    if report.get("approval"):
        _require(report["approval"] == original, "changed_fixed_approval")
    if saved and (not report.get("control_returned") or saved["envelope"] != _envelope(report, folder)):
        report.update(status="paused", reason="changed_fixed_return", next_action="query_original_call_only")
    report.update(host_call_status=call["status"], host_return_recorded=bool(saved),
                  host_pending=deepcopy(state.get("pending")), parent_approval=original)
    inspect_guard(folder, checkpoint, report)
    return report
