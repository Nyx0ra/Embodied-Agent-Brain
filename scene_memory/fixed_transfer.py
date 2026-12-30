"""One approved host move, two separately tracked 619 pixel invocations.

This is the host side of the handoff. No command runner, service startup,
automatic retry or lease release. Only an external sender can attest to an
actual dispatch. Reopening an existing directory is always read-only.
"""
from copy import deepcopy
from functools import wraps
from pathlib import Path
from uuid import uuid4

from . import fixed_trial as fx
from .action_evidence import _id
from .desk_placement import _number
from .field_cup_return import EXIT, ZERO, _read
from .fixed_ownership import ARM_LOCK_SOURCE, arm_lock_verified, body_lock_verified
from .fixed_pixel import place_depth_evidence
from .g1config_dexhand import _METHODS, _arguments
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


def _child(meta, action):
    _require(action in fx._ACTIONS, "unknown_fixed_action")
    key = meta["namespace"] + "." + action
    return dict(**fx._session(meta), call_id=key, invocation_ref=key + ".invoke",
                action=action, hand=meta["hand"], scene_version=fx._ACTIONS.index(action) + 1)


def _registered(meta, view, row):
    request = row["request"]
    _arguments(request)
    child = _child(meta, request["action"])
    ref = child.pop("invocation_ref")
    if child["action"] == "grasp":
        child["method"] = meta["method"]
    _require(_external(row) and child["scene_version"] == view["observation"]["scene_version"]
             and _matches(request, **child, observation_id=view["observation"]["observation_id"],
                      frame=view["capture"]["web_frame_id"])
             and _matches(row, invocation_ref=ref, sent=False, clock_id=meta["clock_id"])
             and digest(row["parent"]) == digest(meta["parent"])
             and type(row["registered_ns"]) is int and view["received_ns"] <= row["registered_ns"]
             and _number(row["registered_s"]) and view["capture"]["dexhand"]["stamp"] <= row["registered_s"],
             "foreign_fixed_registration")
    fx._native_request(row)
    if child["action"] == "place" and meta.get("direct_place_depth_required"):
        return place_depth_evidence(view, request)


def _same_event(row, event):
    _require(all(digest(row[k]) == digest(event[k]) for k in ("request", "native_args", "invocation_ref"))
             and event["live_click"]["clicked_s"] <= row["registered_s"] <= event["snapshot"]["started_s"]
             and event["live_click"]["clicked_ns"] <= row["registered_ns"] <= event["window"]["start_ns"],
             "changed_fixed_registration")


def _holding(meta, grasp, record, event=None):
    """Keep the independent grip observation even if the next camera read fails."""
    operator = record["operator"]
    scope = _child(meta, "place")
    scope.pop("invocation_ref")
    _require(_external(operator) and _matches(operator, **scope, operator=meta["operator"],
             clock_id=meta["clock_id"], hand_state="holding", source="operator_visual_review",
             holding_after_call_id=grasp["call_id"]) and "observed_monotonic_s" not in operator
             and _id(operator.get("holding_ref")) and _id(operator.get("state_ref"))
             and operator["holding_ref"] not in (grasp["invocation_ref"], grasp["state_ref"],
                 grasp["pixel_review_ref"], grasp["reply_sha256"], grasp["call_id"], operator["state_ref"])
             and record["grasp_sha256"] == digest(grasp) and type(record["recorded_ns"]) is int
             and record["recorded_ns"] >= grasp["completed_ns"], "independent_holding_required")
    if event is not None:
        current = event["operator"].copy()
        current.pop("observed_monotonic_s")
        _require(record["recorded_ns"] <= event["live_click"]["clicked_ns"]
                 and digest(current) == digest(operator), "changed_holding_confirmation")


def _deadline(view, event, now, stamp):
    # Measure from acquisition, not from click, queueing or the last sample.
    sample = event["snapshot"]
    _require(_number(now) and type(stamp) is int and now >= event["now"] and stamp >= event["recorded_ns"]
             and 0 <= now - view["capture"]["dexhand"]["stamp"] <= .25
             and 0 <= stamp - view["received_ns"] <= 250_000_000, "expired_frame_at_submission")
    _require(0 <= now - sample["started_s"] <= .25
             and 0 <= stamp - sample["observed_unix_ns"] <= 250_000_000
             and 0 <= now - event["operator"]["observed_monotonic_s"] <= .25,
             "expired_state_at_submission")


def check_reservation(meta, token, bridge_ref, *, start, end, previous=None):
    """A host lease or momentary process sample cannot replace this owner record."""
    _require(_external(token) and _matches(token, exclusive_until_handback=True, clock_id=meta["clock_id"],
             lease_owner=[meta["parent"][k] for k in ("run_id", "task_id", "call_id")], bridge_ref=bridge_ref)
             and _id(token.get("exclusion_ref")) and _number(token.get("observed_monotonic_s"))
             and _number(start) and _number(end) and start <= token["observed_monotonic_s"] <= end
             and end - start <= .25, "workstation_exclusion_required")
    if previous is not None:
        _require(previous == token["exclusion_ref"], "workstation_exclusion_changed")
    if "managed_window" in meta:
        _require(_matches(token, exclusion_ref=meta["managed_window"], source="guarded_station_window"),
                 "managed_window_changed")


def _check_handback_owner(meta, release, proof, bridge_ref, previous):
    _require(_id(previous) and _external(proof) and proof.get("handoff_sha256") == digest(release)
             and type(proof.get("recorded_ns")) is int and proof["recorded_ns"] >= release["recorded_ns"],
             "missing_handback_reservation")
    check_reservation(meta, proof["reservation"], bridge_ref, start=release["now"],
                      end=proof["recorded_s"], previous=previous)


def _boundary(meta, view, event, preview, row, *, historical=False, previous_exclusion=None):
    _require("stock_preview_only" not in event["window"], "preview_cannot_authorize_submission")
    approval, owner, sample = row["approval"], row["ownership"], row["control"]
    parent, window = meta["parent"], event["window"]
    _require(_external(approval) and _matches(approval, granted=True, approved_by=meta["operator"])
             and _id(approval.get("approval_id")) and _id(approval.get("observation_id"))
             and digest(approval.get("parent")) == digest(parent), "current_host_approval_required")
    if meta.get("wire_required"):
        _require(_id(approval.get("object_id")) and _matches(event["live_click"], same_container=True)
                 and _matches(event["operator"],
                 approved_observation_id=approval["observation_id"], approved_object_id=approval["object_id"]),
                 "original_container_confirmation_required")
    _require(_external(owner) and _matches(owner, active_controllers=[],
             lease_owner=[parent[k] for k in ("run_id", "task_id", "call_id")]), "host_ownership_unconfirmed")
    _require(_external(sample) and _matches(sample, source="workstation_bridge", pid=window["pid"],
             arm_owner_pid=window["pid"], process_ticks=window.get("process_ticks"))
             and digest(sample["bridge_id"]) == digest(window["bridge_id"])
             and digest(sample["channels"]) == digest(event["snapshot"]["channels"]),
             "bridge_ownership_unconfirmed")
    legacy = historical and "arm_ownership_schema" not in meta and "arm_lock" not in sample
    managed = "managed_window" in meta
    if managed:
        from .fixed_window_evidence import validate_window_evidence
        proof = validate_window_evidence(window, sample, returning=False)
        _require(_matches(window, source="bridge_stdout", managed=True, exclusion_ref=meta["managed_window"])
                 and proof["locks"] == window["reserved_locks"] and proof["keeper_fds"] == window["reserved_fds"]
                 and all(sample[k + "_lock"]["checks"][0] == proof["locks"][k] for k in ("arm", "body")),
                 "managed_window_changed")
    _require((legacy and not managed) or (_matches(meta, arm_ownership_schema=ARM_LOCK_SOURCE)
             and (managed or _matches(window, source="bridge_tmux")) and type(window.get("process_ticks")) is int
             and window["process_ticks"] > 0 and _matches(sample["channels"], arm="exclusive")
             and arm_lock_verified(sample.get("arm_lock"))), "bridge_ownership_unconfirmed")
    # A single system-wide shared reader does not identify its owner. Check
    # the bridge's own inherited description for the body lock as well.
    old_body = historical and "body_ownership_schema" not in meta and "body_lock" not in sample
    _require(old_body or (not legacy and _matches(meta, body_ownership_schema=ARM_LOCK_SOURCE)
             and body_lock_verified(sample.get("body_lock"), reserved=managed)
             and sample["body_lock"]["checks"][0]["path_device"] != sample["arm_lock"]["checks"][0]["path_device"]),
             "body_ownership_unconfirmed")
    _require(_external(row) and _matches(row, clock_id=meta["clock_id"], event_sha256=digest(event),
                      preview_sha256=digest(preview), sent=False)
             and _matches(sample, clock_id=meta["clock_id"])
             and all(_number(t) for t in (sample["started_s"], sample["sampled_s"], row["checked_s"],
                                          row["registration_complete_s"]))
             and event["now"] <= row["registration_complete_s"] <= sample["started_s"]
             <= sample["sampled_s"] <= row["checked_s"]
             and type(sample["observed_unix_ns"]) is int and type(row["checked_ns"]) is int
             and type(row["registration_complete_ns"]) is int and event["recorded_ns"]
             <= row["registration_complete_ns"] <= sample["observed_unix_ns"] <= row["checked_ns"],
             "invalid_submission_clock_or_evidence")
    if meta.get("wire_required"):
        if _matches(owner, no_send=True):
            _require("station_exclusion" not in owner, "conflicting_diagnostic_exclusion")
        else:
            token = owner.get("station_exclusion")
            _require(_matches(owner, no_send=False), "workstation_exclusion_required")
            if event["request"]["action"] == "place":
                _require(_id(previous_exclusion), "workstation_exclusion_changed")
            check_reservation(meta, token, fx.bridge_identity(window), start=sample["sampled_s"],
                              end=row["checked_s"], previous=previous_exclusion)
    _deadline(view, event, row["checked_s"], row["checked_ns"])
    return "historical_pid_only" if legacy else "fdinfo_verified"


def _dispatch(meta, view, event, boundary, row):
    _require(not meta.get("wire_required") or _matches(boundary["ownership"], no_send=False),
             "diagnostic_only_no_dispatch")
    _require(_external(row) and _matches(row, invocation_ref=event["invocation_ref"],
             clock_id=meta["clock_id"], boundary_sha256=digest(boundary))
             and digest(row["request"]) == digest(event["request"])
             and digest(row["native_args"]) == digest(event["native_args"]),
             "different_dispatched_request")
    _require(_number(row["sent_s"]) and _number(row["recorded_s"])
             and type(row["sent_ns"]) is int and type(row["recorded_ns"]) is int
             and boundary["checked_s"] <= row["sent_s"] <= row["recorded_s"]
             and boundary["checked_ns"] <= row["sent_ns"] <= row["recorded_ns"], "invalid_dispatch_clock")
    if meta.get("wire_required") or "at_write_s" in row or "at_write_ns" in row:
        _require(_number(row.get("at_write_s")) and type(row.get("at_write_ns")) is int
                 and boundary["checked_s"] <= row["at_write_s"] <= row["sent_s"]
                 and boundary["checked_ns"] <= row["at_write_ns"] <= row["sent_ns"],
                 "invalid_first_write_clock")
        _deadline(view, event, row["at_write_s"], row["at_write_ns"])
    _deadline(view, event, row["sent_s"], row["sent_ns"])


def _one_attempt(method):
    """Latch a local stop on errors. A callback may only add late diagnostics."""
    @wraps(method)
    def attempt(self, *args, **kwargs):
        stage = self.stage
        try:
            result = method(self, *args, **kwargs)
            _require(not self._interrupted, "interrupted_transfer")
            return result
        except BaseException as error:
            reason = (str(error) if isinstance(error, ValueError) and str(error).isidentifier()
                      else type(error).__name__)
            self.pause(reason, stage=stage)
            raise
    return attempt


class FixedTransfer(fx.FixedTrial):
    """Single-writer attachment to a host-owned parent call.

    The host creates one fresh instance per invocation. It must serialize
    callbacks and preserve its own ControllerLease even on an exception.
    camera(folder) and ownership_reader(window) are trusted local readers.
    """
    def __init__(self, root, *, parent, hand, operator, clock_id, camera, snapshot, dex_root,
                 ownership_reader, method="auto", log_path=None, require_wire=False, managed=None):
        _require(type(require_wire) is bool, "invalid_fixed_wire_mode")
        self.require_wire = require_wire
        self.managed = managed
        self.parent = deepcopy(parent)
        self.method = method
        self.ownership_reader = ownership_reader
        root = Path(root)
        _require(root.is_dir() and not root.is_symlink() and method in _METHODS
                 and all(map(callable, (camera, snapshot, ownership_reader))), "invalid_transfer_configuration")
        folder = root / fx.transfer_id(self.parent)
        super().__init__(folder, run_id=parent["run_id"], task_id=parent["task_id"],
                         hand=hand, operator=operator, clock_id=clock_id, live=True,
                         camera=camera(folder), snapshot=snapshot, dex_root=dex_root, log_path=log_path)
        self._registration = self._boundary = self._dispatch = self._approval = None
        self._held = None
        self._exclusion_ref = None
        self._interrupted = False

    def _attach_parent(self):
        if self.managed is not None:
            _require(self.require_wire and _id(self.managed.ref), "managed_window_required")
            self.meta["managed_window"] = self.managed.ref
        if self.require_wire:
            self.meta["wire_required"] = True
            self.meta["handback_reservation_required"] = True
            self.meta["direct_place_depth_required"] = True
        self.meta.update(format="619.fixed.v2", parent=deepcopy(self.parent),
                         namespace=fx.transfer_id(self.parent), method=self.method,
                         arm_ownership_schema=ARM_LOCK_SOURCE, body_ownership_schema=ARM_LOCK_SOURCE)

    def child(self, action):
        return _child(self.meta, action)

    def observation_call(self, number):
        _require(type(number) is int and 1 <= number <= 3, "invalid_fixed_view_number")
        return f"{self.meta['namespace']}.view{number}"

    @_one_attempt
    def confirm_holding(self, operator):
        _require(self.stage == "view2" and self._held is None, "unexpected_holding_confirmation")
        row = dict(operator=deepcopy(operator), grasp_sha256=digest(self.receipts[0]), recorded_ns=fx.time_ns())
        fx._save(self.folder, "holding.json", row)
        _holding(self.meta, self.receipts[0], row)
        self._held = row

    @_one_attempt
    def observe(self, observation_call_id):
        if self.stage == "view2":
            _require(self._held is not None, "independent_holding_required")
        return super().observe(observation_call_id)

    @_one_attempt
    def register(self, *, observation_id, frame, x, y):
        """Only allocate and retain a request for the clicked pair."""
        action = self.stage
        self._take(action)
        req = self.child(action)
        ref = req.pop("invocation_ref")
        req.update(observation_id=observation_id, frame=frame, x=x, y=y)
        args = [action]
        if action == "grasp":
            req["method"] = self.method
            args.append(self.method)
        args.extend([req["hand"], str(x), str(y), str(frame)])
        out = dict(request=req, native_args=args, invocation_ref=ref)
        row = dict(deepcopy(out), parent=deepcopy(self.parent), clock_id=self.meta["clock_id"],
                   registered_s=fx.monotonic(), registered_ns=fx.time_ns(), sent=False)
        fx._save(self.folder, action + "-registration.json", row)
        _registered(self.meta, self.views[-1], row)
        self._registration, self.stage = row, action
        return out

    @_one_attempt
    def begin(self, *args, **kwargs):
        result = super().begin(*args, **kwargs)
        event, _ = self.pending
        action = event["request"]["action"]
        self._take(action + "-reply")
        _require(self._registration is not None, "register_before_check")
        _same_event(self._registration, event)
        if action == "place":
            _holding(self.meta, self.receipts[0], self._held, event)
        self._ready = dict(event_sha256=digest(event), preview_sha256=result["preview_sha256"],
                           registration_complete_s=fx.monotonic(), registration_complete_ns=fx.time_ns())
        self.stage = action + "-submit"
        return dict(result, **deepcopy(self._registration), **self._ready, selection=deepcopy(event["selection"]))

    @_one_attempt
    def before_submit(self, *, approval, ownership, clock_id):
        """Call once, AFTER any queue or confirmation and immediately before handoff.

        A returned packet is an unsent record. The sender must not enqueue it,
        sleep on it or authorize motion from it. Report any interruption via pause().
        """
        _require(self.pending is not None, "no_pending_call")
        event, preview = self.pending
        action = event["request"]["action"]
        self._take(action + "-submit")
        _require("stock_preview_only" not in event["window"], "preview_cannot_authorize_submission")
        view = self.views[-1]
        _deadline(view, event, fx.monotonic(), fx.time_ns())
        if self.require_wire:
            _require((self.folder / (action + "-wire.json")).is_file(), "missing_first_write_hook")
        control = self.ownership_reader(deepcopy(event["window"]))
        row = dict(approval=deepcopy(approval() if callable(approval) else approval),
                   ownership=deepcopy(ownership() if callable(ownership) else ownership),
                   clock_id=clock_id, control=deepcopy(control), **self._ready, sent=False)
        owner = row["ownership"]
        if isinstance(owner, dict) and isinstance(owner.get("lease_owner"), tuple):
            owner["lease_owner"] = list(owner["lease_owner"])
        row.update(checked_s=fx.monotonic(), checked_ns=fx.time_ns())
        fx._save(self.folder, action + "-boundary.json", row)
        _boundary(self.meta, view, event, preview, row, previous_exclusion=self._exclusion_ref)
        if self.require_wire and not owner["no_send"]:
            self._exclusion_ref = owner["station_exclusion"]["exclusion_ref"]
        _require(not self._approval or digest(self._approval) == digest(row["approval"]),
                 "different_parent_approval")
        self._approval, self._boundary = row["approval"], row
        out = dict(fx._CLOSED, **{k: deepcopy(self._registration[k]) for k in
                   ("request", "native_args", "invocation_ref", "parent", "registered_s", "registered_ns")},
                   status="submission_boundary", clock_id=clock_id, checked_s=row["checked_s"],
                   checked_ns=row["checked_ns"], frame_deadline_s=view["capture"]["dexhand"]["stamp"] + .25)
        # Disk writes and application checks are part of the 250 ms budget.
        _deadline(view, event, fx.monotonic(), fx.time_ns())
        self.stage = action + "-dispatch"
        return out

    @_one_attempt
    def dispatched(self, request, *, native_args, invocation_ref, sent_s, sent_ns, clock_id,
                   at_write_s=None, at_write_ns=None):
        """Attach actual sender times and arguments. Never pre-fill them."""
        _require(self.pending is not None, "no_pending_call")
        event, _ = self.pending
        action = event["request"]["action"]
        self._take(action + "-dispatch")
        row = dict(request=deepcopy(request), native_args=deepcopy(native_args), invocation_ref=invocation_ref,
                   sent_s=sent_s, sent_ns=sent_ns, clock_id=clock_id, boundary_sha256=digest(self._boundary),
                   recorded_s=fx.monotonic(), recorded_ns=fx.time_ns())
        if at_write_s is not None or at_write_ns is not None:
            row.update(at_write_s=at_write_s, at_write_ns=at_write_ns)
        fx._save(self.folder, action + "-dispatch.json", row)
        _dispatch(self.meta, self.views[-1], event, self._boundary, row)
        self._dispatch = row
        self.stage = action + "-reply"

    @_one_attempt
    def reply(self, request, *, invocation_ref, exit_code, stdout, stderr=None):
        """Retain a late/foreign reply separately. Never advance on it."""
        expected = self.pending and self.pending[0]
        if (self._interrupted or not expected or self.stage != expected["request"]["action"] + "-reply"
                or invocation_ref != expected["invocation_ref"] or request != expected["request"]):
            self.pause("unexpected_or_late_reply")
            stem = "quarantine-" + uuid4().hex
            for suffix, value in ((".stdout", stdout), (".stderr", stderr)):
                if value is not None:
                    with (self.folder / (stem + suffix)).open("xb") as file:
                        file.write(value)
            fx._save(self.folder, stem + ".json", dict(request=request, invocation_ref=invocation_ref,
                     exit_code=exit_code, received_ns=fx.time_ns(), stage="quarantined"))
            raise ValueError("unexpected_or_late_reply")
        result = super().reply(request, invocation_ref=invocation_ref, exit_code=exit_code,
                               stdout=stdout, stderr=stderr)
        _require(self._dispatch["recorded_ns"] <= result["completed_ns"], "reply_before_dispatch")
        self._registration = self._boundary = self._dispatch = None
        return result

    @_one_attempt
    def handoff(self, operator, *, reservation=None):
        returned = super().handoff(operator)
        if self.require_wire:
            _require(callable(reservation), "missing_handback_reservation")
            release = fx._load(self.folder, "handoff.json")
            proof = dict(handoff_sha256=digest(release), reservation=reservation(),
                         recorded_s=fx.monotonic(), recorded_ns=fx.time_ns())
            fx._save(self.folder, "handoff-owner.json", proof)
            _check_handback_owner(self.meta, release, proof, fx.bridge_identity(self.receipts[1]["window"]),
                                  self._exclusion_ref)
        return returned

    def pause(self, reason, *, intervention_ref=None, stage=None):
        """An interruption is terminal for this writer, even during a hold."""
        self._interrupted = True
        stage, self.stage = stage or self.stage, "paused"
        _require(_id(reason) and (intervention_ref is None or _id(intervention_ref)), "invalid_pause")
        if not (self.folder / "pause.json").exists():
            fx._save(self.folder, "pause.json", dict(parent=self.parent, stage=stage, reason=reason,
                     intervention_ref=intervention_ref, recorded_s=fx.monotonic(), recorded_ns=fx.time_ns()))

    def summary(self):
        return review_fixed_transfer(self.folder)


def _recorded_frame_age(folder, child):
    """Diagnostic offsets only, including the last samples of an expired attempt.

    A rejected event may never reach submission(). Do not promote these raw
    readings to checked times or use them in a decision.
    """
    times = {}
    if not child["registered"]:
        return times
    action, stamp = child["action"], child["frame_stamp_s"]

    def add(name, value):
        if _number(value) and value >= stamp and _number((value - stamp) * 1000):
            times[name] = round((value - stamp) * 1000, 3)

    try:
        event = fx._load(folder, action + ".json")
        if (event["invocation_ref"] != child["invocation_ref"]
                or digest(event["request"]) != digest(child["request"])):
            return times
        add("displayed", event["live_click"]["displayed_s"])
        add("clicked", event["live_click"]["clicked_s"])
        add("registered", child["registered_s"])
        add("status_started", event["snapshot"]["started_s"])
        add("status_sampled", event["snapshot"]["sampled_s"])
        add("event_recorded", event["now"])
        if (folder / (action + "-wire.json")).exists():
            wire = fx._load(folder, action + "-wire.json")
            if wire["invocation_ref"] != child["invocation_ref"]:
                return times
            add("registration_complete", wire.get("registration_complete_s"))
            add("line_prepared", wire["prepared_s"])
        boundary = fx._load(folder, action + "-boundary.json")
        if boundary["event_sha256"] != digest(event):
            return times
        add("registration_complete", boundary["registration_complete_s"])
        add("ownership_started", boundary["control"]["started_s"])
        add("ownership_sampled", boundary["control"]["sampled_s"])
        add("checked", boundary["checked_s"])
        if child.get("write_refused"):
            add("write_refused", child["refused_s"])
        for suffix in ("-dispatch.json", "-unknown.json", "-unsent.json"):
            if (folder / (action + suffix)).exists():
                result = fx._load(folder, action + suffix)
                if result["invocation_ref"] == child["invocation_ref"]:
                    add("at_first_write", result.get("at_write_s"))
                    if suffix == "-dispatch.json":
                        add("write_returned", result.get("sent_s"))
                break
    except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError, AttributeError):
        pass  # Report only the readable prefix. The main reader retains its original blocker.
    return times


class TransferReview:
    """Additional replay checks on the FixedTrial reader, never a continuation."""
    def __init__(self, folder, meta, report):
        _require(meta["method"] in _METHODS, "invalid_grasp_method")
        self.folder, self.meta, self.report = folder, meta, report
        self.children = [dict(_child(meta, action), registered=False, boundary=False,
                        dispatched=None if any((folder / (action + suffix)).exists() for suffix in
                            ("-boundary.json", "-unknown.json", "-write-refused.json", "-dispatch.json",
                             "-exit.json", ".stdout")) else False,
                        accepted=None, completed=None) for action in fx._ACTIONS]
        report.update(mode="fixed_transfer", parent=meta["parent"], children=self.children,
                      clock_id=meta["clock_id"], query_only=True, resume_allowed=False,
                      holding=None, control_owner="unknown", last_hand_state="unknown",
                      stop_verified=False, exposure_verified=False, post_settled_verified=False)

    def view(self, view, description):
        n = len(self.report["observations"]) - 1
        cap = view["capture"]
        description.update(observation_id=view["observation"]["observation_id"], local_scene_version=n + 1,
                           after_call_id=cap["after_call_id"], camera_session=cap["session"],
                           received_ns=view["received_ns"], depth_sha256=cap["depth_sha256"],
                           phase=("before_grasp", "held_before_place", "after_handoff")[n])
        if n < 2:
            child = self.children[n]
            self.report["stage"] = child["action"] + "-registration"
            row = self.registration = fx._load(self.folder, child["action"] + "-registration.json")
            support = _registered(self.meta, view, row)
            if support is not None:
                child["measured_support"] = support
            child.update(registered=True, registered_s=row["registered_s"], registered_ns=row["registered_ns"],
                         frame_stamp_s=cap["dexhand"]["stamp"],
                         request=row["request"],
                         native_args=row["native_args"])

    def _refusal(self, child, boundary, *, expired=None):
        """A connected client can reject a stale request either side of the boundary journal."""
        from .fixed_sender import review_write_refusal

        action = child["action"]
        if not self.meta.get("wire_required") or not (self.folder / (action + "-write-refused.json")).exists():
            return
        proof = review_write_refusal(self.folder, action)
        _require(_matches(proof, invocation_ref=child["invocation_ref"], clock_id=self.meta["clock_id"],
                          boundary_sha256=digest(boundary), sent=False, write_called=False)
                 and (expired is None or proof["reason"] == expired and proof["stage"] == action + "-submit"),
                 "unconfirmed_write_refusal")
        child.update(dispatched=False, write_refused=True, refused_s=proof["refused_s"],
                     refused_ns=proof["refused_ns"], wire_sha256=proof["wire_sha256"])
        self.report.update(approval=boundary["approval"], stage=proof["stage"])
        raise ValueError(proof["reason"])

    def submission(self, n, view, event, preview):
        from .fixed_sender import review_write

        child = self.children[n]
        action = child["action"]
        _same_event(self.registration, event)
        if n:
            _holding(self.meta, self.report["receipts"][0], self.held, event)
        child.update(bridge_ref=fx.bridge_identity(event["window"]), bridge_pid=event["window"]["pid"],
                     clicked_s=event["live_click"]["clicked_s"], clicked_ns=event["live_click"]["clicked_ns"],
                     sampled_s=event["snapshot"]["sampled_s"], sampled_ns=event["snapshot"]["observed_unix_ns"],
                     state_ref=event["operator"]["state_ref"],
                     holding_ref=preview.get("holding_ref"),
                     selection=event["selection"])
        self.report.update(stage=action + "-submit", last_hand_state=event["operator"]["hand_state"])
        boundary = fx._load(self.folder, action + "-boundary.json")
        if n:
            _require(digest(boundary["approval"]) == digest(self.report["approval"]), "different_parent_approval")
        try:
            arm_ownership = _boundary(self.meta, view, event, preview, boundary, historical=True,
                                      previous_exclusion=self.children[0].get("station_exclusion_ref"))
        except ValueError as error:
            if str(error) in ("expired_frame_at_submission", "expired_state_at_submission"):
                self._refusal(child, boundary, expired=str(error))
            raise
        self.report.update(stage=action + "-dispatch", approval=boundary["approval"], last_hand_state="unknown")
        child.update(boundary=True, checked_ns=boundary["checked_ns"], checked_s=boundary["checked_s"],
                     registration_complete_ns=boundary["registration_complete_ns"],
                     registration_complete_s=boundary["registration_complete_s"],
                     lease_at_check=boundary["ownership"]["lease_owner"],
                     arm_owner_pid_at_check=boundary["control"]["arm_owner_pid"],
                     arm_ownership_at_check=arm_ownership,
                     body_ownership_at_check=("fdinfo_verified" if "body_lock" in boundary["control"]
                                              else "historical_shared_only"),
                     dispatched=None)
        if self.meta.get("wire_required"):
            owner = boundary["ownership"]
            child.update(no_send=owner["no_send"],
                         station_exclusion_ref=owner.get("station_exclusion", {}).get("exclusion_ref"))
            self._refusal(child, boundary)
        review_write(self.folder, child, boundary, view, event)
        if self.meta.get("wire_required"):
            _require(child.get("wire_sha256"), "missing_first_write_hook")
        if child.get("stopped_before_first_write"):
            raise ValueError("stopped_before_first_write")
        row = fx._load(self.folder, action + "-dispatch.json")
        _dispatch(self.meta, view, event, boundary, row)
        child.update(dispatched=True, sent_ns=row["sent_ns"], sent_s=row["sent_s"])
        if "at_write_s" in row:
            child.update(at_write_s=row["at_write_s"], at_write_ns=row["at_write_ns"],
                         write_returned_s=row["sent_s"], write_returned_ns=row["sent_ns"])
        self.sent_record_ns = row["recorded_ns"]

    def receipt(self, n, callback, result):
        _require(self.sent_record_ns <= callback["completed_ns"], "reply_before_dispatch")
        child = self.children[n]
        action = child["action"]
        if (("skill_listener" in child and result["native_completed"])
                or (self.folder / (action + ".line")).exists() or (self.folder / (action + "-service.json")).exists()):
            from .fixed_sender import check_service_reply
            child["service_line_sha256"] = check_service_reply(
                self.folder, action, child["invocation_ref"], fx._read(self.folder, action + ".stdout"),
                sent_ns=child["sent_ns"], completed_ns=callback["completed_ns"])
        # G1config emits no separate acknowledgement. A successful terminal
        # receipt entails acceptance, but does not timestamp that earlier event.
        completed = result["native_completed"]
        if completed and "receiver_binding" in child:
            from .fixed_guard import check_receiver
            record = check_receiver(self.folder, action, child, fx._load(self.folder, action + "-boundary.json"))
            child["receiver_result_sha256"] = record["result_sha256"]
        child.update(accepted=True if completed else False if result["queued"] is False else None,
                     accepted_ns=None, completed=True if completed else None, exit_code=callback["exit_code"],
                     reply_received_ns=callback["completed_ns"], reply_sha256=callback["reply_sha256"],
                     native_status=result.get("native_status"), reason=result.get("reason"))
        if n == 0 and completed:
            self.report["stage"] = "holding"
            self.held = fx._load(self.folder, "holding.json")
            _holding(self.meta, result, self.held)
            self.report.update(last_hand_state="holding", holding_ref=self.held["operator"]["holding_ref"])

    def check_handback(self, release):
        if self.meta.get("handback_reservation_required") or (self.folder / "handoff-owner.json").exists():
            _require(self.meta.get("handback_reservation_required") is True
                     and (self.folder / "handoff-owner.json").is_file(), "missing_handback_reservation")
            proof = fx._load(self.folder, "handoff-owner.json")
            _check_handback_owner(self.meta, release, proof, self.children[1]["bridge_ref"],
                                  self.children[1]["station_exclusion_ref"])
            self.report["handback_exclusion_ref"] = proof["reservation"]["exclusion_ref"]

    def check_review(self, review):
        _require(review is None or _external(review) and review.get("reviewer") != self.meta["operator"],
                 "independent_reviewer_required")

    def finish(self):
        report = self.report
        if self.meta.get("wire_required"):
            for child in self.children:
                child["recorded_frame_age_ms"] = _recorded_frame_age(self.folder, child)
        report.update(quarantined_replies=len(list(self.folder.glob("quarantine-*.json"))))
        if report["control_returned"]:
            report["last_hand_state"] = "empty"
        pending = next((child for child in self.children
                        if child["dispatched"] is not False and not child["completed"]), None)
        report["query"] = ({k: pending[k] for k in ("run_id", "task_id", "call_id", "invocation_ref")}
                           if pending else None)
        try:
            if (self.folder / "pause.json").exists():
                note = fx._load(self.folder, "pause.json")
                _require(digest(note["parent"]) == digest(self.meta["parent"]) and _id(note["reason"]),
                         "foreign_pause")
                report.update(status="paused", pause=note, reason=note["reason"])
            elif report["quarantined_replies"]:
                report.update(status="paused", reason="unexpected_or_late_reply")
        except (OSError, KeyError, TypeError, ValueError):
            report.update(status="paused", reason="invalid_pause")
        if pending:
            if report.get("reason") == "stopped_before_first_write":
                report["reason"] = "conflicting_no_send_record"
            report["next_action"] = "query_original_call_only"
        elif self.children[0]["completed"] and not report["control_returned"]:
            report["next_action"] = "check_holding_and_control_in_person"
        elif report["control_returned"] and report["status"] == "needs_independent_review":
            report["next_action"] = "review_independent_record"
        else:
            report["next_action"] = "preserve_record_and_stop"
        return report


def review_fixed_transfer(folder, *, review=None, detector=None):
    """Report retained evidence only. No pending state is executable."""
    report = fx.review_fixed_trial(folder, review=review, detector=detector)
    if report["mode"] != "fixed_transfer":
        return dict(fx._CLOSED, status="paused", mode="fixed_transfer", control_returned=None,
                    query_only=True, resume_allowed=False, stage="session",
                    reason=report.get("reason") if report["stage"] == "session" else "host_parent_required")
    return report
