"""One fixed-transfer admission window, shared by the host and receiver.

This is a second check on an independent reservation. It cannot fence an
unmodified listener, a raw drive socket or an onboard controller. It has no
transport, restart, unlock, TTL or method for minting a reservation.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
from threading import Event, RLock

from core.structured_output import strict_json
from . import fixed_trial as fx
from .action_evidence import _id
from .fixed_transfer import _deadline, check_reservation
from .g1config_dexhand import _arguments
from .v6_log import _matches, _require, digest


def check_receiver(folder, action, child, boundary):
    """Do not accept a successful CLI line without a matching receiver record."""
    marker = fx._load(folder, "guard-bound.json")
    peer = child["skill_listener"]
    result = fx._load(folder, action + "-receiver.json")
    observed = fx._load(folder, action + "-receiver-return.json")
    stream = result["stream"]
    _require(_matches(marker, parent=boundary["approval"]["parent"],
                      approval_sha256=digest(boundary["approval"]),
                      bridge_ref=child["bridge_ref"], exclusion_ref=child["station_exclusion_ref"],
                      clock_id=boundary["clock_id"], listener=[peer[k] for k in ("pid", "uid", "process_ticks")])
             and type(marker["sender"]) is list and _peer(tuple(marker["sender"]))
             and type(stream) is list and len(stream) == 2 and stream[0] != stream[1]
             and all(type(n) is int and n > 0 for n in stream) and _matches(
                 result, binding_sha256=digest(marker), invocation_ref=child["invocation_ref"],
                 request_sha256=digest(_arguments(child["request"])),
                 result_sha256=digest(fx._load(folder, action + ".line")))
             and _matches(observed, binding_sha256=digest(marker), invocation_ref=child["invocation_ref"])
             and digest(observed["result"]) == result["result_sha256"]
             and child["receiver_binding"] == digest(marker), "different_fixed_receiver_record")
    if marker.get("bridge_mode") == "standby":
        _require(observed["result"].get("holding_arms") is (action == "grasp"),
                 "unconfirmed_fixed_hold_or_release")
    if action == "place" and (marker.get("bridge_mode") == "standby" or "place_plan_sha256" in observed):
        saved = fx._load(folder, "place-plan.json")
        checksum = digest(saved["plan"])
        _require(_matches(saved, binding_sha256=digest(marker), invocation_ref=child["invocation_ref"],
                          place_plan_sha256=checksum) and observed.get("place_plan_sha256") == checksum
                 and _matches(saved["plan"], **{k: child["request"][k] for k in ("action", "hand", "frame", "x", "y")}),
                 "different_fixed_place_plan")
    return result


def inspect_guard(folder, checkpoint, report):
    """A bridge release can precede a crash in the final parent handback."""
    if not ((folder / "guard-bound.json").exists() or (folder / "guard-returned.json").exists()
            or any(c.get("receiver_binding") for c in report["children"])):
        return
    report.update(receiver_guard="hold", station_exclusion_verified=False,
                  arm_handoff_observed=report.get("control_returned") is True)
    if not report["arm_handoff_observed"]:
        return
    try:
        record = fx._load(folder, "guard-returned.json")
        bound = fx._load(folder, "guard-bound.json")
        binding = digest(bound)
        if bound.get("managed") is True:
            release = fx._load(folder, "station-release.json")
            _require(_matches(release, ref=bound["exclusion_ref"], guard_sha256=digest(record),
                             direct_closed=bound["direct_sha256"])
                     and _matches(release["absence"], status="absence_observed", paths=bound["paths"]),
                     "fixed_station_release_incomplete")
        _require(report["status"] != "paused" and report["host_return_recorded"]
                 and report["host_pending"] is None and all(c.get("receiver_binding") == binding
                 and c.get("receiver_result_sha256") for c in report["children"])
                 and _matches(record, binding_sha256=binding, parent=report["parent"],
                              exclusion_ref=report["handback_exclusion_ref"], checkpoint_sha256=digest(checkpoint)),
                 "fixed_guard_return_incomplete")
    except (OSError, KeyError, TypeError, ValueError, RecursionError, OverflowError):
        report.update(status="paused", control_returned=None, reason="fixed_guard_return_incomplete",
                      next_action="check_holding_and_control_in_person")
    else:
        report["receiver_guard"] = "handback_recorded"


def _peer(value):
    return type(value) is tuple and len(value) == 3 and all(type(n) is int and n > 0 for n in value)


def _mark(folder, name, row):
    # A crash before this is durable must never yield an admission ticket.
    with (folder / name).open("xb") as f:
        f.write(json.dumps(row, allow_nan=False, sort_keys=True).encode())
        f.flush()
        os.fsync(f.fileno())
    if os.name == "posix":
        fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class FixedGuard:
    """Single-use gate for a supervisor's dedicated window, closed by default.

    The supervisor pins both (pid, uid, start ticks) triples and supplies
    the same persistent directory even after a host restart. The independent
    reservation remains mandatory for paths outside the guarded receiver.
    Emergency stop/takeover must stay independent of this object's mutex.
    """
    def __init__(self, *, reservation, sender, listener, journal, stream_pair, managed=None):
        folder = Path(journal)
        _require(_peer(sender) and _peer(listener) and callable(reservation) and callable(stream_pair)
                 and folder.is_dir() and folder.resolve() == folder, "fixed_supervisor_required")
        self._sender, self._listener = sender, listener
        self._reservation, self._folder = reservation, folder
        self.stream_pair = stream_pair
        _require(managed is None or managed is reservation, "different_managed_reservation")
        self.managed = managed
        self._mutex, self._stop = RLock(), Event()
        self._phase, self._ref, self._bridge = "new", None, None
        self._ticket = self._inv = self._result = None
        self._adapter = self._approval = None
        self.reason = None

    def same_process(self, listener):
        return self._sender == self._listener == tuple(listener[k] for k in ("pid", "uid", "process_ticks"))

    @property
    def phase(self):
        return "hold" if self._stop.is_set() else self._phase

    def fail_closed(self, reason):
        # No journal, remote callback, or mutex ahead of the original halt.
        self._stop.set()
        if self.reason is None:
            self.reason = reason if _id(reason) else "fixed_guard_interrupted"

    def _live(self):
        _require(not self._stop.is_set(), "fixed_guard_stopped")

    def _read(self, *, after_return=False):
        self._live()
        try:
            host = self._adapter
            _require(host is not None and host.station_exclusion is self and not host.trial._interrupted
                     and host.active_controllers() == [], "fixed_guard_disconnected")
            if not after_return:
                _require(host.current_approval() == self._approval, "fixed_guard_approval_changed")
            start = fx.monotonic()
            token = deepcopy(self._reservation())
            _require(isinstance(token, dict) and _id(token.get("bridge_ref")),
                     "workstation_exclusion_required")
            check_reservation(host.trial.meta, token, self._bridge or token["bridge_ref"],
                              start=start, end=fx.monotonic(), previous=self._ref)
            self._live()
            return token
        except BaseException:
            self.fail_closed("fixed_reservation_lost")
            raise

    def bind(self, adapter):
        with self._mutex:
            _require(self.phase == "new", "fixed_guard_already_consumed")
            self._phase = "binding"
            try:
                self._adapter = adapter
                self._approval = adapter.current_approval()
                if self.managed is not None:
                    self.managed.bind(adapter, self._approval)
                token = self._read()
                self._ref, self._bridge = token["exclusion_ref"], token["bridge_ref"]
                marker = dict(
                    parent=self._approval["parent"], approval_sha256=digest(self._approval),
                    sender=self._sender, listener=self._listener, bridge_ref=self._bridge,
                    exclusion_ref=self._ref, clock_id=token["clock_id"], recorded_ns=fx.time_ns())
                if self.managed is not None:
                    if self.managed.initial.get("bridge_mode") == "standby":
                        marker["bridge_mode"] = "standby"
                    marker.update(managed=True, direct_sha256=digest(self.managed.original["direct"]),
                                  paths={k: v["path_device"] for k, v in
                                                       self.managed.original["locks"].items()})
                _mark(self._folder, "guard-open.json", marker)
                _mark(adapter.trial.folder, "guard-bound.json", marker)
                self.binding = digest(marker)
                self._read()
                self._phase = "grasp"
            except BaseException:
                self.fail_closed("fixed_window_already_used_or_unavailable")
                raise

    def __call__(self):
        """Supply the original proof, never a locally asserted substitute."""
        with self._mutex:
            _require(self._ref and self.phase not in ("binding", "returned"), "fixed_guard_not_bound")
            return self._read()

    def check_stage(self, name):
        with self._mutex:
            _require(name in ("grasp", "place", "handback") and self.phase == name,
                     "fixed_guard_wrong_stage")
            self._read()

    def arm(self, inv, listener, stream):
        """After the CLI connection and boundary journal, before the final age check."""
        with self._mutex:
            call = inv.call
            req = call["request"]
            self.check_stage(req["action"])
            _require(stream is not None and inv.adapter is self._adapter and inv.trial is self._adapter.trial
                     and inv.trial._exclusion_ref == self._ref
                     and fx.bridge_identity(inv.trial.pending[0]["window"]) == self._bridge
                     and _matches(listener, **dict(zip(("pid", "uid", "process_ticks"), self._listener))),
                     "foreign_fixed_guard_call")
            self._inv, self._request = inv, digest(_arguments(req))
            self._stream = stream
            self._phase = "armed"

    def begin(self, peer, req, connection):
        """Atomic consumption by the original Handler after request validation."""
        with self._mutex:
            _require(self.phase == "armed" and _peer(peer) and peer == self._sender
                     and digest(req.model_dump(mode="json")) == self._request,
                     "unregistered_fixed_request")
            pair = self.stream_pair(self._stream, connection)
            _require(type(pair) is tuple and len(pair) == 2 and pair[0] != pair[1]
                     and all(type(i) is int and i > 0 for i in pair), "fixed_connection_unconfirmed")
            self._read()
            trial = self._inv.trial
            _require(self._inv._phase in ("at_write", "write_returned")
                     and trial.pending and trial.pending[0]["invocation_ref"] == self._inv.call["invocation_ref"],
                     "fixed_first_write_not_started")
            try:
                _deadline(trial.views[-1], trial.pending[0], fx.monotonic(), fx.time_ns())
            except BaseException:
                self.fail_closed("expired_fixed_admission")
                raise
            self._live()
            self._pair, self._accepted = pair, req
            self._place_plan = None
            self._claimed = False
            self._phase, self._ticket = "executing", object()
            return self._ticket

    def accepted_request(self, req):
        with self._mutex:
            _require(self.phase == "executing" and not self._claimed and req is self._accepted
                     and digest(req.model_dump(mode="json")) == self._request,
                     "unregistered_fixed_request")
            self._read()
            self._claimed = True

    def pulse(self, ticket):
        with self._mutex:
            _require(self.phase == "executing" and self._claimed and self._ticket is ticket, "fixed_ticket_invalid")
            self._read()

    def bridge_request(self, peer):
        """Optional pre-dispatch hook for a cooperating bridge. Never opens one."""
        with self._mutex:
            _require(self.phase == "executing" and self._claimed and _peer(peer) and peer == self._listener,
                     "unregistered_arm_client")
            self._read()

    def ordinary_request(self):
        """Cooperating navigation/body dispatchers call this before ordinary work only."""
        _require(self.phase == "returned", "ordinary_controller_excluded")

    def record_place_plan(self, req, prepared):
        from .field_cup_return import capture_place_plan

        with self._mutex:
            self.pulse(self._ticket)
            _require(req is self._accepted and req.action == "place" and self._place_plan is None
                     and digest(req.model_dump(mode="json")) == self._request, "unexpected_place_plan")
            plan = capture_place_plan(req, prepared)
            checksum = digest(plan)
            fx._save(self._inv.trial.folder, "place-plan.json", dict(
                invocation_ref=self._inv.call["invocation_ref"], binding_sha256=self.binding,
                plan=plan, place_plan_sha256=checksum))
            self._place_plan = checksum

    def finish(self, ticket, result):
        with self._mutex:
            # The server can finish after stop/disconnect. Retain the actual
            # return separately. It is never a substitute for the client line.
            _require(self._phase == "executing" and self._ticket is ticket and self._claimed,
                     "fixed_ticket_invalid")
            call = self._inv.call
            action = call["request"]["action"]
            row = dict(invocation_ref=call["invocation_ref"], binding_sha256=self.binding, result=result)
            if self._place_plan is not None:
                row["place_plan_sha256"] = self._place_plan
            fx._save(self._inv.trial.folder, action + "-receiver-return.json", row)
            if self.managed is not None and result.get("status") == "completed":
                _require(result.get("holding_arms") is (action == "grasp")
                         and (action == "grasp" or self._place_plan is not None),
                         "unconfirmed_fixed_hold_or_release")
            self.pulse(ticket)
            self._result, self._ticket = digest(result), None
            self._accepted = self._stream = None
            self._phase = "receipt"

    def reconcile(self, inv, line):
        """Reject before a different or unguarded reply can update hand state."""
        with self._mutex:
            self._read()
            _require(self.phase == "receipt" and self._inv is inv
                     and digest(strict_json(line.decode("utf-8"))) == self._result,
                     "missing_guarded_service_result")
            fx._save(inv.trial.folder, inv.call["request"]["action"] + "-receiver.json", dict(
                binding_sha256=self.binding, invocation_ref=inv.call["invocation_ref"],
                request_sha256=self._request, result_sha256=self._result, stream=list(self._pair)))
            self._phase = "reconciled"

    def confirm(self, inv):
        """Only a matching original service line AND the checked client exit advance."""
        with self._mutex:
            self._read()
            action = inv.call["request"]["action"]
            trial = inv.trial
            _require(self.phase == "reconciled" and self._inv is inv and inv._phase == "exited"
                     and trial.receipts[-1]["invocation_ref"] == inv.call["invocation_ref"]
                     and digest(fx._load(trial.folder, action + ".line")) == self._result,
                     "missing_guarded_service_result")
            self._phase = "place" if action == "grasp" else "handback"
            self._inv = self._result = None

    def returned(self, checkpoint):
        """The independent holder still owns exclusion until *after* this check."""
        with self._mutex:
            host = self._adapter
            parent = self._approval["parent"]
            key = tuple(parent[k] for k in ("run_id", "task_id", "call_id"))
            state = host.session.checkpoint()
            _require(self.phase == "handback" and host.lease.owner == key and host.session.pending is None
                     and host.trial.stage == "done" and state == fx._load(checkpoint.parent, checkpoint.name),
                     "fixed_handback_unconfirmed")
            self._read(after_return=True)
            record = dict(
                parent=self._approval["parent"], exclusion_ref=self._ref, recorded_ns=fx.time_ns(),
                binding_sha256=self.binding, checkpoint_sha256=digest(state))
            _mark(self._folder, "guard-checked.json", record)
            self._read(after_return=True)
            if self.managed is not None:
                receipt = self.managed.release(record, checkpoint)
                _mark(host.trial.folder, "station-release.json", receipt)
                self._live()
            _mark(host.trial.folder, "guard-returned.json", record)
            if self.managed is None:
                self._read(after_return=True)
            self._live()
            host.lease.release(key)
            self._phase = "returned"
