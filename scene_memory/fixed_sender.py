"""One synchronous callback at the existing G1config client's first write.

This module has no socket, command runner or transport. The caller retains
its own validation, connect, timeout, heartbeat and response handling.
A checked packet is for evidence only. Nothing here authorizes execution.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from core.structured_output import strict_json
from . import fixed_trial as fx
from .action_evidence import _id
from .desk_placement import _number
from .fixed_observation import _utc
from .fixed_transfer import _child, _deadline, _same_event
from .g1config_dexhand import _arguments
from .v6_log import _matches, _require, digest


_REFUSAL_ERRORS = (AttributeError, KeyError, OSError, OverflowError, RecursionError, TypeError, ValueError)


def projected_line(request):
    """Offline projection only. Compare with the client's own validated bytes in tests."""
    args = _arguments(request)
    fields = ("hand", "x", "y", "frame", "action", "method")
    body = {k: args[k] for k in fields if k in args}
    return json.dumps(body, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _check_line(data, request):
    _require(type(data) is bytes and 1 < len(data) < 4096 and data.endswith(b"\n")
             and data.count(b"\n") == 1 and b"\r" not in data, "invalid_fixed_wire_line")
    body = strict_json(data.decode("utf-8"))
    _require(digest(body) == digest(_arguments(request)), "different_fixed_wire_request")


def _peer_valid(row):
    return (isinstance(row, dict) and set(row) == {"pid", "uid", "process_ticks", "socket_id"}
            and all(type(row[k]) is int and row[k] > 0 for k in ("pid", "uid", "process_ticks"))
            and type(row["socket_id"]) is list and len(row["socket_id"]) == 3
            and all(type(n) is int and n >= 0 for n in row["socket_id"]))


def check_service_reply(folder, action, invocation_ref, stdout, *, sent_ns, completed_ns):
    """Keep the original line even when the CLI's json.loads would silently normalize it."""
    record = fx._load(folder, action + "-service.json")
    line = fx._read(folder, action + ".line")
    _require(1 < len(line) <= 65536 and line.endswith(b"\n") and line.count(b"\n") == 1
             and _matches(record, invocation_ref=invocation_ref, line_sha256=sha256(line).hexdigest(),
                          stdout_sha256=sha256(stdout).hexdigest())
             and type(record["received_ns"]) is int and sent_ns <= record["received_ns"] <= completed_ns
             and digest(strict_json(line.decode("utf-8"))) == digest(strict_json(stdout.decode("utf-8"))),
             "different_original_service_reply")
    return record["line_sha256"]


class FixedInvocation:
    """A single registered child, held by the original caller until its exit.

    Do not call before_first_write at registration or before connect. An
    exception from it must prevent the first write. An exception during the
    original write is unknown, including when the CLI still says 'failed'.
    """
    def __init__(self, adapter, registration, *, selection_ref):
        self.adapter = adapter
        self.trial = adapter.trial
        _require(self.trial and self.trial.require_wire, "missing_first_write_hook")
        self._row = deepcopy(registration)
        self._review = selection_ref
        self._action = self._row["request"]["action"]
        self._phase = "registered"
        self._reservation = self._listener = None
        self._guard = None
        self.boundary = None

    def attach_guard(self, guard):
        self.check_registration()
        _require(self._guard is None and guard is self.adapter.station_exclusion,
                 "fixed_guard_disconnected")
        self._guard = guard

    @property
    def call(self):
        return {k: deepcopy(self._row[k]) for k in ("request", "invocation_ref", "native_args", "clock_id")}

    def check_registration(self):
        """Reject reuse before even asking an owner for a connection."""
        _require(self._phase == "registered" and self.trial is self.adapter.trial
                 and self.trial.stage == self._action + "-submit"
                 and self.trial.pending and self.trial.pending[0]["invocation_ref"] == self._row["invocation_ref"],
                 "unexpected_first_write")
        self.adapter.current_approval()

    def reserve_connection(self, exclusion_ref):
        self.check_registration()
        _require(self._reservation is None and _id(exclusion_ref), "unexpected_client_connection")
        self._reservation = exclusion_ref

    def bind_connected_peer(self, listener, *, stream=None):
        _require(self._reservation and self._listener is None and _peer_valid(listener),
                 "unconfirmed_skill_listener")
        if self._action == "place":
            grasp = fx._load(self.trial.folder, "grasp-wire.json")
            _require(grasp.get("skill_listener") == listener, "skill_listener_changed")
        self._listener = deepcopy(listener)
        self._stream = stream

    def before_first_write(self, data, *, request, native_args, invocation_ref, clock_id):
        """Check after all waits and serialization. Return no reusable permit."""
        self._check(data, request=request, native_args=native_args, invocation_ref=invocation_ref,
                    clock_id=clock_id, no_send=False)

    def _check(self, data, *, request, native_args, invocation_ref, clock_id, no_send):
        trial, row = self.trial, self._row
        try:
            self.check_registration()
            self._phase = "checking"
            actual = dict(request=request, invocation_ref=invocation_ref, native_args=native_args, clock_id=clock_id)
            _require(digest(actual) == digest(self.call) and _matches(row, sent=False, status="recorded")
                     and trial.pending and all(digest(row[k]) == digest(trial.pending[0][k])
                                               for k in ("request", "invocation_ref", "native_args"))
                     and clock_id == trial.meta["clock_id"], "different_fixed_sender_call")
            fx._native_request(actual)
            _check_line(data, request)
            # All I/O precedes the final authority and age checks.
            wire = dict(actual, selection_ref=self._review, line=data.decode("utf-8"),
                        registration_complete_s=row["registration_complete_s"],
                        sha256=sha256(data).hexdigest(), prepared_s=fx.monotonic(), prepared_ns=fx.time_ns())
            if self._reservation is not None:
                _require(not no_send and self._listener is not None, "unconfirmed_skill_listener")
                wire.update(skill_listener=self._listener, preconnect_exclusion_ref=self._reservation)
            if self._guard is not None:
                wire["receiver_binding"] = self._guard.binding
            fx._save(trial.folder, self._action + "-wire.json", wire)
            self.boundary = self.adapter.before_submit(selection_ref=self._review, no_send=no_send)
            if self._reservation is not None:
                _require(self.trial._exclusion_ref == self._reservation, "workstation_exclusion_changed")
            if self._guard is not None:
                _require(not no_send and self._reservation is not None, "fixed_guard_disconnected")
                self._guard.arm(self, self._listener, self._stream)
            # Last local sample, including the cost of the boundary journal.
            # This is neither a send nor a service acknowledgement.
            self.boundary.update(at_write_s=fx.monotonic(), at_write_ns=fx.time_ns())
            _deadline(trial.views[-1], trial.pending[0], self.boundary["at_write_s"],
                      self.boundary["at_write_ns"])
            self._phase = "closed" if no_send else "at_write"
        except BaseException as exc:
            if self._guard is not None:
                self._guard.fail_closed("fixed_first_write_interrupted")
            self._phase = "blocked"
            trial.pause(str(exc) if type(exc) is ValueError and str(exc).isidentifier()
                        else "fixed_first_write_interrupted")
            raise

    def _unknown(self, reason):
        """Missing callbacks cannot prove no write, even if the CLI reports failure."""
        name = self._action + "-unknown.json"
        if (self.trial.folder / name).exists():
            return
        row = dict(invocation_ref=self._row["invocation_ref"], sent=None,
                   reason=reason, recorded_ns=fx.time_ns())
        if self.boundary and "at_write_s" in self.boundary:
            row.update(at_write_s=self.boundary["at_write_s"], at_write_ns=self.boundary["at_write_ns"])
        fx._save(self.trial.folder, name, row)

    def _record_refusal(self, proof, raw):
        """Only the connected CLI's synchronous pre-write exception path calls this."""
        if (self._phase != "blocked" or self._guard is None or self._guard.phase != "hold"
                or not self.trial._interrupted or self.trial.stage != "paused"
                or not _matches(proof, **self.call)
                or not _matches(raw, request=proof["request"], invocation_ref=proof["invocation_ref"])):
            return False
        folder, action = self.trial.folder, self._action
        try:
            cli_exit_s, cli_exit_ns = fx.monotonic(), fx.time_ns()
            boundary = fx._load(folder, action + "-boundary.json")
            pause = fx._load(folder, "pause.json")
            row = dict(proof, stage=pause["stage"], sent=False, connected=True, write_called=False,
                       service_reply=False, boundary_sha256=digest(boundary), pause_sha256=digest(pause),
                       cli_exit_s=cli_exit_s, cli_exit_ns=cli_exit_ns,
                       capture_sha256=digest(self.trial.views[-1]["capture"]),
                       wire_record_sha256=digest(fx._load(folder, action + "-wire.json")),
                       stdout=raw["stdout"].decode("utf-8"), stderr=raw["stderr"].decode("utf-8"),
                       exit_code=raw["exit_code"], stdout_sha256=sha256(raw["stdout"]).hexdigest())
            _check_refusal(folder, action, row)
            fx._save(folder, action + "-write-refused.json", row)
        except _REFUSAL_ERRORS:
            # Missing journal, unfamiliar CLI exit, interrupted persistence,
            # etc. Keep the ordinary unknown and quarantine handling.
            return False
        self._phase = "exited"
        return True

    def written(self):
        """The existing caller invokes this immediately AFTER its first write returns."""
        sent_s, sent_ns = fx.monotonic(), fx.time_ns()
        if self._phase != "at_write":
            self.trial.pause("unexpected_write_completion")
            self._unknown("unexpected_write_completion")
            raise ValueError("unexpected_write_completion")
        self._phase = "write_returned"
        self.trial.dispatched(**self.call, sent_s=sent_s, sent_ns=sent_ns,
                              at_write_s=self.boundary["at_write_s"], at_write_ns=self.boundary["at_write_ns"])

    def receive_exit(self, *, request, invocation_ref, stdout, exit_code, stderr=None):
        """Save original bytes, including rejected, failed and late returns."""
        if self._phase != "write_returned":
            if self._guard is not None:
                self._guard.fail_closed("fixed_write_not_confirmed")
            reason = "first_write_outcome_unknown" if self._phase == "at_write" else "no_matching_write_completion"
            self.trial.pause(reason)
            if self._phase != "exited":
                self._unknown(reason)
        self._phase = "exited"
        return self.trial.reply(request, invocation_ref=invocation_ref, stdout=stdout, stderr=stderr,
                                exit_code=exit_code)

    def stop_before_write(self, data, **actual):
        """Terminal no-send branch, usable without a transport. Never creates a dispatch."""
        self._check(data, **actual, no_send=True)
        trial = self.trial
        trial.pause("stopped_before_first_write")
        record = dict(invocation_ref=self._row["invocation_ref"], sent=False,
                      at_write_s=self.boundary["at_write_s"], at_write_ns=self.boundary["at_write_ns"],
                      boundary_sha256=digest(fx._load(trial.folder, self._action + "-boundary.json")),
                      wire_sha256=sha256(data).hexdigest())
        fx._save(trial.folder, self._action + "-unsent.json", record)
        return deepcopy(self.boundary)


def _review_wire(folder, child, boundary):
    action = child["action"]
    wire = fx._load(folder, action + "-wire.json")
    line = wire["line"].encode("utf-8")
    _check_line(line, child["request"])
    _require(_matches(wire, invocation_ref=child["invocation_ref"], clock_id=boundary["clock_id"],
                      sha256=sha256(line).hexdigest(), selection_ref=child["selection"]["review_ref"])
             and digest(wire["request"]) == digest(child["request"])
             and digest(wire["native_args"]) == digest(child["native_args"])
             and type(wire["prepared_ns"]) is int and _number(wire["prepared_s"])
             and boundary["registration_complete_ns"] <= wire["prepared_ns"] <= boundary["checked_ns"]
             and boundary["registration_complete_s"] <= wire["prepared_s"] <= boundary["checked_s"],
             "changed_fixed_wire")
    child.update(wire_sha256=wire["sha256"], prepared_s=wire["prepared_s"], prepared_ns=wire["prepared_ns"])
    if "skill_listener" in wire or "preconnect_exclusion_ref" in wire:
        listener = wire.get("skill_listener")
        _require(_peer_valid(listener) and _id(wire.get("preconnect_exclusion_ref"))
                 and wire["preconnect_exclusion_ref"] == child["station_exclusion_ref"],
                 "unconfirmed_skill_listener")
        if action == "place":
            _require(fx._load(folder, "grasp-wire.json").get("skill_listener") == listener,
                     "skill_listener_changed")
        child["skill_listener"] = listener
    if "receiver_binding" in wire or ((folder / "guard-bound.json").exists() and not child["no_send"]):
        _require("skill_listener" in child and _id(wire.get("receiver_binding"))
                 and wire["receiver_binding"] == digest(fx._load(folder, "guard-bound.json")),
                 "different_fixed_receiver_record")
        child["receiver_binding"] = wire["receiver_binding"]
    return wire


def _check_refusal(folder, action, row):
    """Verify an explicit refusal. File absence and CLI errors alone never qualify."""
    meta = fx._load(folder, "run.json")
    child = _child(meta, action)
    event = fx._load(folder, action + ".json")
    registration = fx._load(folder, action + "-registration.json")
    boundary = fx._load(folder, action + "-boundary.json")
    pause = fx._load(folder, "pause.json")
    guard = fx._load(folder, "guard-bound.json")
    reason = row["reason"]
    _require(reason in ("expired_frame_at_submission", "expired_state_at_submission")
             and _matches(meta, wire_required=True)
             and _matches(pause, parent=meta["parent"], reason=reason, stage=row["stage"], intervention_ref=None)
             and row["stage"] in (action + "-submit", action + "-dispatch")
             and _matches(boundary, clock_id=meta["clock_id"], sent=False, event_sha256=digest(event))
             and _matches(boundary["ownership"], no_send=False)
             and _matches(registration, parent=meta["parent"], clock_id=meta["clock_id"],
                          invocation_ref=child["invocation_ref"], sent=False)
             and _matches(event["request"], **{k: v for k, v in child.items() if k != "invocation_ref"}),
             "different_refusal_call")
    _same_event(registration, event)
    fx._native_request(event)
    child.update(request=event["request"], native_args=event["native_args"], selection=event["selection"],
                 no_send=False, station_exclusion_ref=boundary["ownership"]["station_exclusion"]["exclusion_ref"])
    wire = _review_wire(folder, child, boundary)
    peer = [child["skill_listener"][k] for k in ("pid", "uid", "process_ticks")]
    _require(_matches(guard, parent=meta["parent"], clock_id=meta["clock_id"], listener=peer,
                      exclusion_ref=child["station_exclusion_ref"], approval_sha256=digest(boundary["approval"]))
             and _matches(row, invocation_ref=child["invocation_ref"], request=event["request"],
                          native_args=event["native_args"], clock_id=meta["clock_id"], sent=False,
                          connected=True, write_called=False, service_reply=False, wire_sha256=wire["sha256"],
                          trace=["connect", "first_write_hook"], wire_record_sha256=digest(wire),
                          boundary_sha256=digest(boundary), pause_sha256=digest(pause)),
             "different_refusal_evidence")
    expected = json.dumps(dict(finished=True, status="failed", verified=False, error=reason)) + "\n"
    _require(_matches(row, exit_code=1, stderr="", stdout=expected,
                      stdout_sha256=sha256(expected.encode()).hexdigest()), "different_refusal_cli")
    _require(_number(row["refused_s"]) and type(row["refused_ns"]) is int
             and _number(row["cli_exit_s"]) and type(row["cli_exit_ns"]) is int
             and _number(pause["recorded_s"]) and type(pause["recorded_ns"]) is int
             and boundary["checked_s"] <= pause["recorded_s"] <= row["refused_s"] <= row["cli_exit_s"]
             and boundary["checked_ns"] <= pause["recorded_ns"] <= row["refused_ns"] <= row["cli_exit_ns"],
             "invalid_refusal_clock")
    capture = fx._load(folder / ("view" + str(child["scene_version"])), "capture.json")
    _require(row["capture_sha256"] == digest(capture) and _matches(capture, web_frame_id=event["request"]["frame"],
                      sha256=event["selection"]["image_sha256"]), "different_refusal_frame")
    view = dict(capture=capture, received_ns=_utc(capture["dexhand"]))
    try:
        _deadline(view, event, pause["recorded_s"], pause["recorded_ns"])
    except ValueError as exc:
        _require(str(exc) == reason, "different_refusal_deadline")
    else:
        raise ValueError("missing_expired_deadline")
    _require(not any((folder / (action + suffix)).exists() for suffix in (
        "-dispatch.json", "-unknown.json", "-unsent.json", "-client-stop.json", "-exit.json",
        ".stdout", ".stderr", ".line", "-service.json", "-receiver.json", "-receiver-return.json"))
        and not any(folder.glob("quarantine-*")) and not (folder / "handoff.json").exists()
        and (action != "grasp" or not (folder / "holding.json").exists() and not any(folder.glob("place*"))),
        "conflicting_refusal_record")


def review_write_refusal(folder, action):
    """Return only positive, consistent local evidence. Never upgrade a legacy unknown."""
    try:
        if action not in fx._ACTIONS:
            return None
        folder = Path(folder)
        row = fx._load(folder, action + "-write-refused.json")
        _check_refusal(folder, action, row)
        return row
    except _REFUSAL_ERRORS:
        return None


def review_write(folder, child, boundary, view, event):
    """Check an attached client record against the independently read original child."""
    action = child["action"]
    closed_name = action + "-unsent.json"
    if (folder / (action + "-write-refused.json")).exists():
        raise ValueError("first_write_refusal_requires_review")
    if not (folder / (action + "-wire.json")).exists() and not (folder / closed_name).exists():
        return
    wire = _review_wire(folder, child, boundary)
    if (folder / (action + "-unknown.json")).exists():
        raise ValueError("first_write_outcome_unknown")
    if (folder / closed_name).exists():
        stop = fx._load(folder, closed_name)
        _require(_matches(boundary["ownership"], no_send=True)
                 and _matches(stop, invocation_ref=child["invocation_ref"], sent=False, wire_sha256=wire["sha256"],
                          boundary_sha256=digest(boundary))
                 and _matches(fx._load(folder, "pause.json"), reason="stopped_before_first_write",
                              stage=action + "-dispatch")
                 and not any((folder / (action + suffix)).exists()
                             for suffix in ("-dispatch.json", "-exit.json", ".stdout", ".stderr", ".line",
                                            "-service.json", "-receiver.json", "-receiver-return.json"))
                 and "skill_listener" not in wire and "receiver_binding" not in wire
                 and not any(folder.glob("quarantine-*")), "conflicting_no_send_record")
        if (folder / (action + "-client-stop.json")).exists():
            cut = fx._load(folder, action + "-client-stop.json")
            _require(_matches(cut, invocation_ref=child["invocation_ref"], native_args=child["native_args"],
                             trace=["connect_intercepted", "first_write_hook"], socket_opened=False,
                             service_reply=False, sent=False, exit_code=1, stderr="")
                     and _matches(strict_json(cut["stdout"]), status="failed", verified=False,
                                  error="stopped_before_first_write"), "different_client_stop")
            child.update(client_connection="intercepted", service_reply=False)
        _deadline(view, event, stop["at_write_s"], stop["at_write_ns"])
        _require(stop["at_write_s"] >= boundary["checked_s"] and stop["at_write_ns"] >= boundary["checked_ns"],
                 "invalid_first_write_clock")
        child.update(dispatched=False, stopped_before_first_write=True,
                     at_write_s=stop["at_write_s"], at_write_ns=stop["at_write_ns"])
