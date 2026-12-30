"""Passive attachment to a host's single, separately approved DexHand trial.

There is deliberately no command runner. The caller that owns a G1config
invocation supplies its original request and callback, even on timeout. A
completed command is never evidence of a grasp, a release or a safe retry.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, time_ns

from core.structured_output import strict_json
from .action_evidence import _id
from .desk_placement import _number
from .field_cup_return import _read
from .fixed_bridge import begin_bridge, finish_bridge, review_bridge_return, review_bridge_start
from .fixed_observation import capture_view, prepare_view, review_fixed_outcome, review_placement_photo
from .fixed_pixel import review_fixed_pixel
from .g1config_dexhand import review_dexhand_receipt
from .topagent_effect import _external
from .v6_log import _matches, _require, digest


_CLOSED = dict(sent=False, allows_motion=False, execution_authorized=False,
               physical_result_verified=False, retry_allowed=False, stop_verified=False)
_ACTIONS = ("grasp", "place")
_SCOPE = ("run_id", "task_id", "call_id", "scene_version", "observation_id")


def transfer_id(parent):
    """Reserve the host's call, even if a restart changes plan or scene."""
    identifiers = ("run_id", "task_id", "call_id")
    _require(_external(parent) and set(parent) == {*identifiers, "step_id", "plan_version", "scene_version"}
             and all(_id(parent[k]) and not parent[k].startswith("probe-") for k in (*identifiers, "step_id"))
             and type(parent["plan_version"]) is int and parent["plan_version"] > 0
             and type(parent["scene_version"]) is int and parent["scene_version"] >= 0,
             "invalid_fixed_parent")
    return "transfer-" + digest({k: parent[k] for k in identifiers})[:32]


def _session(meta):
    _require(_external(meta) and meta.get("hand") in ("left", "right")
             and all(_id(meta.get(k)) for k in ("run_id", "task_id", "clock_id", "operator"))
             and ("live_selection" not in meta or meta["live_selection"] is True)
             and meta.get("format") in ("619.fixed.v1", "619.fixed.v2"), "invalid_fixed_session")
    scope = dict(run_id=meta["run_id"], task_id=meta["task_id"])
    if meta["format"] == "619.fixed.v2":
        _require(meta.get("live_selection") and _matches(meta.get("parent"), **scope)
                 and meta.get("namespace") == transfer_id(meta["parent"]), "invalid_fixed_parent")
    else:
        _require("parent" not in meta and "namespace" not in meta, "invalid_fixed_session")
    return scope


def _operator(meta, row, refs):
    _require(_matches(row, operator=meta["operator"], hand=meta["hand"], activity="idle")
             and _id(row.get("state_ref")) and row["state_ref"] not in refs,
             "operator_or_state_changed")


def _native_request(event):
    """Audit the original host argument tail. Never infer pixels from a reply."""
    req, args = event["request"], event["native_args"]
    _require(isinstance(args, list) and all(type(arg) is str for arg in args)
             and len(args) == (6 if req["action"] == "grasp" else 5)
             and args[0] == req["action"] and args[-4] == req["hand"]
             and (args[0] == "place" or args[1] == req["method"])
             and all(s.isascii() and s.isdecimal() and int(s) == req[k]
                     for s, k in zip(args[-3:], ("x", "y", "frame"))),
             "native_request_mismatch")


def _check_clock(event, earliest_ns):
    stamp = event["recorded_ns"]
    sample = event["snapshot"]
    _require(type(stamp) is int and earliest_ns < sample["observed_unix_ns"] <= stamp
             and 0 <= stamp - sample["observed_unix_ns"] <= 250_000_000
             and 0 <= event["now"] - sample["sampled_s"] <= .25,
             "invalid_fixed_event_time")


def bridge_identity(window):
    """Compare the preflight bridge with the one at click, excluding call IDs and time."""
    return digest({k: window.get(k) for k in ("bridge_id", "pid", "source", "log_id", "offset",
                                              "process_ticks", "prefix_sha256")})


def _check_live_click(view, event):
    click, cap, window = event.get("live_click"), view["capture"], event["window"]
    _require(_external(click), "live_click_required")
    _require(click.get("bridge_ref") == bridge_identity(window), "bridge_changed_during_preview")
    _require(_matches(click, web_frame_id=cap["web_frame_id"], image_sha256=cap["sha256"],
                      depth_sha256=cap["depth_sha256"]), "different_selected_frame")
    mark = event["selection"]
    if "agent_proposal" in click:
        from .cup_autonomy import check_confirmation
        check_confirmation(click, cap, mark["action"])
    flags = ("fully_visible", "single_empty_light_container", "point_on_object", "clear_support")
    _require(_matches(click, x=mark["x"], y=mark["y"], bbox_xyxy=mark["bbox_xyxy"])
             and all(type(n) is int for n in click["bbox_xyxy"])
             and all((k in click) == (k in mark) and click.get(k) is mark.get(k) for k in flags),
             "live_selection_mismatch")
    shown, when, stamp = click.get("displayed_s"), click.get("clicked_s"), click.get("clicked_ns")
    sample = event["snapshot"]
    _require(_number(shown) and _number(when) and type(stamp) is int
             and cap["dexhand"]["stamp"] <= shown < when == event["operator"]["observed_monotonic_s"]
             <= sample["started_s"] <= sample["sampled_s"] <= event["now"]
             and view["received_ns"] <= stamp <= window["start_ns"] <= sample["observed_unix_ns"]
             and 0 <= event["now"] - cap["dexhand"]["stamp"] <= .25, "invalid_click_window")


def _start(meta, view, event, previous=None):
    """Reconstruct the decision at the original sample, never at replay time."""
    req, op = event["request"], event["operator"]
    action = "place" if previous else "grasp"
    _require(_matches(req, **_session(meta), action=action, hand=meta["hand"])
             and req["call_id"] not in view["calls"] and _id(event["invocation_ref"]),
             "foreign_fixed_invocation")
    _native_request(event)
    _operator(meta, op, [previous["state_ref"]] if previous else [])
    if previous:
        _require(op.get("holding_after_call_id") == previous["call_id"]
                 and op.get("holding_ref") not in (previous["invocation_ref"], previous["state_ref"],
                                                   previous["pixel_review_ref"], op["state_ref"])
                 and event["invocation_ref"] != previous["invocation_ref"],
                 "independent_holding_required")
    window = event["window"]
    if "managed" in window or "managed_window" in meta:
        _require(window.get("managed") is True and meta.get("wire_required") is True
                 and _id(meta.get("managed_window")) and meta["managed_window"] == window.get("exclusion_ref"),
                 "managed_window_changed")
    bridge = review_bridge_start(req, event["snapshot"], window, op, now=event["now"],
                                 clock_id=meta["clock_id"], previous=previous and previous["window"])
    _require(bridge["status"] == "ready", bridge["reason"])
    _check_clock(event, view["received_ns"])
    _require(window["start_ns"] >= view["received_ns"]
             and event["recorded_ns"] - view["received_ns"] <= 250_000_000
             and op["observed_monotonic_s"] >= view["capture"]["dexhand"]["stamp"],
             "state_before_observation")
    if meta.get("live_selection") or "live_click" in event:
        _check_live_click(view, event)
    preview = review_fixed_pixel(view, req, op, event["selection"], now=event["now"])
    _require(preview["status"] == "preview", preview["reason"])
    return preview


def _receipt(event, preview, callback, raw):
    req, selection = event["request"], event["selection"]
    _require(_matches(callback, invocation_ref=event["invocation_ref"],
                      request_sha256=digest(req), event_sha256=digest(event))
             and type(callback.get("completed_ns")) is int
             and callback["completed_ns"] > event["recorded_ns"], "wrong_or_early_callback")
    result = review_dexhand_receipt(preview, callback, raw)
    if result["native_completed"]:
        result.update(hand=req["hand"], action=req["action"], completed_ns=callback["completed_ns"],
                      web_frame_id=preview["web_frame_id"], image_sha256=preview["image_sha256"],
                      state_ref=preview["state_ref"], pixel_review_ref=preview["pixel_review_ref"],
                      window=event["window"], event_sha256=digest(event),
                      selection_sha256=digest(selection), bbox_xyxy=selection["bbox_xyxy"],
                      noun=selection["noun"], pixel=[req["x"], req["y"]])
        if req["action"] == "place":
            result["holding_ref"] = preview["holding_ref"]
    return result


def _completed(result):
    _require(result["native_completed"], result["reason"])
    _require(not (result.get("estimated_object") or result.get("estimated_depth")),
             "unconfirmed_placement")


def _returned(meta, grasp, place, event):
    op = event["operator"]
    _operator(meta, op, [grasp["state_ref"], place["state_ref"]])
    result = review_bridge_return(place, place["window"], event["release"], event["snapshot"],
                                  op, now=event["now"], clock_id=meta["clock_id"])
    _require(result["status"] == "returned", result["reason"])
    _check_clock(event, place["completed_ns"])
    operator_ns = event["recorded_ns"] - round((event["now"] - op["observed_monotonic_s"]) * 1e9)
    _require(place["completed_ns"] < result["end_ns"] <= event["recorded_ns"]
             and operator_ns > place["completed_ns"],
             "release_outside_invocation")
    return dict(result, accepted_ns=event["recorded_ns"], event_sha256=digest(event))


def _context(meta, views, receipts, returned, observation_call_id):
    n = len(views)
    _require(n < 3 and n == len(receipts) and (n < 2 or returned is not None),
             "observation_out_of_order")
    namespace = meta.get("namespace")
    if namespace:
        _require(observation_call_id == f"{namespace}.view{n+1}", "foreign_fixed_observation_call")
    return dict(**_session(meta), observation_call_id=observation_call_id, scene_version=n+1,
                namespace=namespace,
                previous=views[-1] if views else None, after_call_id=receipts[-1]["call_id"] if n else None,
                after_ns=returned["accepted_ns"] if returned else receipts[0]["completed_ns"] if n else None)


def _save(folder, name, data):
    with (folder / name).open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False)


def _load(folder, name):
    return strict_json(_read(folder, name))


class FixedTrial:
    """One writer, one run. All inputs come from the observing host.

    The camera and status sampler must be injected explicitly. An exception
    consumes the stage, preventing implicit retries after partial writes.
    No resume or overwrite. Keep raw stdout even for a rejected callback.
    """
    def __init__(self, folder, *, run_id, task_id, hand, operator, clock_id,
                 camera, snapshot, dex_root, log_path=None, live=False):
        self.meta = dict(run_id=run_id, task_id=task_id, hand=hand, operator=operator,
                         clock_id=clock_id, format="619.fixed.v1")
        _require(type(live) is bool, "invalid_live_selection_mode")
        if live:
            self.meta["live_selection"] = True
        self._attach_parent()
        _session(self.meta)
        self.folder = Path(folder)
        self.folder.mkdir(mode=0o700)
        _save(self.folder, "run.json", self.meta)
        self.camera, self.snapshot = camera, snapshot
        self.root, self.log_path = Path(dex_root), log_path
        self.views, self.receipts = [], []
        self.returned = self.pending = None
        self.stage = "view1"

    def _attach_parent(self):
        """Only FixedTransfer supplies the v2 host scope and submission checks."""

    def _take(self, stage):
        current, self.stage = self.stage, "paused"
        _require(stage == current and current not in ("paused", "done"), "unexpected_fixed_step")

    def observe(self, observation_call_id):
        name = f"view{len(self.views)+1}"
        self._take(name)
        args = _context(self.meta, self.views, self.receipts, self.returned, observation_call_id)
        view = capture_view(self.camera, self.folder / name, **args)
        self.views.append(view)
        self.stage = ("grasp", "place", "done")[len(self.views)-1]
        return deepcopy(view)

    def begin(self, request, operator, selection, *, invocation_ref, native_args,
              live_click=None, snapshot_reader=None):
        """Check the original host arguments (action through frame), never launch them."""
        action = request.get("action")
        self._take(action)
        _require(action in _ACTIONS, "unknown_fixed_action")
        managed = getattr(self, "managed", None)
        window = (managed.begin(request) if managed is not None else
                  begin_bridge(self.root, request, log_path=self.log_path))
        reader = self.snapshot if snapshot_reader is None else snapshot_reader
        sample = managed.snapshot(reader, returning=False) if managed is not None else reader()
        event = deepcopy(dict(request=request, operator=operator, selection=selection, native_args=native_args,
                              invocation_ref=invocation_ref, window=window, snapshot=sample,
                              now=monotonic(), recorded_ns=time_ns()))
        if live_click is not None:
            event["live_click"] = deepcopy(live_click)
        _save(self.folder, action + ".json", event)
        preview = _start(self.meta, self.views[-1], event, self.receipts[0] if self.receipts else None)
        if not 0 <= monotonic() - self.views[-1]["capture"]["dexhand"]["stamp"] <= .25:
            _save(self.folder, action + "-expired.json", dict(reason="expired_during_check"))
            raise ValueError("expired_during_check")
        self.pending = (event, preview)
        self.stage = action + "-reply"
        return dict(_CLOSED, status="recorded", invocation_ref=invocation_ref,
                    preview_sha256=digest(preview), request_sha256=digest(request))

    def reply(self, request, *, invocation_ref, exit_code, stdout, stderr=None):
        """Use the host's actual invocation and unmodified bytes. None exit on timeout."""
        completed_ns = time_ns()
        _require(self.pending is not None, "no_pending_call")
        event, preview = self.pending
        action = event["request"]["action"]
        self._take(action + "-reply")
        with (self.folder / (action + ".stdout")).open("xb") as file:
            file.write(stdout)
        callback = {k: request[k] for k in _SCOPE}
        if stderr is not None:
            with (self.folder / (action + ".stderr")).open("xb") as file:
                file.write(stderr)
            callback["stderr_sha256"] = sha256(stderr).hexdigest()
        callback.update(source="g1config_agent", invocation_ref=invocation_ref, exit_code=exit_code,
                        completed_ns=completed_ns, request_sha256=digest(request),
                        event_sha256=digest(event), preview_sha256=digest(preview),
                        reply_sha256=sha256(stdout).hexdigest())
        _save(self.folder, action + "-exit.json", callback)
        self.pending = None
        result = _receipt(event, preview, callback, stdout)
        _completed(result)
        self.receipts.append(result)
        self.stage = "view2" if action == "grasp" else "handoff"
        return dict(deepcopy(result), **_CLOSED)

    def handoff(self, operator):
        """Called only after the external operator has already returned control."""
        self._take("handoff")
        place = self.receipts[1]
        managed = getattr(self, "managed", None)
        release = (managed.finish(place, place["window"]) if managed is not None else
                   finish_bridge(self.root, place, place["window"], log_path=self.log_path))
        sample = managed.snapshot(self.snapshot, returning=True) if managed is not None else self.snapshot()
        event = dict(operator=operator, release=release, snapshot=sample,
                     now=monotonic(), recorded_ns=time_ns())
        _save(self.folder, "handoff.json", event)
        self.returned = _returned(self.meta, *self.receipts, event)
        self.stage = "view3"
        return deepcopy(self.returned)


def review_fixed_trial(folder, *, review=None, detector=None, include_placement_photo=False):
    """File-only recheck. Keep the first blocker and the last known call."""
    folder = Path(folder)
    views, receipts, returned = [], [], None
    report = dict(_CLOSED, mode="fixed_trial", status="paused", stage="session",
                  control_returned=None, observations=[], receipts=receipts)
    transfer = None
    try:
        _require(folder.is_dir() and not folder.is_symlink(), "invalid_fixed_directory")
        meta = _load(folder, "run.json")
        report.update(**_session(meta), operator=meta["operator"], hand=meta["hand"])
        if meta["format"] == "619.fixed.v2":
            from .fixed_transfer import TransferReview
            transfer = TransferReview(folder, meta, report)
        for n in range(3):
            name = report["stage"] = f"view{n+1}"
            path = folder / name
            _require(path.is_dir() and not path.is_symlink(), "missing_" + name)
            call = _load(path, "capture.json")["observation_call_id"]
            view = prepare_view(path, **_context(meta, views, receipts, returned, call))
            views.append(view)
            description = dict(call_id=call, image_sha256=view["capture"]["sha256"],
                               web_frame_id=view["capture"]["web_frame_id"])
            report["observations"].append(description)
            if transfer:
                transfer.view(view, description)
            if detector is not None:
                # Optional offline veto on the actual RGB. It supplies neither
                # a command point nor a new timestamp or a physical verdict.
                from .field_rack_review import _check_cpu
                data = view["observation"]["data"]
                inventory = detector(view["jpeg"], data)
                _check_cpu(view["jpeg"], data, inventory)
                view["cpu_inventory"] = inventory
                description["cpu_inventory"] = inventory
            if n == 2:
                break
            action = report["stage"] = _ACTIONS[n]
            event = _load(folder, action + ".json")
            report["last_call_id"] = event["request"]["call_id"]
            preview = _start(meta, view, event, receipts[0] if n else None)
            _require(not (folder / (action + "-expired.json")).exists(), "expired_during_check")
            if transfer:
                transfer.submission(n, view, event, preview)
            report["stage"] = action + "-reply"
            callback = _load(folder, action + "-exit.json")
            if "stderr_sha256" in callback:
                _require(sha256(_read(folder, action + ".stderr")).hexdigest() == callback["stderr_sha256"],
                         "different_fixed_stderr")
            result = _receipt(event, preview, callback, _read(folder, action + ".stdout"))
            receipts.append(result)
            if transfer:
                transfer.receipt(n, callback, result)
            _completed(result)
            if n:
                report["stage"] = "handoff"
                release = _load(folder, "handoff.json")
                returned = _returned(meta, *receipts, release)
                if transfer:
                    transfer.check_handback(release)
                report.update(control_returned=True, handoff=returned)
        report["stage"] = "independent_review"
        if transfer:
            transfer.check_review(review)
        outcome = review_fixed_outcome(*views, grasp=receipts[0], place=receipts[1],
                                       returned=returned, review=review)
        report.update(outcome)
        # Optional evidence belongs to the offline reader, outside the durable host
        # envelope. A partial write must never make the real handback depend on it.
        photo = folder / "placement-photo"
        if include_placement_photo and (photo.exists() or photo.is_symlink()):
            report["placement_photo"] = review_placement_photo(
                photo, held=views[1], place=receipts[1], after=views[2], returned=returned)
    except ValueError as exc:
        report.update(reason=str(exc))
    except (OSError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        report.update(reason="invalid_fixed_evidence")
    return transfer.finish() if transfer else report
