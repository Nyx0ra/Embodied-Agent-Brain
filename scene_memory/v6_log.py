"""Read-only adapter for d3-619-rehearsal-v1. Every call starts a fresh replay."""
from copy import deepcopy
from hashlib import sha256
import json

from .action_evidence import _id

MISSING_WATER_REGION = "摆水位置未确认，需澄清或补充独立的位置绑定"
OLD_TABLE_BUSY = "旧桌仍有人使用，等待"

GOALS = {
    "01": {"seats": ("place_seat",), "water": ("place_water",)},
    "02": {"layout": ("move_slot",), "clear": ("store_old_cup",)},
    "03": {"drawer": ("open_drawer", "put_bowl", "close_drawer"),
           "discard": ("discard_white_carton",), "box": ("move_box",)},
    "04": {"retrieve": ("retrieve_cup",), "demo": ("stage_bowl", "tilt_empty")},
    "05": {"shelf": ("shelve_bowl",), "box": ("move_box",), "stage": ("stage_blue",)},
}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _matches(row, **fields):
    return isinstance(row, dict) and all(
        k in row and type(row[k]) is type(v) and row[k] == v for k, v in fields.items())


def _names(items):
    return isinstance(items, list) and all(_id(k) for k in items) and len(items) == len(set(items))


def _water_pause(facts, chair_count):
    """Count only chair moves from this run. Existing seats are observations."""
    return (type(chair_count) is int and 0 <= chair_count <= 3
            and (_matches(facts, seated=3, last_blocks_water=False)
                 or (chair_count <= 2 and _matches(facts, seated=2, last_blocks_water=True)))
            and _matches(facts, aisle_clear=True, center_clear=True, faces_screen=True, water_available=True)
            and type(facts.get("free_chair")) is bool
            and type(facts.get("waters")) is int and 0 <= facts["waters"] < 3
            and not (isinstance(facts.get("water_region"), str) and facts["water_region"].strip()))


class _Trace:
    """Validate one ordered journal. Host assertions are never observations."""

    def __init__(self, task, task_id):
        self.task, self.task_id = task, task_id
        self.version, self.seq = 0, -1
        self.frames, self.calls, self.events = [], {}, []
        self.done, self.verified, self.previews = [], [], []
        self.after = self.pending = self.terminal = None
        self.current_frame = None
        self.request = self.action = None
        self.phase = "ready"
        self.attempts = {}
        self.effect = self.decision = None
        self.bindings = {}
        self.clarification = None

    def remember(self, goal, facts):
        # Compare a stored role *against* its initiating observation. Never
        # substitute a host memory value for an absent observation.
        if goal == "shelf" and facts.get("white_bound") is True and _id(facts.get("original_id")):
            self.bindings.setdefault("protected_id", facts["original_id"])
        if goal == "retrieve" and facts.get("home_cups") in (["white"], ["blue"]):
            color = facts["home_cups"][0]
            self.bindings.setdefault("protected", color)
            self.bindings.setdefault("borrowed", "blue" if color == "white" else "white")
        if goal == "layout" and facts.get("same_viewpoint") is True and facts.get("distinct_tables") is True:
            slots = facts.get("reference_slots")
            if slots in (["blue", None, "white"], ["white", None, "blue"]):
                self.bindings.setdefault("reference", slots)

    def check_memory(self, memory):
        _require(isinstance(memory, dict) and all(
            k in self.bindings and self.bindings[k] == memory[k]
            for k in ("protected_id", "reference", "borrowed", "protected") if k in memory
        ), "stored identity or reference contradicts observation history")

    def add(self, row, index):
        event, goal = row["event"], row["subgoal"]
        _require(_id(goal) and goal in GOALS[self.task], "wrong task or goal")
        version = self.version + (event == "invalidate")
        _require(_matches(row, scene_version=version), "wrong scene revision")
        base = dict(event=event, subgoal=goal, scene_version=version)
        scope = dict(subgoal_id=goal, scene_version=version, task_id=self.task_id)
        if self.phase not in ("ready", "failed", "terminal"):
            _require(goal == self.request["subgoal_id"], "goal changed during call")
        if event == "request":
            self.check_memory(row.get("task_memory", {}))
            req = row["request"]
            kind, call = req["kind"], req["call_id"]
            _require(_matches(req, **scope, execution_authorized=False, after_call=self.after)
                     and call == f"{self.task_id}.{len(self.calls)+1:03d}", "invalid call scope or sequence")
            if kind == "skill_preview":
                _require(self.phase == "ready" and self.current_frame and req["skill"] in GOALS[self.task][goal]
                         and row.get("input_frame", self.current_frame) == self.current_frame
                         and _id(req["target"]) and isinstance(req["parameters"], dict), "invalid preview")
                self.previews.append(dict(skill=req["skill"], target=req["target"], params=req["parameters"]))
                self.action = req
                self.pending, self.phase = call, "reply"
                keys = ("skill", "target", "parameters")
            else:
                _require((kind == "observe" and self.phase == "ready") or
                         (kind == "verify_effect" and self.phase == "effect"), "unexpected view request")
                _require(_names(req["fields"]) and req["fields"] and type(req["attempt"]) is int
                         and req["attempt"] in (1, 2), "invalid fields or attempt")
                key = digest([goal, version, kind, req["fields"]])
                self.attempts[key] = self.attempts.get(key, 0) + 1
                _require(req["attempt"] == self.attempts[key], "inconsistent view attempt")
                self.phase = "view"
                keys = ("fields", "attempt")
            details = {k: req[k] for k in keys}
            self.calls[call] = dict(request_row=index, kind=kind, scene_version=version,
                                    after_call=self.after, subgoal=goal, **details)
            self.request = req
            base["request"] = dict(scope, kind=kind, call_id=call, after_call=self.after,
                                   execution_authorized=False, **details)
        elif event == "reject_foreign_reply":
            _require(self.phase in ("view", "reply", "query") and row["pending_call"] == self.request["call_id"],
                     "no matching pending request")
            self.calls[row["pending_call"]].setdefault("foreign_rows", []).append(index)
            return
        elif event == "controller_reply":
            reply = row["reply"]
            _require(self.phase in ("reply", "query") and _matches(reply, **scope, call_id=self.pending),
                     "unmatched action reply")
            self.terminal = None
            self.calls[self.pending].setdefault("reply_rows", []).append(index)
            # Partial receipts leave the original call unresolved. Keep the
            # missing fields absent, as in the native host's journal.
            base["reply"] = {k: reply[k] for k in (*scope, "call_id", "status", "returned", "stopped")
                             if k in reply}
            if reply.get("status") in ("completed", "failed") and _matches(reply, stopped=True, returned=True):
                self.phase = "invalidate"
                self.calls[self.pending]["controller_status"] = reply["status"]
            else:
                self.phase = "unresolved"
        elif event == "control_unresolved":
            _require(self.phase == "unresolved" and row["call_id"] == self.pending, "wrong unresolved call")
            self.terminal, self.phase = "query_call", "query"
            return
        elif event == "invalidate":
            _require(self.phase == "invalidate" and row["invalidate_all_current"] is True
                     and _names(row["keys"]), "invalid fact invalidation")
            self.version, self.after, self.phase = version, self.pending, "effect"
            self.current_frame = None
            if self.calls[self.pending]["controller_status"] == "failed":
                self.phase, self.pending = "failed", None
            else:
                self.effect = self.action
            base.update(keys=row["keys"], invalidate_all_current=True)
        elif event in ("observation", "observation_rejected"):
            _require(self.phase == "view", "unexpected observation")
            call = self.request["call_id"]
            self.calls[call]["reply_row"] = index
            effect = self.request["kind"] == "verify_effect"
            if event == "observation_rejected":
                reply = row["reply"]
                _require(_matches(reply, task_id=self.task_id, subgoal_id=goal, call_id=call),
                         "unmatched rejected view")
                self.calls[call]["rejected"] = True
                self.current_frame = None
                self.phase = "effect" if effect else "ready"
            else:
                _require(_matches(row, call_id=call, after_call=self.after, session="synthetic")
                         and _id(row["frame_id"]) and row["frame_id"] not in self.frames
                         and type(row["frame_seq"]) is int and row["frame_seq"] > self.seq,
                         "unlinked, stale or duplicate view")
                facts = row["observed"]
                _require(isinstance(facts, dict) and facts.keys() <= set(self.request["fields"]),
                         "unsolicited facts")
                if not effect:
                    self.remember(goal, facts)
                self.seq = row["frame_seq"]
                self.frames.append(row["frame_id"])
                self.current_frame = row["frame_id"]
                self.calls[call].update(frame_id=row["frame_id"], frame_seq=self.seq)
                base.update({k: row[k] for k in ("call_id", "after_call", "session", "frame_id",
                                                 "frame_seq", "observed")})
                self.phase = "verification" if effect else "ready"
        elif event == "verification":
            _require(self.phase == "verification" and _matches(row, action_id=self.pending,
                     evidence_id=self.request["call_id"], frame_id=self.frames[-1]), "unlinked verdict")
            verdict = row["verdict"]
            _require(verdict in ("passed", "failed", "unknown"), "invalid host verdict")
            self.calls[self.request["call_id"]]["host_verdict"] = verdict
            if verdict == "passed":
                self.verified.append(self.pending)
                self.pending = None
                self.effect = None
            self.phase = {"passed": "ready", "failed": "failed", "unknown": "effect"}[verdict]
            return
        elif event == "old_table_recheck":
            _require(self.task == "02" and goal == "clear" and self.terminal == "paused"
                     and self.decision.get("reason") == OLD_TABLE_BUSY and self.done == ["layout"]
                     and self.pending is None and self.current_frame and self.request["attempt"] == 1
                     and self.events[-1].get("observed", {}).get("old_in_use") is True
                     and _matches(row, frame_id=self.current_frame, after_call=self.after),
                     "unmatched old table recheck")
            self.current_frame = self.terminal = self.decision = None
            self.phase = "ready"
            return
        elif event == "water_clarified":
            _require(self.task == "01" and goal == "seats" and self.terminal == "paused"
                     and self.decision.get("reason") == MISSING_WATER_REGION
                     and self.version == len(self.verified) and not self.done
                     and self.request["kind"] == "observe"
                     and _water_pause(self.events[-1].get("observed"), self.version)
                     and all(self.calls[call].get("skill") == "place_seat" for call in self.verified)
                     and self.clarification is None and self.pending is None and self.current_frame
                     and _id(row.get("region"))
                     and _matches(row, frame_id=self.current_frame, after_call=self.after),
                     "unmatched clarification")
            self.clarification = {k: row[k] for k in ("region", "frame_id", "after_call")}
            self.current_frame = self.terminal = self.decision = None
            self.phase = "ready"
            return
        elif event == "goal_verified":
            _require(self.phase == "ready" and self.current_frame and row["frame_id"] == self.current_frame
                     and row["goal"] == goal and goal not in self.done, "invalid goal claim")
            self.done.append(goal)
            return
        elif event in ("paused", "simulation_complete"):
            _require(self.phase in ("ready", "failed", "effect") and
                     _matches(row["decision"], kind=event, task_id=self.task_id,
                              execution_authorized=False, completed=self.done), "invalid terminal claim")
            if event == "simulation_complete":
                _require(self.phase == "ready" and set(self.done) == set(GOALS[self.task]),
                         "unfinished goals")
            self.terminal, self.phase = event, "terminal"
            self.decision = row["decision"]
            return
        else:
            raise ValueError("unknown log event")
        self.events.append(base)

    def check_snapshot(self, state):
        self.check_memory(state.get("memory", {}))
        _require(state.get("water_clarification") == self.clarification, "wrong water clarification")
        _require(_matches(state, task_id=self.task_id, session="synthetic" if self.frames else None,
                 scene_version=self.version,
                 frame_seq=self.seq, call_seq=len(self.calls), done=self.done, actions_verified=self.verified,
                 after_call=self.after, seen=self.frames, frame_id=self.current_frame),
                 "journal and snapshot disagree")
        expected = self.request if self.phase in ("view", "reply", "query") else None
        _require(digest(state["pending"]) == digest(expected), "pending request mismatch")
        _require(digest(state["gaps"]) == digest(self.attempts) and _matches(state, retries=1),
                 "observation budget mismatch")
        _require(digest(state["effect"]) == digest(self.effect) and state["terminal"] == self.decision,
                 "effect or terminal mismatch")

    def result(self, run_id):
        if self.task == "05":
            from .v6_desk import review
            checks = review(self.events)
        elif self.task == "04":
            from .v6_cup import review
            checks = review(self.events)
        else:
            from .v6_chains import review
            checks = review(self.task, self.events)
        if self.phase == "unresolved" or self.terminal == "query_call":
            checks.append(dict(code="control_return", status="unknown", call_id=self.pending,
                               detail="原调用终态、停稳或控制交还缺证，保留原调用号。"))
        for call, info in self.calls.items():
            if info.get("controller_status") == "failed":
                checks.append(dict(code="controller_failure", status="conflict", call_id=call,
                                   detail="动作回执明确失败，原场景事实失效。"))
            if info.get("rejected"):
                checks.append(dict(code="view_excluded", status="supported", call_id=call,
                                   detail="拒收的观察已隔离，未用于核验。"))
        for check in checks:
            _require(check["status"] in ("supported", "conflict", "unknown")
                     and check["call_id"] in self.calls, "unscoped evidence finding")
        return dict(task=self.task, task_id=self.task_id, run_id=run_id, session="synthetic",
                    synthetic=True, real_dispatch_authorized=False, physical_result_verified=False,
                    scene_version=self.version, phase=self.phase, pending_call_id=self.pending,
                    pending_request_id=self.request["call_id"] if self.phase in ("view", "reply", "query") else None,
                    host_outcome=self.terminal, host_done=self.done, host_verified_calls=self.verified,
                    calls=self.calls, checks=checks)


def _parse(task, task_id, rows):
    _require(_id(task) and task in GOALS and _id(task_id) and isinstance(rows, list), "invalid replay")
    digest(rows)  # Reject non-finite values even in fields not consumed by a task.
    trace = _Trace(task, task_id)
    for index, row in enumerate(deepcopy(rows), 1):
        try:
            trace.add(row, index)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"invalid V6 log row {index}: {exc}") from exc
    return trace


def review_prefix(task, task_id, rows, *, run_id):
    """Pass only the already received state.log prefix, never a future snapshot."""
    _require(_id(run_id), "missing replay identity")
    return _parse(task, task_id, rows).result(run_id)


def _from_state(task, plan, state):
    _require(_id(task) and task in GOALS and _matches(plan, execution_authorized=False)
             and plan["contract"]["profile"] == "d3-619-rehearsal-v1"
             and [(n["key"], tuple(n["skills"])) for n in plan["nodes"]] == list(GOALS[task].items()),
             "unexpected rehearsal plan")
    _require(state["plan_hash"] == digest(plan), "wrong plan fingerprint")
    trace = _parse(task, plan["task_id"], state["log"])
    trace.check_snapshot(state)
    return trace


def review_snapshot(task, plan, snapshot, *, run_id):
    """Read a synthetic TaskRun.snapshot() without restoring or invoking the scheduler."""
    _require(_id(run_id), "missing replay identity")
    try:
        state = snapshot["state"]
        _require(snapshot["sha256"] == digest(state), "snapshot fingerprint mismatch")
        return _from_state(task, plan, state).result(run_id)
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("incomplete V6 snapshot") from exc


def review_record(task, plan, record, *, run_id, checkpoint=None):
    """Validate a complete simulated host export, including any after-box checkpoint."""
    _require(_id(run_id), "missing replay identity")
    try:
        _require(_matches(record, simulated=True, real_calls=0), "not a synthetic record")
        state = record["state"]
        trace = _from_state(task, plan, state)
        _require(trace.terminal and record["outcome"] == trace.terminal
                 and _matches(record["next"], task_id=trace.task_id, kind=trace.terminal,
                              execution_authorized=False)
                 and record["completed"] == trace.done
                 and digest(record["action_previews"]) == digest(trace.previews)
                 and _matches(record, verified_previews=len(trace.verified)), "inconsistent host summary")
        if trace.terminal == "query_call":
            _require(_matches(record["next"], call_id=trace.pending, scene_version=trace.version,
                              subgoal_id=trace.action["subgoal_id"]), "query changed original call")
        else:
            _require(record["next"] == state["log"][-1]["decision"], "terminal decision mismatch")
        saved = record["after_box_checkpoint"]
        if saved is not None or checkpoint is not None:
            snap = checkpoint["state"]
            _require(saved == checkpoint["sha256"] == digest(snap) and snap["plan_hash"] == digest(plan)
                     and digest(snap["log"]) == digest(state["log"][:len(snap["log"])]), "checkpoint mismatch")
            prior = _parse(task, trace.task_id, snap["log"])
            prior.check_snapshot(snap)
            _require(prior.phase == "ready" and prior.done and prior.done[-1] == "box", "not after box")
        return dict(trace.result(run_id), checkpoint_rows=len(snap["log"]) if checkpoint else None)
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("incomplete V6 record") from exc
