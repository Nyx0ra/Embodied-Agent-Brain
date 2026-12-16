"""Optional read-only rehearsal integration for the public 619 TaskRun.

No skill or observation provider is installed here. The owner supplies the next
reply. The unmodified host owns pending calls, retries and effect bookkeeping.
"""
from copy import deepcopy

from sgtp.v6.long_task.host import TaskRun
from sgtp.v6.long_task.policy import decide

from . import v6_cleanup_guard, v6_layout_guard, v6_retrieve_guard, v6_stage_guard, v6_water_resume
from .action_evidence import _id
from .v6_log import GOALS, OLD_TABLE_BUSY, digest, review_snapshot

REVISION = "85e3e602078a6779d785bd8dd86eefca2ec2aeaa"
_GUARDS = {"stage": v6_stage_guard, "retrieve": v6_retrieve_guard, "demo": v6_retrieve_guard,
           "layout": v6_layout_guard, "clear": v6_layout_guard, "drawer": v6_cleanup_guard,
           "discard": v6_cleanup_guard, "box": v6_cleanup_guard}
_SKILLS = {"stage_blue", "retrieve_cup", "tilt_empty", "move_slot", "store_old_cup",
           "discard_white_carton", "move_box"}
_RESULT = "local_evidence_verified"


def provider_request(request):
    """Expose only the offline observation or preview, never the answer key."""
    if request.get("execution_authorized") is not False or request.get("kind") not in (
            "observe", "verify_effect", "skill_preview", "query_call"):
        raise ValueError("not an offline request")
    public = {k: deepcopy(request[k]) for k in (
        "kind", "execution_authorized", "task_id", "call_id", "subgoal_id", "scene_version",
        "after_call", "skill", "target", "parameters", "attempt") if k in request}
    if "fields" in request:
        public["fields"] = [f for f in request["fields"] if f != _RESULT]
    return public


def _task(plan):
    if (plan.get("execution_authorized") is not False or
            plan.get("contract", {}).get("profile") != "d3-619-rehearsal-v1"):
        raise ValueError("only synthetic 619 rehearsals are supported")
    nodes = [(node["key"], tuple(node["skills"])) for node in plan["nodes"]]
    for task in GOALS:
        if nodes == list(GOALS[task].items()):
            return task
    raise ValueError("unsupported rehearsal")


class EvidenceTaskRun(TaskRun):
    """Gate a prospective skill before _queue assigns it a call ID."""

    def __init__(self, plan, task_id, *, placement_policy=None):
        self.task = _task(plan)
        super().__init__(plan, task_id)
        self.state["guard_config"] = {"placement_policy": deepcopy(placement_policy)}
        self.state["guard_checks"] = []

    @classmethod
    def from_native(cls, plan, snapshot, *, placement_policy=None):
        """Adopt only the native pause before water or the verified after-box boundary."""
        task = _task(plan)
        review_snapshot(task, plan, snapshot, run_id="native-handoff")
        state = snapshot["state"]
        if any(k in state for k in ("guard_config", "guard_checks", "water_clarification")):
            raise ValueError("use resume for guarded snapshots")
        if task == "05":
            if (state["done"] != ["shelf", "box"] or state["active"] != "box"
                    or state["observations"] or state["log"][-1]["event"] != "goal_verified"
                    or len(state["actions_verified"]) != 2 or state["scene_version"] != 2):
                raise ValueError("expected an after-box checkpoint")
        elif not (task == "01" and state["terminal"]
                  and state["terminal"].get("reason") == v6_water_resume.MISSING_WATER_REGION):
            raise ValueError("unsupported native handoff")
        run = cls(plan, state["task_id"], placement_policy=placement_policy)
        run.state.update(deepcopy(state))
        return cls.resume(plan, run.snapshot())

    @classmethod
    def resume(cls, plan, record):
        run = super().resume(plan, record)
        state = run.state
        review_snapshot(run.task, plan, record, run_id="resume")
        if "guard_config" not in state or "guard_checks" not in state:
            raise ValueError("expected a guarded snapshot")
        # An effect observation can complete an action, but cannot serve as
        # an ordinary observation for the next skill.
        current = {}
        if state["frame_id"] is not None:
            last = next(e for e in reversed(state["log"]) if e["event"] == "observation")
            origin = next(e["request"] for e in reversed(state["log"])
                          if e["event"] == "request" and e["request"]["call_id"] == last["call_id"])
            if origin["kind"] == "observe":
                current = last["observed"]
        if digest(state["observations"]) != digest(current):
            raise ValueError("unlinked restored observation")
        return run

    def next(self):
        s = self.state
        if not (s["terminal"] or s["pending"] or s["effect"]):
            # The native policy asks for missing fields first. Positive evidence
            # of contents already rules out lifting, even on a partial reply.
            if s["active"] == "box" and s["observations"].get("box_empty") is False:
                return self.stop("箱内仍有物品，保留原箱和已完成进度")
            # A partial desk reply can already disprove a safe return. Do not
            # let a missing native field turn this into another camera retry.
            if self.task == "05" and s["active"] == "stage" and s["observations"]:
                facts = s["observations"]
                blocked = facts.get("center") in ("cable", "occupied") or facts.get("white_unchanged") is False
                native = ("center", "blue_bound", "white_bound", "white_unchanged", "current_id")
                if (v6_stage_guard.box_conflict(s, facts) or facts.get("cable_in_zone") is True
                        or (blocked and any(facts.get(k) is None for k in native))):
                    return self._check_current(v6_stage_guard)
            if self.task == "02" and s["observations"]:
                # The native loop completes already-matched layouts and empty
                # tables without ever queuing a skill. Gate these paths too.
                candidate = decide(self.plan, s["active"], s["observations"], deepcopy(s["memory"]))
                if candidate["kind"] == "verified_goal":
                    blocked = self._check_current(v6_layout_guard)
                    if blocked:
                        return blocked
            if (self.task == "03" and s["active"] == "box" and "box" not in s["done"]
                    and s["after_call"] in s["actions_verified"]
                    and any(e["event"] == "request" and e["request"].get("skill") == "move_box"
                            and e["request"]["call_id"] == s["after_call"] for e in s["log"])):
                if not s["frame_id"] or s["log"][-1]["event"] != "observation":
                    return super()._queue(dict(kind="observe", fields=list(v6_cleanup_guard.fields("box", "return")),
                                               reason="搬箱已核验，回桌停稳后复查原遮挡区与设备"))
                blocked = self._check_current(v6_cleanup_guard, "return")
                if blocked:
                    return blocked
                self._complete("box", "落垫后已回桌，原遮挡区和设备复核通过")
            if self.task == "04" and "borrowed" not in s["memory"]:
                facts = s["observations"]
                cups, ids = facts.get("home_cups"), facts.get("home_ids")
                if cups in (["white"], ["blue"]) and any(
                        row["observed"].get("home_cups") in (["white"], ["blue"])
                        and row["observed"]["home_cups"] != cups
                        for row in s["log"] if row["event"] == "observation"):
                    return self.stop("protected_identity_changed")
                if cups in (["white"], ["blue"]) and not (
                        isinstance(ids, dict) and list(ids) == cups and _id(ids[cups[0]])):
                    return self._queue(dict(kind="observe", fields=["home_cups"],
                                            reason="missing_departure_id"))
            if self.task == "01":
                error = v6_water_resume.continuation_error(s)
                if error:
                    return self.stop(error)
        return super().next()

    def clarify_water(self, region, *, task_id, after_call, frame_id):
        if self.task != "01":
            raise ValueError("not a seating task")
        v6_water_resume.clarify(self, region, task_id=task_id, after_call=after_call, frame_id=frame_id)

    def recheck_old_table(self, *, task_id, after_call, frame_id):
        """Resume only the known busy-table pause. Do not assert the table is free."""
        s = self.state
        if (self.task != "02" or s["active"] != "clear" or s["done"] != ["layout"]
                or s["pending"] or s["effect"] or not _id(frame_id)
                or (task_id, after_call, frame_id) != (s["task_id"], s["after_call"], s["frame_id"])
                or not s["terminal"] or s["terminal"]["kind"] != "paused"
                or s["terminal"]["reason"] != OLD_TABLE_BUSY or s["observations"].get("old_in_use") is not True
                or s["call_seq"] >= s["max_calls"]):
            raise ValueError("not the current busy-table pause")
        review_snapshot("02", self.plan, self.snapshot(), run_id="busy-table")
        request, view = s["log"][-3:-1]
        if (request["event"] != "request" or request["request"]["kind"] != "observe"
                or request["request"]["attempt"] > s["retries"] or view["event"] != "observation"
                or view["frame_id"] != frame_id or digest(view["observed"]) != digest(s["observations"])):
            raise ValueError("no remaining recheck for this observation")
        self.event("old_table_recheck", frame_id=frame_id, after_call=after_call)
        s.update(terminal=None, frame_id=None, observations={})

    def _check_current(self, guard, kind="observe"):
        s = self.state
        if self.task == "05" and s["active"] == "box":
            ok, reason = v6_cleanup_guard.box_preconditions(s["observations"])
        else:
            ok, reason = guard.check(s["active"], kind, s, s["observations"])
        last = next(e["request"] for e in reversed(s["log"]) if e["event"] == "request")
        s["guard_checks"].append(dict(call_id=last["call_id"], kind=kind, verdict=ok,
                                      reason=reason, frame_id=s["frame_id"]))
        if ok is False:
            return self.stop(reason)
        if ok is not True:
            retry = dict(kind="observe", fields=last["fields"], reason=reason)
            # On resuming a pre-upgrade box observation its request may
            # still lack contents_visible. Never reuse the old field set.
            if s["active"] == "box" and kind == "observe":
                return self._queue(retry)
            return super()._queue(retry)
        return None

    def _queue(self, req):
        s = self.state
        goal, kind = s["active"], req["kind"]
        guard = _GUARDS.get(goal)
        if goal == "box" and self.task == "05":
            # Keep 05's own landing and stage semantics. Only the pre-lift
            # visibility and empty-box conditions are shared with cleanup.
            if kind == "observe" and "contents_visible" not in req["fields"]:
                req = dict(req, fields=[*req["fields"], "contents_visible"])
            if kind == "skill_preview" and (blocked := self._check_current(guard)):
                return blocked
            return super()._queue(req)
        if guard is None:
            return super()._queue(req)

        if kind == "skill_preview" and req["skill"] in _SKILLS | {"stage_bowl", "close_drawer"}:
            blocked = self._check_current(guard)
            if blocked:
                return blocked
            if req["skill"] in _SKILLS:
                req = dict(req, expected={**req["expected"], _RESULT: True})
            if req["skill"] == "move_box":
                req["final"] = False  # Only the subsequent desk inspection can complete task 03.
                for field in v6_cleanup_guard.DESK_CHECKS:
                    req["expected"].pop(field)
        elif kind in ("observe", "verify_effect"):
            extra = guard.fields(goal, kind)
            if goal == "retrieve" and kind == "observe" and "small_cups" not in req["fields"]:
                extra = ("home_ids",) if "home_cups" in req["fields"] else ()
            if kind == "verify_effect" and _RESULT not in req["fields"]:
                extra = ()
            req = dict(req, fields=list(dict.fromkeys([*req["fields"], *extra])))
        return super()._queue(req)

    def accept(self, reply):
        if isinstance(reply, dict):
            digest(reply)  # No NaN or infinity in accepted observations.
            if isinstance(reply.get("frame_id"), str) and reply["frame_id"] and not _id(reply["frame_id"]):
                raise ValueError("invalid frame_id")
            if "session" in reply and reply["session"] != "synthetic":
                raise ValueError("synthetic observations only")
        return super().accept(deepcopy(reply))

    def _observation(self, req, reply):
        # Never trust a provider's local verdict. Native validation still
        # rejects foreign/stale frames before any effect is credited.
        if req["kind"] != "verify_effect" or _RESULT not in req["fields"]:
            return super()._observation(req, reply)
        facts = reply.get("facts")
        if not isinstance(facts, dict):
            return super()._observation(req, reply)
        visible = {k: facts[k] for k in req["fields"] if k != _RESULT and k in facts}
        goal = req["subgoal_id"]
        ok, reason = _GUARDS[goal].check(goal, "verify_effect", self.state, visible)
        reply["facts"] = {**visible, _RESULT: ok}
        prior = self.state["frame_seq"]
        super()._observation(req, reply)
        if self.state["frame_seq"] > prior:
            self.state["guard_checks"].append(dict(call_id=req["call_id"], kind="verify_effect",
                                                   verdict=ok, reason=reason, frame_id=reply["frame_id"]))
