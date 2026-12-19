"""Opt-in 04 phone replay. Substitute an original-table recheck *before* dispatch.

This branch can only propose a colour and a slot. It cannot complete retrieval,
certify an identity, grant control, issue a skill or adopt an in-flight search.
"""
import re

from sgtp.v6.long_task.host import TaskRun

from .cup_memory_trial import COLORS, SINGLE, FULL, UNKNOWN, choose, remember
from .v6_log import GOALS, _require, digest


class ManualReturnRun(TaskRun):
    def __init__(self, plan, *, video_sha256):
        _require(isinstance(video_sha256, str) and re.fullmatch("[0-9a-f]{64}", video_sha256),
                 "expected a pinned video")
        _require(plan.get("execution_authorized") is False and plan["contract"].get("search") == "borrowed_cup"
                 and [(n["key"], tuple(n["skills"])) for n in plan["nodes"]] == list(GOALS["04"].items())
                 and not plan["nodes"][0]["depends_on"] and plan["nodes"][1]["depends_on"] == ["retrieve"],
                 "only the offline 04 plan is supported")
        super().__init__(plan, plan["task_id"], skills=[])
        self.state.update(video_sha256=video_sha256, phase="departure", choice=None)
        self.event("manual_return_requested", video_sha256=video_sha256)

    def _queue(self, req):
        s = self.state
        _require(req["kind"] == "observe" and s["active"] == "retrieve" and not s["done"],
                 "manual return is observation only")
        if req["fields"] == ["long_cups"]:
            # Native decide() has derived the roles, but _queue has not
            # allocated a long-table call. Never redirect an issued request.
            initial = remember(s["observations"].get("home_slots"))
            mem = s["memory"]
            _require(s["phase"] == "departure" and initial and mem["borrowed"] == initial["target"]
                     and mem["protected"] == initial["protected"] and mem["searched"] == [],
                     "inconsistent departure")
            mem["fixed"] = initial["fixed"]
            s["phase"] = "home_recheck"
            self.event("manual_return_recheck", departure_frame=s["frame_id"])
            return self._recheck()
        _require(req["fields"] == ["home_cups"] and s["phase"] == "departure", "unexpected query")
        return super()._queue(dict(req, phase="departure", fields=["home_cups", "home_slots"],
                                   video_sha256=s["video_sha256"]))

    def _recheck(self):
        return super()._queue(dict(kind="observe", phase="home_recheck", fields=["home_slots"],
                                   video_sha256=self.state["video_sha256"],
                                   reason="人工补回分支，重新观察原桌两侧杯位"))

    def accept(self, reply):
        raise ValueError("use accept_view with a bound original-table reading")

    def accept_view(self, request, *, session, frame_id, frame_seq, view):
        s = self.state
        _require(s["pending"] and digest(request) == digest(s["pending"]), "foreign or consumed request")
        _require(session == s["video_sha256"] and isinstance(frame_id, str)
                 and re.fullmatch("[0-9a-f]{64}", frame_id) and frame_id not in s["seen"]
                 and type(frame_seq) is int and frame_seq > s["frame_seq"],
                 "foreign session or stale frame")
        _require(view in SINGLE + FULL + (UNKNOWN, "00"), "invalid home reading")
        facts = dict(home_slots=view)
        if view != UNKNOWN and "home_cups" in request["fields"]:
            facts["home_cups"] = [COLORS[c] for c in view if c != "0"]
        binding = {key: request[key] for key in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
        super().accept(dict(binding, session=session, frame_id=frame_id, frame_seq=frame_seq,
                            usable=True, facts=facts))

    def next(self):
        s = self.state
        if s["pending"] or s["terminal"] or s["phase"] == "departure":
            return super().next()
        view = s["observations"].get("home_slots")
        mem = s["memory"]
        if view in SINGLE:
            initial = remember(view)
            if initial["protected"] != mem["protected"] or initial["fixed"] != mem["fixed"]:
                return self.stop("原桌保护杯与出发记录冲突")
        if view not in FULL:
            return self._recheck()
        selection = choose(dict(target=mem["borrowed"], protected=mem["protected"], fixed=mem["fixed"]), view)
        if not selection:
            return self.stop("保护杯位置变化，暂停选杯")
        s["choice"] = selection
        self.event("manual_return_candidate", frame_id=s["frame_id"], choice=selection)
        return self.stop("仅给出选杯建议，实例、空杯和动作条件未核验")

    @classmethod
    def resume(cls, plan, record, *, video_sha256):
        """Rebuild from the recorded home readings; never trust saved roles alone."""
        state = record["state"]
        _require(digest(state) == record["sha256"] and state.get("video_sha256") == video_sha256,
                 "foreign manual session")
        run = cls(plan, video_sha256=video_sha256)
        for event in state["log"]:
            if event["event"] == "observation":
                req = run.next()
                run.accept_view(req, session=event["session"], frame_id=event["frame_id"],
                                frame_seq=event["frame_seq"], view=event["observed"]["home_slots"])
        if state["pending"] or state["terminal"]:
            run.next()
        _require(digest(run.state) == record["sha256"], "inconsistent home replay")
        return run
