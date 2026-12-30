"""Opt in to 619 review at the native host's final pre-approval boundary."""
from functools import lru_cache
from types import SimpleNamespace

from .action_evidence import review_fault
from .topagent_cycle import capture_reviewed_return
from .topagent_handoff import _latest
from .topagent_protection import validate_story_protection
from .topagent_steps import _recorded
from .topagent_story_host import _matches_advice, _same_cup_plan
from .v6_log import digest


def _final_check(host, spec, step, args, record):
    sid = step["id"]
    story, single = host.registry.get("review_story"), host.registry.get("review_step")
    needs_single = spec.name in ("shelve_bowl", "move_slot", "dexhand_grasp")
    if not record or not (story or needs_single and single):
        return "final_observation_and_review_required"
    if spec.meta.get("native_return") and not callable(getattr(host.registry, "accept_return", None)):
        return "native_return_handler_required"
    if story:
        previous = next((e for e in reversed(host.audit) if e.get("stage") == "story_recommendation"
                         and e["event"] == "skill_io" and e["skill"] == "review_story"), {})
        if previous.get("decision") != "review_action":
            return "review_current_story_before_action"
        _, out = host._host_call(story, {}, purpose="final_story_review")
        report = out.get("data") or {}
        if (out["status"] != "ok" or report.get("observation_id") != record["observation_id"]
                or not _matches_advice(report, spec.name, args)):
            return report.get("reason") or "changed_story_before_approval"
        if not previous.get("sources") or any(report["sources"].get(oid) != checksum
                                             for oid, checksum in previous["sources"].items()):
            return "changed_evidence_before_approval"
        conflict = validate_story_protection(report, host.state)
        if conflict:
            return conflict
    if needs_single:
        prior = _recorded(host, sid, "step_review")
        expected = "review_with_operator" if spec.name == "shelve_bowl" else "review_plan"
        if (not single or prior.get("proposal", {}).get("decision") != expected
                or prior.get("version") != host.state["plan_version"]
                or prior.get("args_sha256") != digest(args)):
            return "review_step_before_action"
        _, out = host._host_call(single, {"action_step": sid}, purpose="final_step_review")
        proposal = out.get("data") or {}
        fresh = _recorded(host, sid, "step_review")
        if (out["status"] != "ok" or proposal.get("decision") != expected
                or fresh.get("observation") != record["observation_id"]
                or fresh.get("call_id") != out["call_id"]):
            return "fresh_step_review_required"
        for key in ("instance_id", "table_instance_id", "src", "dst", "place", "goal_sha256"):
            if prior["proposal"].get(key) != proposal.get(key):
                return "changed_step_identity_or_goal"
        if story and not _same_cup_plan(host, SimpleNamespace(skill=spec.name, step_id=sid), report):
            return "inconsistent_slot_review"
        if story and spec.name == "shelve_bowl":
            pair = host.registry.review_shelf_pair(sid, args)
            if pair["status"] != "preview_only":
                return pair["reason"]
    return None


class _ReviewBoundary:
    def _stale_preflight(self, call):
        stale = super()._stale_preflight(call)
        if stale or "story_restart_seq" not in self.state:
            return stale
        last = _latest(self.state["observations"])
        if not last or last["seq"] <= self.state["story_restart_seq"]:
            return "observe_after_restart"
        return None

    def _can_finish(self):
        if not super()._can_finish():
            return False
        if not self.registry.get("review_story"):
            return True
        # A query returning ok only means the query ran. Keep discovery and
        # planning available until the entire story has been checked.
        latest = _latest(self.state["observations"])
        last = next((e for e in reversed(self.audit) if e["event"] == "skill_io"
                     and e["skill"] == "review_story" and e.get("stage") == "story_recommendation"), {})
        return bool(latest and last.get("decision") == "complete"
                    and latest["scene_version"] == self.state["scene_version"]
                    and last.get("observation_id") == latest["observation_id"]
                    and last.get("confirmed") == list(self.state["verified_actions"]))

    def _tool_finish(self, args):
        story = self.registry.get("review_story")
        if story and args["outcome"] == "success":
            if not self._can_finish():
                return dict(status="refused", error="current_story_completion_required")
            _, out = self._host_call(story, {}, purpose="final_story_completion")
            report = out.get("data") or {}
            if (out["status"] != "ok" or report.get("decision") != "complete"
                    or report.get("confirmed") != list(self.state["verified_actions"])):
                return dict(status="refused", error="story_evidence_no_longer_complete")
        return super()._tool_finish(args)

    def _preflight(self, spec, step, args, retry=None, *, continued=False):
        record, blocked = super()._preflight(spec, step, args, retry, continued=continued)
        if blocked is not None:
            return record, blocked
        try:
            problem = _final_check(self, spec, step, args, record)
        except (LookupError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
            return None, self._blocked(step, "final_review_failed", **review_fault(exc))
        if problem:
            return None, self._blocked(step, problem)
        return record, None

    def deliver(self, reply):
        with capture_reviewed_return(self, reply):
            return super().deliver(reply)


@lru_cache(maxsize=1)
def reviewed_session_class():
    """Return a compatible class for both new sessions and native checkpoint restore."""
    from agent_v1.orchestrator import AgentSession

    if not hasattr(AgentSession, "_preflight"):
        return AgentSession

    class ReviewedSession(_ReviewBoundary, AgentSession):
        pass

    return ReviewedSession


def start_reviewed(instruction, *, registry, client, scene_version, **options):
    """Keep the host's own gates, operators, receipts, recovery and plan lifecycle."""
    return reviewed_session_class()(instruction, client=client, registry=registry, integration=True,
                                    scene_version=scene_version, **options)
