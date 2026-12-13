"""Bounded open bowl search. The host supplies a restricted inventory and original receipts.

No command sender. An anchor is a place to inspect, never a verified support or a
bowl identity. Native state reads and the V5 proposal inventory share one journal.
"""
from collections import Counter
from hashlib import sha256
import json
import re

from primitive_vla.contracts import Domain, Record

from .brain_skills import _task_journal
from .nav_handoff_adapter import _named, _number, _object, verified_blob
from .open_anchors import parent_review_ids, review_anchors
from .open_arrival import assess_arrival
from .table_search import OPEN_SOURCE as SOURCE, _encode, _require, _unused_field_call

_OPEN = re.compile(r"(?:(?:请)?(?:帮我|给我)?(?:找找|寻找|找(?:到|一下)?)(?:一[个只])?碗"
                   r"|(?:please )?(?:find|look for) (?:me )?(?:the |a )?bowl)[。.!！]?")
_CALL = ("session_id", "hypothesis_id", "v4_session", "command_id", "request_id")


def _receipt(data):
    # V4 hashes observation JSON in source field order. Keep that order on disk.
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def _assess(scope, evidence):
    """Allow incomplete independent observations, not an uncorrelated or unfinished command."""
    report = assess_arrival(scope, evidence)
    dispatch, task, sent, terminal = (_object(evidence.get(k)) for k in ("dispatch", "task", "sent", "terminal"))
    _require(dispatch.get("command_id") == scope["command_id"] and _number(dispatch.get("action_finished_at"))
             and dispatch["action_finished_at"] > 0 and _object(task.get("data")).get("target_element_id") == scope["anchor_id"]
             and all(r.get("request_id") == scope["request_id"] for r in (task, sent, terminal))
             and all(r.get("command_id") == scope["command_id"] and r.get("scene_sha256") == scope["scene_sha256"]
                     for r in (sent, terminal)), "incomplete open arrival receipt")
    return report


class OpenBowlSearch:
    """One immutable host inventory. A visit consumes budget even if observation never starts."""

    def __init__(self, host, *, scene_sha256, anchors, parts=()):
        scene = host.scene
        map_version = host.config["map_version"]
        _require(_named(map_version) and _named(scene_sha256) and re.fullmatch("[0-9a-f]{64}", scene_sha256),
                 "missing open search map or V4 scene identity")
        self.host, self.agent, self.memory, self.scene = host, host.agent, host.memory, scene
        self._reviews = _encode(review_anchors(scene, anchors, parts=parts))
        self._binding = dict(scene_digest=scene.digest, scene_sha256=scene_sha256,
                             graph_hash=sha256(scene.nodes).hexdigest(), coordinate_frame=scene.coordinate_frame,
                             map_version=map_version, max_visits=min(5, host.config["max_visits"]),
                             inventory_sha256=sha256(self._reviews).hexdigest(),
                             parts_sha256=sha256(_encode(parts)).hexdigest())
        if host.surfaces.enabled:
            self._binding["surface_priority"] = host.config["surface_priority"]

    @staticmethod
    def matches(goal):
        return isinstance(goal, str) and bool(_OPEN.fullmatch(" ".join(goal.casefold().split())))

    def reviews(self):
        return json.loads(self._reviews)

    def _write(self, session, event, payload, raw):
        ref = self.memory.put_resource(raw, "application/json", event)
        return self.memory.write(Record(session.id, session.task_id, SOURCE, Domain.STATE,
                                        event, "recorded", payload, (ref,)))

    def _history(self, session):
        _require(self.agent.sessions.get(session.id) is session and self.matches(session.goal), "foreign open task")
        rows = _task_journal(self.memory, session.id, session.task_id)
        goal, = [r.payload["goal"] for r in rows if r.event_type == "task_created" and r.source == "planning"]
        _require(goal == session.goal, "task goal changed")
        records = [r for r in rows if r.source == SOURCE and r.domain == Domain.STATE]
        identity = dict(self._binding, goal=goal, robot_id=session.robot_id)
        if not records:
            records = [self._write(session, "open_bound", identity, self._reviews)]
        binding, = [r for r in records if r.event_type == "open_bound"]
        _require(binding.payload == identity and len(binding.resource_refs) == 1
                 and binding.resource_refs[0].uri == "blob:" + identity["inventory_sha256"],
                 "open search binding changed")
        _require(all(len(r.resource_refs) == 1 and verified_blob(self.memory, r.resource_refs[0]) for r in records),
                 "open search evidence missing or changed")
        # Do not infer order from filesystem timestamps. Each visit has a single
        # arrival and at most one final surface report or unresolved closure.
        visits = sorted((r for r in records if r.event_type == "open_visit"), key=lambda r: r.payload["number"])
        by_visit = {v.id: {} for v in visits}
        for row in records:
            if row.event_type in ("open_arrival", "open_resolution"):
                _require(row.payload.get("visit_id") in by_visit, "missing open visit")
                history = by_visit[row.payload["visit_id"]]
                _require(row.event_type not in history, "duplicate open visit evidence")
                history[row.event_type] = row
        for index, visit in enumerate(visits, 1):
            events = by_visit[visit.id]
            _require(visit.resource_refs[0].uri == "blob:" + sha256(_encode(visit.payload["scope"])).hexdigest()
                     and visit.payload["number"] == index and (index == len(visits) or "open_resolution" in events)
                     and ("open_resolution" not in events or "open_arrival" in events), "invalid open visit history")
        return binding, visits, by_visit

    def progress(self, session):
        binding, visits, history = self._history(session)
        reviews = self.reviews()
        tried = {v.payload["scope"]["anchor_id"] for v in visits}
        plan = None
        if self.host.surfaces.enabled:
            plan, tier, pool = self.host.surfaces.open_pool(reviews, tried)
        else:
            pool = [r for r in reviews if r["eligible"] and r["anchor_id"] not in tried]
        remaining = self._binding["max_visits"] - len(visits)
        last = visits[-1] if visits else None
        events = history[last.id] if last else {}
        arrival, resolution = events.get("open_arrival"), events.get("open_resolution")
        report = arrival.payload["report"] if arrival else None
        verdict = resolution.payload["verdict"] if resolution else None
        pending = [last.id] if last and not resolution else []
        if pending:
            if not report:
                status, action = "awaiting_arrival", "await_original_receipt"
            elif report["status"] == "uncertain":
                status, action = "arrival_unresolved", "reconcile_arrival"
            elif self.host._invalidated(last):
                status, action = "arrival_superseded", "reconcile_arrival"
            else:
                status, action = "awaiting_surface", "request_surface_observation"
        elif verdict == "present":
            status, action = "found_at_visit", "report_historical_sighting"
        elif remaining and pool:
            status, action = "observation_required", "propose_anchor"
        else:
            status, action = "unresolved", "budget_exhausted" if not remaining else "request_scene_review"
        eligible = [r["anchor_id"] for r in pool] if action == "propose_anchor" else []
        # Keep the planner context bounded. V5 receives the full list via proposal_inputs().
        preview = [{k: r[k] for k in ("anchor_id", "label", "top_z_m", "is_complete_object")}
                   for r in pool[:16]] if eligible else []
        clues = parent_review_ids(self.scene, reviews)
        if plan is not None:
            linked = {i for group in plan["part_links"] for i in group["part_ids"]}
            clues = list(dict.fromkeys(clues + [r["anchor_id"] for r in reviews if r["anchor_id"] in linked]))
        recovery = None
        if action == "reconcile_arrival":
            recovery = dict(request_id=last.payload["scope"]["request_id"],
                            requires=["independent_stop", "control_release", "operator_review"],
                            may_close_as="unknown", retry_authorized=False)
        progress = dict(search_scope="open", search_status=status, grounding="needs_observation", target_label="bowl",
                    scene_digest=binding.payload["scene_digest"], map_version=binding.payload["map_version"],
                    binding_record_id=binding.id, inventory_resource_id=binding.resource_refs[0].id,
                    candidate_count=len(reviews), eligible_ids=eligible, candidates=preview,
                    candidates_truncated=len(eligible) > len(preview),
                    parent_review_only=dict(part_ids=clues[:16], count=len(clues), visit_allowed=False),
                    withheld=dict(Counter("observation_only" if r.get("observation_only") else r["reason"]
                                          for r in reviews if not r["eligible"])),
                    visits_remaining=remaining, pending=pending, latest_arrival=report, recovery=recovery,
                    arrival_record_id=arrival.id if arrival else None,
                    last_request_id=last.payload["scope"]["request_id"] if last else None,
                    last_anchor_id=last.payload["scope"]["anchor_id"] if last else None,
                    outcomes=[dict(anchor_id=v.payload["scope"]["anchor_id"], visit_id=v.id,
                                   verdict=history[v.id]["open_resolution"].payload["verdict"])
                              for v in visits if "open_resolution" in history[v.id]],
                    next_observation=dict(action=action, reason=report["reason"] if status == "arrival_unresolved" else status),
                    latest_review=None, station_still_current=status == "awaiting_surface", allows_3d_object_binding=False,
                    allows_motion=False)
        if plan is not None:
            plan["active_tier"] = tier if eligible else None
            progress["surface_plan"] = plan
            if action == "request_scene_review" and plan["review_only_ids"]:
                progress["next_observation"] = dict(action="request_surface_review",
                                                    reason="no_verified_surface",
                                                    anchor_id=plan["review_only_ids"][0])
        return progress

    def proposal_inputs(self, session):
        """V5 takes the eligible IDs and these descriptions instead of unreviewed captions."""
        progress = self.progress(session)
        allowed = set(progress["eligible_ids"])
        return {r["anchor_id"]: r["description"] for r in self.reviews() if r["anchor_id"] in allowed}

    def v5_inputs(self, session, *, route, source, inventory, map_version):
        """Pair the policy descriptions with a narrowing wrapper for V5's restricted inventory.

        source is the original V4 scene, before the V5 open-route relabels.
        The caller supplies the already restricted callback, never all graph nodes.
        """
        from .v5_table_search import _same_scene

        _same_scene(self.scene, source)
        encoded = json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        _require(sha256(encoded.encode()).hexdigest() == self._binding["scene_sha256"]
                 and map_version == self._binding["map_version"] and callable(inventory)
                 and route["route"] == "bowl_open" and route["target"] == "bowl"
                 and route["original_instruction"] == session.goal and route["scene_identity"] == source["hashes"],
                 "foreign open V5 route")
        descriptions = self.proposal_inputs(session)
        _require(descriptions, "open proposals blocked by task state")
        frozen = tuple(descriptions.items())
        identity = _encode([source["hashes"], source["overlay"]])
        original = {r["anchor_id"]: (r["label"], r["region"]) for r in self.reviews()}
        assigned = {}
        for row in source["overlay"]["object_region_index"]:
            key = row["object_id"]
            _require(type(key) is int and key not in assigned, "ambiguous V5 region")
            assigned[key] = row["region_id"] if row["status"] == "assigned" else None

        def restricted(data, search):
            _require(_encode([data["hashes"], data["overlay"]]) == identity
                     and tuple(descriptions.items()) == frozen == tuple(self.proposal_inputs(session).items()),
                     "stale V5 search inputs")
            regions, anchors, mentions = inventory(data, search)
            anchors = tuple(anchors)
            _require(len(anchors) == len(original) == len({a.id for a in anchors})
                     and all(type(a.id) is int and original.get(a.id) == (a.label, a.region)
                             and regions.get(a.id) == assigned.get(a.id) == a.region for a in anchors),
                     "V5 restricted inventory changed")
            by_id = {a.id: a for a in anchors}
            return regions, tuple(by_id[k] for k, _ in frozen), mentions

        return descriptions, restricted

    def begin_visit(self, session, scope, *, stopped_history=None):
        """Reserve an existing host attempt. Import of a withheld anchor is limited to stopped history."""
        progress = self.progress(session)
        _require(isinstance(scope, dict), "missing open visit scope")
        key = scope.get("anchor_id")
        _require(type(key) is int and all(_named(scope.get(k)) for k in _CALL)
                 and scope.get("robot_id", session.robot_id) == session.robot_id
                 and all(scope.get(k) == self._binding[k] for k in
                         ("scene_sha256", "coordinate_frame", "map_version", "graph_hash"))
                 and any(r["anchor_id"] == key and r["region"] == scope.get("region") for r in self.reviews()),
                 "foreign open visit")
        importing = stopped_history is not None
        control = None
        if importing:
            _require(not progress["pending"] and progress["visits_remaining"] > 0
                     and progress["search_status"] != "found_at_visit"
                     and _assess(scope, stopped_history)["status"] == "uncertain",
                     "only unresolved history can be imported")
        else:
            _require(key in progress["eligible_ids"], "no eligible open visit")
            control = self.host.control_session(session.robot_id) if self.host.control_session else None
            _require(_named(control), "open visit requires a control session")
        _unused_field_call(self.memory, session.robot_id, scope["request_id"], scope)
        number = self._binding["max_visits"] - progress["visits_remaining"] + 1
        payload = dict(number=number, scope=scope, imported=importing, robot_id=session.robot_id,
                       host_epoch=self.agent.household_epoch, control_session=control)
        visit = self._write(session, "open_visit", payload, _encode(scope))
        if importing:
            self.record_arrival(session, visit.id, stopped_history)
        return visit.id

    def _pending(self, session, visit_id, event, evidence):
        _, visits, history = self._history(session)
        visit, = [v for v in visits if v.id == visit_id]
        previous = history[visit_id].get(event)
        if previous:
            _require(previous.resource_refs[0].uri == "blob:" + sha256(_receipt(evidence)).hexdigest(),
                     "conflicting open visit replay")
        else:
            _require(visit is visits[-1], "superseded open visit")
        return visit, history[visit_id], previous

    def record_arrival(self, session, visit_id, evidence):
        visit, _, previous = self._pending(session, visit_id, "open_arrival", evidence)
        if previous:
            return previous.payload["report"]
        report = _assess(visit.payload["scope"], evidence)
        _require(not visit.payload["imported"] or report["status"] == "uncertain", "cannot upgrade historical call")
        self._write(session, "open_arrival", dict(visit_id=visit_id, report=report), _receipt(evidence))
        return report

    def resolve(self, session, visit_id, review):
        """Only a separate same-visit surface report can give a local verdict.

        A later operator clearance may release a quarantined visit as unknown.
        It cannot retroactively fix the navigation or authorize another dispatch.
        """
        visit, history, previous = self._pending(session, visit_id, "open_resolution", review)
        if previous:
            return previous.payload["verdict"]
        arrival = history.get("open_arrival")
        _require(arrival is not None, "missing original arrival record")
        evidence = json.loads(self.memory.read_resource(arrival.resource_refs[0].id))
        stop_time = evidence["dispatch"]["action_finished_at"]
        observed = _object(evidence.get("observation")).get("observed_at")
        _require(isinstance(review, dict) and _encode(review.get("scope")) == _encode(visit.payload["scope"])
                 and review.get("arrival_record_id") == arrival.id
                 and _named(review.get("reviewer")) and _named(review.get("source_ref"))
                 and review.get("source_ref") != evidence["dispatch"].get("source")
                 and review.get("independent_of_executor") is True and _number(stop_time)
                 and _number(review.get("reviewed_at")) and review["reviewed_at"] > stop_time
                 and (not _number(observed) or review["reviewed_at"] > observed), "foreign or stale review")
        if arrival.payload["report"]["status"] == "uncertain" or self.host._invalidated(visit):
            _require(review.get("kind") == "close_unresolved"
                     and all(review.get(k) is True for k in ("stop_move_confirmed", "balance_stand_confirmed",
                                                           "standstill", "control_released")),
                     "independent stop and release required")
            verdict = "unknown"
        else:
            _require(review.get("kind") == "surface" and review.get("target") == "bowl"
                     and review["reviewed_at"] <= stop_time + 300 and review.get("this_trip_confirmed") is True,
                     "expected this visit's bowl observation")
            verdict = {"bowl_on_this_surface": "present", "surface_complete_no_bowl": "absent"}.get(
                review.get("observation"), "unknown")
        self._write(session, "open_resolution", dict(visit_id=visit_id, verdict=verdict), _receipt(review))
        return verdict
