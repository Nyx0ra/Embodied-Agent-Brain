"""Read-only tabletop search for the native host. No camera, planning or motion calls.

Only host code may reserve a visit or ingest the four original replies. The
planner can read progress, never select evidence, set a verdict or reset a budget.
A table proposition is historical, not an object node or execution permission.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import pi
from types import MappingProxyType

from primitive_vla.contracts import Domain, Failure, Record, ToolError
from primitive_vla.tools.contracts import ToolResult, ToolSpec

from .brain_skills import _task_journal
from .nav_handoff_adapter import _named, _number, check_parking_pose, verified_blob
from .observation_policy import observation_advice
from .station_frame import normalize_coral_frame
from .surface_priority import SurfaceIndex

TOOL = "state.brain.table_search"
SOURCE = "host.table_search"
OPEN_SOURCE = "host.open_bowl_search"


@dataclass(frozen=True)
class TableStation:
    """Host-approved view in the navigation map, not the graph object's centre."""

    table_id: int
    pose: tuple[float, float, float]
    position_tolerance_m: float
    yaw_tolerance_rad: float
    viewpoint_id: str
    scene_digest: str
    map_version: str
    coordinate_frame: str
    coverage_profile: str | None = None

    def __post_init__(self):
        if (type(self.table_id) is not int or self.table_id < 0
                or not all(map(_named, (self.viewpoint_id, self.map_version, self.scene_digest, self.coordinate_frame)))
                or type(self.pose) is not tuple or len(self.pose) != 3
                or not all(map(_number, self.pose)) or abs(self.pose[2]) > pi
                or not _number(self.position_tolerance_m) or self.position_tolerance_m <= 0
                or not _number(self.yaw_tolerance_rad) or not 0 < self.yaw_tolerance_rad <= pi
                or self.coverage_profile is not None and not _named(self.coverage_profile)):
            raise ValueError("invalid table station, tolerances or coverage reference")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _unused_field_call(memory, robot_id, request, call):
    """Check both routes against the same robot's original reservations."""
    for path in memory.journal.glob("*.json"):
        record = memory.evidence(path.stem)
        if record.payload.get("robot_id") != robot_id:
            continue
        if (record.source, record.event_type) == (SOURCE, "visit_started"):
            prior = record.payload.get("field_call", {})
            prior_request = record.payload["nav_request_id"]
        elif (record.source, record.event_type) == (OPEN_SOURCE, "open_visit"):
            prior = record.payload["scope"]
            prior_request = prior["request_id"]
        else:
            continue
        if call:
            for keys in (("v4_session", "command_id"), ("session_id", "hypothesis_id")):
                _require(any(prior.get(k) != call[k] for k in keys), "replayed field call")
        if call or prior:
            _require(prior_request != request, "replayed navigation request")


def _reply(reply, scope, name):
    _require(isinstance(reply, dict) and reply.get("scope") == scope
             and type(reply["scope"].get("table_id")) is int
             and all(reply.get(key, value) == value for key, value in scope.items())
             and _named(reply.get("source_ref")), f"missing or mismatched {name}")
    if "field_call" in scope:
        identity = {**scope["field_call"], "request_id": scope["nav_request_id"],
                    "anchor_id": scope["table_id"]}
        _require(all(reply.get(k, v) == v and type(reply.get(k, v)) is type(v)
                     for k, v in identity.items() if k != "hypothesis_id"),
                 f"foreign field {name}")


def _match_view(appearance, rgb, scope, capture, item_ids):
    """Join the observed pixels to checked graph pairs through a same-view projection."""
    from .bowl_appearance import projected_match

    visual = appearance(rgb)
    visual["association"] = None
    if visual.get("scope") == "text_conditioned_2d_only":
        return visual
    projection = capture.get("table_projection")
    if not isinstance(projection, dict):
        return visual
    try:
        _reply(projection, scope, "projection")
    except ValueError:
        return visual
    if (projection.get("observe_call_id") != capture["call_id"]
            or projection.get("image_sha256") != visual["image_sha256"]
            or projection.get("table_correspondence_verified") is not True
            or not _named(projection.get("calibration_ref"))):
        return visual
    visual["projection_ref"] = projection["source_ref"]
    match = projected_match(visual, projection.get("items"), item_ids)
    if match:
        row = next(p for p in projection["items"] if p["item_id"] == match["item_id"])
        # The RGB matcher cannot decide physical support. Only an independently
        # observed current contact may corroborate the graph's static relation.
        if (row.get("supported_on_table") is True and _named(row.get("support_source_ref"))
                and row["support_source_ref"] not in (projection["source_ref"], capture["source_ref"])):
            match["support_source_ref"] = row["support_source_ref"]
        visual["association"] = match
    return visual


def _visual_memory(reports, table_id, current):
    """Keep the last distinct sighting across inconclusive later observations."""
    for report in reversed(reports):
        if report["table_object_id"] != table_id:
            continue
        visual = report.get("visual")
        if visual and visual["status"] == "unique":
            recent = current and report is reports[-1]
            return {"hypothesis_id": report["hypothesis_id"],
                    "resource_id": report["evidence_refs"]["resource_id"],
                    "bbox_xyxy": visual["candidates"][0]["bbox_xyxy"],
                    "association": visual["association"], "scope": "latest_frame" if recent else "history_only"}
    return None


def _verify(station, scope, navigation, stop, capture, judgment, rgb, previous, appearance, item_ids, target_label):
    """Judge one visit. Unknown is never a reason to reject a table hypothesis."""
    checks = {"nav_pose_and_map_verified": False, "table_correspondence_verified": False,
              "freshness_evidence_level": "unknown", "freshness_verified_post_settled": False,
              "table_surface_coverage": "unknown", "target_visible_on_table": "unknown"}
    report = {"schema_version": "table-target-verify.v0", "hypothesis_id": scope["hypothesis_id"],
              "table_object_id": station.table_id, "target_label": target_label,
              "proposition_only": True, "allows_3d_object_binding": False,
              "verdict": "uncertain", "hume_status": "uncertain", "checks": checks, "reason_code": "navigation"}
    try:
        _reply(navigation, scope, "navigation")
        _require(navigation.get("status") == "arrived" and navigation.get("stop_confirmed", True) is True,
                 "arrival unconfirmed")
        report["reason_code"] = "stop"
        _reply(stop, scope, "independent stop")
        _require(stop["source_ref"] != navigation["source_ref"] and stop.get("standstill") is True
                 and _named(stop.get("stop_record_id")), "independent stop unconfirmed")
        goal = dict(zip(("x", "y", "yaw"), station.pose))
        report["reason_code"] = "navigation"
        check_parking_pose(goal, navigation.get("final_pose"), station.position_tolerance_m, station.yaw_tolerance_rad)
        if "final_pose" in stop:
            check_parking_pose(goal, stop["final_pose"], station.position_tolerance_m, station.yaw_tolerance_rad)
        checks["nav_pose_and_map_verified"] = True
        report["reason_code"] = "camera"
        _reply(capture, scope, "camera")
        _require(_named(capture.get("call_id")) and capture.get("stop_record_id") == stop["stop_record_id"]
                 and type(stop.get("received_ns")) is int and type(capture.get("requested_ns")) is int
                 and 0 <= stop["received_ns"] < capture["requested_ns"], "observation not requested after stop")
        frame = normalize_coral_frame(rgb, capture.get("meta"), expected_session=scope["camera_session"],
                                      stop_record_id=stop["stop_record_id"], exposure=capture.get("exposure"))
        checks["freshness_evidence_level"] = frame["freshness_evidence_level"]
        _require(frame["image_sha256"] == capture.get("image_sha256"), "image digest mismatch")
        _require(frame["freshness_evidence_level"] == "provider_post_settled_verified",
                 "exposure after settling unproven")
        report["reason_code"] = "frame_replay"
        for prior in previous:
            _require(prior["image_sha256"] != frame["image_sha256"]
                     and prior["observe_call_id"] != capture["call_id"], "replayed observation")
            if prior["camera_session"] == scope["camera_session"] and type(prior["frame_id"]) is int:
                _require(frame["coral_meta"]["frame_id"] > prior["frame_id"], "frame sequence did not advance")
        checks["freshness_verified_post_settled"] = True
        report["reason_code"] = "table_identity"
        corroborated = False
        if appearance is not None:
            report["reason_code"] = "unverified"
            visual = report["visual"] = _match_view(appearance, rgb, scope, capture, item_ids)
            corroborated = "support_source_ref" in (visual["association"] or {})
            if judgment is None:
                if corroborated:
                    checks.update(table_correspondence_verified=True, table_surface_coverage="partial",
                                  target_visible_on_table=True)
                    return dict(report, verdict="present", hume_status="success", review_method="automatic",
                                reason_code="present", reason="appearance, projection and live support agree")
                code = {"unique": "unverified" if visual.get("projection_ref") else "table_identity",
                        "poor_quality": "quality", "not_detected": "no_detection", "ambiguous": "ambiguous"}
                if visual.get("reason") == "insufficient_context":
                    return dict(report, reason_code="insufficient_context",
                                reason="need a wider view of the object and supporting surface")
                return dict(report, reason_code=code[visual["status"]],
                            reason="appearance alone cannot verify target support or absence")
        _reply(judgment, scope, "table review")
        _require(judgment.get("image_sha256") == frame["image_sha256"]
                 and judgment.get("observe_call_id") == capture["call_id"]
                 and judgment.get("table_correspondence_verified") is True
                 and judgment.get("target_label") == target_label, "unconfirmed target table, label or image")
        report["reason_code"] = "unverified"
        method = judgment.get("method")
        _require(method in ("manual", "automatic", "fixture") and _named(judgment.get("reviewer"))
                 and _number(judgment.get("reviewed_at")) and judgment["reviewed_at"] > 0,
                 "missing review provenance")
        report["review_method"] = method
        checks["table_correspondence_verified"] = True
        coverage, visible = judgment.get("coverage"), judgment.get("visible_on_table")
        _require(coverage in ("full", "partial") and type(visible) is bool
                 and judgment.get("recognition_reliable") is True, "inconclusive table review")
        text_only = report.get("visual", {}).get("scope") == "text_conditioned_2d_only"
        if text_only:
            _require(method == "manual" and judgment["source_ref"] != capture["source_ref"]
                     and (visible or report["visual"]["status"] == "not_detected"),
                     "text proposals need an independent, consistent table review")
        _require(visible or not corroborated, "independent observations conflict")
        checks.update(table_surface_coverage=coverage,
                      target_visible_on_table="unknown" if text_only and not visible else visible)
        if visible:
            return dict(report, verdict="present", reason_code="present", hume_status="success",
                        reason="target seen on this table")
        # A model's own coverage claim cannot certify a negative.
        report["reason_code"] = "partial"
        view = capture.get("coverage_check")
        if "field_call" in scope:
            _require(scope.get("field_full_coverage_preverified") is True,
                     "field station lacks independent coverage approval")
        if text_only or "field_call" in scope:
            _reply(view, scope, "table coverage")
            _require(view.get("observe_call_id") == capture["call_id"]
                     and view["source_ref"] != capture["source_ref"], "unbound coverage check")
        _require(coverage == "full" and station.coverage_profile is not None and isinstance(view, dict)
                 and view.get("profile") == station.coverage_profile and _named(view.get("source_ref"))
                 and view["source_ref"] != judgment["source_ref"] and view.get("image_sha256") == frame["image_sha256"]
                 and view.get("all_regions_clear") is True, "absence needs clear preverified full coverage")
        checks["target_visible_on_table"] = False
        return dict(report, verdict="absent", reason_code="absent", hume_status="failure",
                    reason="target absent from this table only")
    except ValueError as error:
        return dict(report, reason=str(error))


class TableSearch:
    """One scene configuration, independent task histories in the existing journal."""

    def __init__(self, agent, scene, *, max_visits, stations=(), map_version=None, control_session=None,
                 appearance=None, review_associations=False, text_query=None, open_inventory=None,
                 surface_priority=False, tabletop_ids=None, observation_requests=False,
                 adaptive_observation=False):
        self.agent, self.scene = agent, scene
        self._appearance = appearance
        self._text_query = text_query
        self._review_associations = review_associations is True
        self.memory, self.control_session = agent.memory, control_session
        self.surfaces = SurfaceIndex(scene, surface_priority, tabletop_ids)
        _require(type(observation_requests) is bool and (not observation_requests or surface_priority),
                 "observation requests require surface priority")
        self._observation_requests = observation_requests
        _require(type(adaptive_observation) is bool and (not adaptive_observation or observation_requests),
                 "adaptive feedback requires observation requests")
        self._adaptive_observation = adaptive_observation
        self.stations = MappingProxyType({s.table_id: s for s in stations})
        _require(type(max_visits) is int and max_visits > 0 and len(self.stations) == len(stations),
                 "positive search budget and unique stations required")
        _require(not stations or _named(map_version) and callable(control_session),
                 "stations require a navigation map version and live control session")
        _require(all((s.scene_digest, s.map_version, s.coordinate_frame) ==
                     (scene.digest, map_version, scene.coordinate_frame) for s in stations),
                 "station must be mapped to this graph, navigation map and common frame")
        self.config = {"scene_id": scene.scene_id, "coordinate_frame": scene.coordinate_frame,
                       "scene_digest": scene.digest, "map_version": map_version, "max_visits": max_visits,
                       "stations": [asdict(self.stations[k]) for k in sorted(self.stations)]}
        if surface_priority:
            self.config.update(surface_priority="surface-first.v1", tabletop_ids=self.surfaces.tabletop_ids)
        if appearance is not None:
            from .bowl_appearance import BowlAppearance
            from .tabletop_semantics import TabletopDetector

            _require(isinstance(appearance, (BowlAppearance, TabletopDetector)),
                     "host must supply a registered bowl exemplar or tabletop detector")
            self.config["appearance_profile"] = appearance.profile_id
        description = "Read graph candidates and observations for a bowl, cup or bottle on a table. "
        self.open_search = None
        if open_inventory is not None:
            from .open_search import OpenBowlSearch

            self.open_search = OpenBowlSearch(self, **open_inventory)
        if text_query is not None:
            from .text_regions import TextRegionQuery

            _require(isinstance(text_query, TextRegionQuery), "host must pin a text query and provider")
            self.config["text_query_profile"] = text_query.profile_id
            description = "Read table observations for fixed classes or the host-bound text query. "
        if self.open_search is not None:
            description += "Also read open bowl search candidates and pending arrival checks. "
        agent.registry.register(ToolSpec(
            TOOL, Domain.STATE, description + "Unknown is not absent. No motion or 3D binding.",
            {"type": "object", "properties": {}, "additionalProperties": False}, {"type": "object"}, SOURCE), self)

    def _write(self, session, event, payload, refs=()):
        return self.memory.write(Record(session.id, session.task_id, SOURCE, Domain.STATE, event,
                                       "recorded", payload, refs))

    def _history(self, session):
        _require(self.agent.sessions.get(session.id) is session, "foreign session")
        rows = _task_journal(self.memory, session.id, session.task_id)
        goal, = [r.payload["goal"] for r in rows if r.event_type == "task_created" and r.source == "planning"]
        _require(goal == session.goal, "task goal changed")
        records = [r for r in rows if r.source == SOURCE and r.domain == Domain.STATE]
        identity = {**self.config, "robot_id": session.robot_id, "goal": goal}
        if not records:
            result = (self.scene.ground(goal, text_target=self._text_query.phrase)
                      if self._text_query is not None else self.scene.ground(goal))
            result = self.surfaces.restrict_tables(result)
            records = [self._write(session, "search_bound", {"identity": identity, "grounding": result})]
        original, = [r for r in records if r.event_type == "search_bound"]
        _require(_encode(original.payload["identity"]) == _encode(identity), "search binding or budget changed")
        visits = [r for r in records if r.event_type == "visit_started"]
        results = [r for r in records if r.event_type == "table_review"]
        # File timestamps can tie. The host reserves one visit at a time and
        # records its order before collecting evidence. Preserve legacy order.
        visits.sort(key=lambda r: r.payload.get("visit_number", 0))
        order = {visit.id: index for index, visit in enumerate(visits, 1)}
        _require(all(v.payload.get("visit_number", order[v.id]) == order[v.id] for v in visits),
                 "invalid table visit order")
        results.sort(key=lambda r: order[r.payload["report"]["hypothesis_id"]])
        _require([r.payload["report"]["hypothesis_id"] for r in results] == [v.id for v in visits[:len(results)]],
                 "missing or duplicate visit review")
        _require(all(verified_blob(self.memory, ref) for r in results for ref in r.resource_refs),
                 "table search evidence missing or changed")
        return original, visits, results

    def _invalidated(self, visit):
        robot = visit.payload["robot_id"]
        if (visit.payload["host_epoch"] != self.agent.household_epoch
                or visit.payload["control_session"] != self.control_session(robot)):
            return "host or control session changed"
        for path in self.memory.journal.glob("*.json"):
            row = self.memory.evidence(path.stem)
            if (row.domain == Domain.EXECUTION and row.event_type == "tool_started"
                    and row.payload.get("robot_id") == robot and row.timestamp >= visit.timestamp):
                return "another motion superseded the observation station"
        return None

    def _prior_frames(self, robot_id):
        # A new task ID cannot make a replayed camera frame fresh.
        for path in self.memory.journal.glob("*.json"):
            record = self.memory.evidence(path.stem)
            if (record.source == SOURCE and record.domain == Domain.STATE and record.event_type == "table_review"
                    and record.payload["robot_id"] == robot_id):
                yield record.payload["frame"]

    def _pair_review(self, visits, reports, current):
        """Only the last adjacent pair is eligible. Never feed it into grounding or advice."""
        from .view_association import review_pair

        first, second = (r.get("visual") for r in reports)
        if (not current or self._invalidated(visits[0])
                or reports[0]["table_object_id"] != reports[1]["table_object_id"]
                or not all(v and v["scope"] == "semantic_2d_only" and v["status"] == "unique"
                           for v in (first, second))):
            return review_pair(first, second)
        replies = [json.loads(self.memory.read_resource(r["evidence_refs"]["replies_id"])) for r in reports]
        exposures = [r["capture"]["exposure"] for r in replies]
        if (exposures[0]["clock_id"] != exposures[1]["clock_id"]
                or any(r["judgment"] is not None and report["verdict"] != "present"
                       for r, report in zip(replies, reports))):
            return review_pair(first, second)
        binding = dict(scene_digest=self.scene.digest, coordinate_frame=self.scene.coordinate_frame,
                       map_version=self.config["map_version"], table_id=reports[0]["table_object_id"],
                       target_label=reports[0]["target_label"], clock_id=exposures[0]["clock_id"],
                       endpoints=[dict(hypothesis_id=r["hypothesis_id"],
                                       observe_call_id=r["evidence_refs"]["observe_call_id"],
                                       exposure_start_ms=x["exposure_start_ms"],
                                       image_sha256=r["visual"]["image_sha256"],
                                       bbox_xyxy=r["visual"]["candidates"][0]["bbox_xyxy"])
                                  for r, x in zip(reports, exposures)])
        return review_pair(first, second, binding=binding, proof=replies[-1].get("pair_evidence"))

    def progress(self, session):
        state = self._progress(session)
        if self._observation_requests:
            from .observation_demand import observation_request
            state["observation_request"] = observation_request(self.scene, state)
            if self._adaptive_observation:
                from .adaptive_observation import feedback
                advice = feedback(state)
                if advice:
                    state["observation_request"]["recognition_feedback"] = advice
        return state

    def _progress(self, session):
        if self.open_search is not None and self.open_search.matches(session.goal):
            return self.open_search.progress(session)
        original, visits, results = self._history(session)
        graph = original.payload["grounding"]
        reports = [r.payload["report"] for r in results]
        latest = {r["table_object_id"]: r for r in reports}
        checked = {r["hypothesis_id"] for r in reports}
        pending = [v.id for v in visits if v.id not in checked]
        budget = self.config["max_visits"] - len(visits)
        found = [key for key, report in latest.items() if report["verdict"] == "present"]
        current = bool(reports and not pending and not self._invalidated(visits[-1]))
        candidates = []
        for candidate in graph["candidates"]:
            key = candidate["table_id"]
            verdict = latest.get(key, {}).get("verdict", "unknown")
            attempts = sum(v.payload["table_id"] == key for v in visits)
            eligible = (key not in self.surfaces.blocked and key in self.stations
                        and not pending and not found and budget > 0 and attempts < 2
                        and verdict in ("unknown", "uncertain"))
            candidates.append({**candidate, "verdict": verdict, "visits": attempts,
                               "last_reason_code": latest.get(key, {}).get("reason_code"),
                               "last_appearance": _visual_memory(reports, key, current),
                               "station_configured": key in self.stations, "can_review": eligible})
        if found:
            state = "found_at_visit"
        elif pending:
            state = "awaiting_evidence"
        elif any(c["can_review"] for c in candidates):
            state = "observation_required"
        else:
            state = "unresolved"
        progress = {"search_status": state, "scene_id": self.scene.scene_id, "scene_digest": self.scene.digest,
                    "target_label": graph.get("target_label", "bowl" if graph["status"] != "unsupported" else None),
                    "map_version": self.config["map_version"], "coordinate_frame": self.scene.coordinate_frame,
                    "grounding": graph["status"], "grounding_reason": graph["reason"], "binding_record_id": original.id,
                    "candidates": candidates, "visits_remaining": budget, "pending": pending,
                    "latest_review": reports[-1] if reports else None, "station_still_current": current,
                    "allows_3d_object_binding": False}
        progress["next_observation"] = observation_advice(progress)
        if self.surfaces.enabled and graph["status"] != "unsupported":
            plan = self.surfaces.tabletop(candidates)
            progress.update(surface_plan=plan, search_scope="tabletop", allows_motion=False)
            if (state == "unresolved" and budget > 0 and graph["status"] != "ambiguous"
                    and plan["review_only_ids"]):
                progress["next_observation"] = dict(action="request_surface_review",
                                                    reason="no_verified_station_or_surface",
                                                    table_id=plan["review_only_ids"][0])
        if self._review_associations and len(reports) >= 2:
            progress["view_association"] = self._pair_review(visits[-2:], reports[-2:], current)
        return progress

    def begin_visit(self, session, table_id, *, nav_request_id, camera_session, field_call=None,
                    field_full_coverage_preverified=False):
        """Reserve one check for an existing navigation call, never start motion."""
        progress = self.progress(session)
        _require(progress.get("search_scope") != "open" and type(table_id) is int
                 and any(c["table_id"] == table_id and c["can_review"]
                 for c in progress["candidates"]), "no eligible visit for this table")
        control = self.control_session(session.robot_id)
        _require(all(map(_named, (nav_request_id, camera_session, control))), "missing visit identity")
        payload = {"robot_id": session.robot_id, "scene_digest": self.scene.digest,
                   "visit_number": self.config["max_visits"] - progress["visits_remaining"] + 1,
                   "coordinate_frame": self.scene.coordinate_frame, "map_version": self.config["map_version"],
                   "table_id": table_id, "viewpoint_id": self.stations[table_id].viewpoint_id,
                   "nav_request_id": nav_request_id, "camera_session": camera_session,
                   "control_session": control, "host_epoch": self.agent.household_epoch}
        if field_call is not None:
            _require(isinstance(field_call, dict)
                     and set(field_call) == {"session_id", "hypothesis_id", "v4_session", "command_id"}
                     and all(map(_named, field_call.values())), "invalid field call")
            payload["field_call"] = dict(field_call)
            payload["field_full_coverage_preverified"] = field_full_coverage_preverified is True
        _unused_field_call(self.memory, session.robot_id, nav_request_id, field_call)
        visit = self._write(session, "visit_started", payload)
        return {**payload, "hypothesis_id": visit.id}

    def record_visit(self, session, hypothesis_id, *, navigation=None, stop=None, capture=None, judgment=None,
                     rgb=None, pair_evidence=None):
        """Host-only. Archive the original evidence even on a negative or uncertain review."""
        original, visits, results = self._history(session)
        visit, = [v for v in visits if v.id == hypothesis_id]
        scope = {**visit.payload, "hypothesis_id": visit.id}
        replies = dict(navigation=navigation, stop=stop, capture=capture, judgment=judgment)
        if pair_evidence is not None:
            _require(self._review_associations, "pair review disabled")
            replies["pair_evidence"] = pair_evidence
        raw = _encode(replies)
        _require(rgb is None or type(rgb) is bytes, "expected original RGB bytes")
        digest = sha256(rgb).hexdigest() if rgb is not None else None
        for result in results:
            if result.payload["report"]["hypothesis_id"] == visit.id:
                _require(result.resource_refs[0].uri == "blob:" + sha256(raw).hexdigest()
                         and result.payload["frame"]["image_sha256"] == digest, "conflicting visit replay")
                return result.payload["report"]
        station = self.stations[scope["table_id"]]
        graph = original.payload["grounding"]
        candidate, = [c for c in graph["candidates"] if c["table_id"] == station.table_id]
        # Legacy journals only admitted bowl searches. Never let an exemplar
        # for that prop answer a new label, even when the colours coincide.
        target = graph.get("target_label", "bowl")
        appearance = self._appearance
        if graph.get("text_conditioned"):
            appearance = self._text_query
            _require(appearance is not None and appearance.phrase == target
                     and appearance.profile_id == self.config["text_query_profile"], "text query binding changed")
        elif appearance is not None:
            from .tabletop_semantics import TabletopDetector

            if isinstance(appearance, TabletopDetector):
                appearance = appearance.for_target(target)
            elif target != "bowl":
                appearance = None
        invalidated = self._invalidated(visit)
        report = _verify(station, scope, None if invalidated else navigation, stop, capture, judgment, rgb,
                         self._prior_frames(session.robot_id), appearance, candidate["item_ids"], target)
        if invalidated:
            report["reason"] = invalidated
            report["reason_code"] = "superseded"
        refs = [self.memory.put_resource(raw, "application/json", "table visit replies")]
        if rgb is not None:
            media = "image/jpeg" if report["checks"]["freshness_verified_post_settled"] else "application/octet-stream"
            refs.append(self.memory.put_resource(rgb, media, "table visit original"))
        camera = capture if isinstance(capture, dict) else {}
        meta = camera.get("meta")
        frame = {"image_sha256": digest, "observe_call_id": camera.get("call_id"),
                 "camera_session": scope["camera_session"], "frame_id": meta.get("frame_id") if isinstance(meta, dict) else None}
        report["evidence_refs"] = {"nav_request_id": scope["nav_request_id"], "observe_call_id": frame["observe_call_id"],
                                   "resource_id": refs[1].id if rgb is not None else None, "replies_id": refs[0].id}
        self._write(session, "table_review", {"robot_id": session.robot_id, "report": report, "frame": frame}, tuple(refs))
        return report

    async def execute(self, arguments, context):
        try:
            session = self.agent.sessions[context.session_id]
            _require(not arguments and (session.task_id, session.robot_id) == (context.task_id, context.robot_id),
                     "invalid task or parameters")
            progress = self.progress(session)
            latest = progress["latest_review"]
            refs = ()
            if latest and progress["station_still_current"] and latest["checks"]["freshness_verified_post_settled"]:
                image = self.memory.get_resource(latest["evidence_refs"]["resource_id"])
                refs = (image,)
            return ToolResult(progress, refs)
        except (KeyError, ValueError, OSError) as error:
            raise ToolError(Failure.PRECONDITION, str(error)) from error

    async def cancel(self, context):
        return True
