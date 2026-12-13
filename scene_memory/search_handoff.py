"""Host-only provenance from a bowl sighting to a separately instructed placement.

A search location identifies a possible station, never the item. Navigation still
needs its own proposal. Placing also needs an independent same-item decision on
the new station frame. None of these functions invoke providers or move a robot.
"""
from hashlib import sha256
import time

from primitive_vla.contracts import Domain, Record, ToolError

from .brain_skills import _task_journal
from .household_grounding import _TABLE, _label
from .nav_handoff_adapter import _named, _number, verified_blob
from .table_search import _encode, _require


SOURCE = "host.search_handoff"


def _hash(record):
    return sha256(_encode(record.to_dict())).hexdigest()


def sighting_scope(search, origin, destination, chain):
    """Return the exact location correspondence that a trusted host must verify."""
    agent = search.agent
    _require(agent.sessions.get(destination.id) is destination and agent.sessions.get(origin.id) is origin
             and destination.id != origin.id and destination.task_id != origin.task_id
             and origin.robot_id == destination.robot_id and destination.goal != origin.goal,
             "separate same-robot search and placement tasks required")
    view = search.progress(origin)
    _require(view["search_status"] == "found_at_visit" and view["target_label"] == "bowl"
             and not view["pending"] and search.config["map_version"] == chain.scene_version
             and search.scene.coordinate_frame == chain.coordinate_frame,
             "expected a resolved bowl sighting on the same map and frame")
    opened = view.get("search_scope") == "open"
    if opened:
        opening = search.open_search
        original, visits, history = opening._history(origin)
        visit = visits[-1]
        arrival = history[visit.id]["open_arrival"]
        review = history[visit.id]["open_resolution"]
        location = visit.payload["scope"]["anchor_id"]
        row, = [r for r in opening.reviews() if r["anchor_id"] == location]
        _require(not visit.payload["imported"] and arrival.payload["report"]["status"] == "confirmed"
                 and review.payload["verdict"] == "present" and row["eligible"]
                 and _label(row["label"]) in _TABLE and row["reason"] == "support_candidate"
                 and visit.payload["scope"]["scene_sha256"] == chain.v4_scene_sha256,
                 "open sighting is not at a verified table candidate in this V4 scene")
        evidence = (original, visit, arrival, review)
        image = None
    else:
        original, visits, reviews = search._history(origin)
        visit, review = visits[-1], reviews[-1]
        report = review.payload["report"]
        location = visit.payload["table_id"]
        image = review.payload["frame"]["image_sha256"]
        _require(report["verdict"] == "present" and report["table_object_id"] == location
                 and report["hypothesis_id"] == visit.id and _named(image)
                 and len(review.resource_refs) == 2 and review.resource_refs[1].uri == "blob:" + image,
                 "expected original evidence for the latest table sighting")
        evidence = (original, visit, review)
    _require(type(location) is int and location == chain.v4_target_id and location not in search.surfaces.blocked,
             "location does not match the fixed station")
    return dict(search_session_id=origin.id, search_task_id=origin.task_id,
                session_id=destination.id, task_id=destination.task_id, robot_id=origin.robot_id,
                goal=destination.goal, route="open" if opened else "tabletop",
                visit_id=visit.id, review_id=review.id, image_sha256=image,
                evidence={r.id: _hash(r) for r in evidence},
                scene_digest=search.scene.digest, map_version=chain.scene_version,
                coordinate_frame=chain.coordinate_frame, location_id=location,
                v4_scene_sha256=chain.v4_scene_sha256, configuration_id=chain.configuration_id,
                table_id=chain.table_id, item_id=chain.item_id, zone_id=chain.zone_id)


def _link(rows):
    links = [r for r in rows if r.source == SOURCE and r.event_type == "sighting_link"]
    _require(len(links) <= 1, "ambiguous search handoff")
    return links[0] if links else None


def attach_sighting(search, origin, destination, chain, mapping):
    """Pin the host's station mapping before any proposal. Repeats are read-only."""
    agent, memory = search.agent, search.memory
    scope = sighting_scope(search, origin, destination, chain)
    contracts = agent.execution_contracts.get(destination.id, {})
    _require(chain.navigate_tool in contracts and contracts[chain.navigate_tool].household == chain,
             "bind the independent placement task first")
    _require(isinstance(mapping, dict) and _named(mapping.get("source_ref"))
             and _encode(mapping) == _encode(dict(scope=scope, station_verified=True,
                                                  source_ref=mapping["source_ref"])),
             "missing independent station correspondence")
    rows = _task_journal(memory, destination.id, destination.task_id)
    prior = _link(rows)
    if prior:
        _require(_encode(prior.payload) == _encode(mapping), "sighting already pinned")
        return prior
    _require(not any(r.event_type in ("proposal_accepted", "tool_started") and
                     r.domain in (Domain.PLANNING, Domain.EXECUTION) for r in rows),
             "cannot attach search evidence after admission")
    for path in memory.journal.glob("*.json"):
        row = memory.evidence(path.stem)
        if row.source == SOURCE and row.event_type == "sighting_link":
            _require(row.payload["scope"]["visit_id"] != scope["visit_id"], "sighting already claimed")
    return memory.write(Record(destination.id, destination.task_id, SOURCE, Domain.STATE,
                               "sighting_link", "recorded", mapping, lifetime="long"))


def check_binding(rows, chain):
    link = _link(rows)
    if link:
        _require(chain is not None and link.payload["scope"]["configuration_id"] == chain.configuration_id,
                 "placement cannot drop or change the sighting contract")
    return link


def link_pin(rows, chain):
    link = check_binding(rows, chain)
    return dict(record_id=link.id, sha256=_hash(link)) if link else None


def _checked_link(memory, session, chain, proposal):
    rows = _task_journal(memory, session.id, session.task_id)
    pin = link_pin(rows, chain)
    _require(pin == proposal.payload.get("sighting"), "proposal sighting changed")
    if not pin:
        return None
    link = _link(rows)
    scope = link.payload["scope"]
    _require(scope["robot_id"] == session.robot_id and scope["goal"] == session.goal
             and (scope["session_id"], scope["task_id"]) == (session.id, session.task_id),
             "placement identity changed")
    for key, digest in scope["evidence"].items():
        r = memory.evidence(key)
        _require(_hash(r) == digest and all(verified_blob(memory, ref) for ref in r.resource_refs),
                 "missing or changed search evidence")
    return link


def _identity_scope(memory, link, handoff):
    sighting = link.payload["scope"]
    report = handoff.payload
    resource = memory.get_resource(report["camera_resource_id"])
    _require(verified_blob(memory, resource) and resource.uri[5:] != sighting["image_sha256"],
             "invalid or reused sighting image")
    return dict(sighting_id=link.id, visit_id=sighting["visit_id"], review_id=sighting["review_id"],
                task_id=link.task_id, robot_id=sighting["robot_id"], table_id=sighting["table_id"],
                item_id=sighting["item_id"], zone_id=sighting["zone_id"], image_sha256=resource.uri[5:],
                handoff_record_id=handoff.id, frame_record_id=report["frame_record_id"],
                proposal_record_id=report["proposal_record_id"], generation=report["generation"])


def identity_request(agent, session, chain, handoff_record_id):
    """Construct an independent review request from a current, authorized station."""
    _require(agent.sessions.get(session.id) is session, "foreign placement session")
    handoff = agent.memory.evidence(handoff_record_id)
    proposal = agent.memory.evidence(handoff.payload["proposal_record_id"])
    link = _checked_link(agent.memory, session, chain, proposal)
    _require(link is not None, "missing sighting")
    runtime = agent.registry.get(chain.operation_tool).provider.runtime
    chain.current_handoff(agent.memory, session, handoff, proposal, runtime)
    return _identity_scope(agent.memory, link, handoff)


def _on_frame(rows, scope):
    matches = [r for r in rows if r.source == SOURCE and r.event_type == "identity_review"
               and r.payload["scope"]["frame_record_id"] == scope["frame_record_id"]]
    _require(len(matches) <= 1, "ambiguous identity evidence")
    return matches[0] if matches else None


def record_identity(agent, session, chain, handoff_record_id, evidence):
    """Host input only. Never upgrade an uncertain or conflicting decision on the same frame."""
    scope = identity_request(agent, session, chain, handoff_record_id)
    memory = agent.memory
    _require(isinstance(evidence, dict), "expected a structured identity review")
    when = evidence.get("reviewed_at")
    _require(_encode(evidence.get("scope")) == _encode(scope)
             and evidence.get("independent_of_executor") is True
             and evidence.get("verdict") in ("same", "different", "unknown")
             and _named(evidence.get("reviewer")) and _named(evidence.get("source_ref"))
             and evidence["source_ref"] not in (chain.operation_tool, handoff_record_id, scope["frame_record_id"],
                                                scope["review_id"], scope["sighting_id"])
             and _number(when) and memory.evidence(handoff_record_id).timestamp <= when <= time.time(),
             "invalid or stale independent identity review")
    rows = _task_journal(memory, session.id, session.task_id)
    previous = _on_frame(rows, scope)
    if previous:
        if (previous.payload["verdict"] == "same" and evidence["verdict"] != "same"
                and not _disputed(rows, previous)):
            memory.write(Record(session.id, session.task_id, SOURCE, Domain.STATE, "identity_disputed",
                                "recorded", dict(review_id=previous.id, evidence=evidence), lifetime="long"))
        _require(not _disputed(rows, previous), "disputed identity needs a new frame")
        _require(_encode(previous.payload) == _encode(evidence), "conflicting identity review")
        return previous
    ref = memory.put_resource(_encode(evidence), "application/json", "same-item review")
    return memory.write(Record(session.id, session.task_id, SOURCE, Domain.STATE,
                               "identity_review", "recorded", evidence, (ref,), lifetime="long"))


def _disputed(rows, review):
    return any(r.source == SOURCE and r.event_type == "identity_disputed"
               and r.payload["review_id"] == review.id for r in rows)


def _checked_review(memory, session, scope):
    rows = _task_journal(memory, session.id, session.task_id)
    review = _on_frame(rows, scope)
    if review is not None:
        _require(not _disputed(rows, review) and _encode(review.payload["scope"]) == _encode(scope)
                 and len(review.resource_refs) == 1 and verified_blob(memory, review.resource_refs[0])
                 and memory.read_resource(review.resource_refs[0].id) == _encode(review.payload),
                 "identity review changed or belongs to an earlier handoff")
    return review


def identity_status(agent, session, chain, handoff_record_id):
    """Read-only advice for the host before placing. Never authorizes dispatch or retry."""
    try:
        scope = identity_request(agent, session, chain, handoff_record_id)
        review = _checked_review(agent.memory, session, scope)
        verdict = review.payload["verdict"] if review else "pending"
        action = {"pending": "request_identity_review", "unknown": "request_new_view",
                  "different": "clarify_target", "same": "check_execution_gates"}[verdict]
        return dict(verdict=verdict, next_action=action, allows_motion=False,
                    sighting_record_id=scope["sighting_id"], identity_record_id=review.id if review else None)
    except (KeyError, ValueError, OSError, TypeError, ToolError):
        return dict(verdict="unknown", next_action="reconcile_evidence", allows_motion=False)


def check_continuation(memory, session, chain, proposal, binding, handoff=None):
    """Called after duplicate receipt lookup and before any new native execution."""
    link = _checked_link(memory, session, chain, proposal)
    if not link:
        return
    binding["sighting_record_id"] = link.id
    if handoff is None:
        return
    scope = _identity_scope(memory, link, handoff)
    review = _checked_review(memory, session, scope)
    _require(review is not None, "independent identity review required for this frame")
    _require(review.payload["verdict"] == "same",
             "target identity conflict" if review.payload["verdict"] == "different" else "target identity unknown")
    binding["identity_record_id"] = review.id
