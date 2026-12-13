"""Opt-in offline bridge to Chen's FieldSearch. No planner, camera or motion client.

The caller supplies the host and *replayed* receipts. Only the ordinary bowl
tabletop route is covered. One approved viewpoint per anchor per run, with
the native journal retaining the stricter two-visit cap across runs.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from .nav_handoff_adapter import _named, _number, check_parking_pose
from .table_search import _encode, _require


def _same_scene(scene, data):
    hashes = dict(zip(("graph_hash", "edges_hash", "metadata_hash"),
                      (sha256(raw).hexdigest() for raw in (scene.nodes, scene.edges, scene.metadata))))
    overlay = data["overlay"]
    _require(hashes == data["hashes"] and scene.scene_id == overlay["scene_id"]
             and scene.coordinate_frame == overlay["coordinate_frame"] and overlay["length_unit"] == "metre"
             and _encode(data["nodes"]) == _encode(json.loads(scene.nodes))
             and _encode(data["edges"]) == _encode(json.loads(scene.edges)), "foreign or modified V5 scene")
    return hashes["graph_hash"]


def _settled(nav, expected, station):
    context = nav["inspection_context"]
    _require(nav.get("v4_task_status") == "completed" and nav.get("capture_trigger") == "settled"
             and nav.get("v4_conclusion") == "success" and nav.get("v4_stop") is None
             and nav.get("arrival_basis") == "site_settled_pose" and isinstance(context, dict)
             and nav.get("settled_evidence") == context
             and all(context.get(k) == v and type(context.get(k)) is type(v) for k, v in expected.items()),
             "unconfirmed or mismatched V5 arrival")
    tolerance = [station.position_tolerance_m, station.position_tolerance_m, station.yaw_tolerance_rad]
    for key, values in (("expected_pose_xy_yaw", list(station.pose)), ("pose_tolerance_xy_yaw", tolerance)):
        _require(context.get(key) == values and all(map(_number, context[key])), "foreign V5 station")
    pose = context.get("final_pose_xy_yaw")
    _require(isinstance(pose, list) and len(pose) == 3 and all(map(_number, pose))
             and _number(context.get("received_settled_mono_s")), "missing V5 settled pose")
    keys = ("x", "y", "yaw")
    check_parking_pose(dict(zip(keys, station.pose)), dict(zip(keys, pose)),
                       station.position_tolerance_m, station.yaw_tolerance_rad)


class _Inspection:
    synthetic = True
    count = 0

    def __init__(self, search, session, out, graph_hash, camera_session, read_navigation, read_observation, offered):
        self.search, self.session, self.out = search, session, Path(out)
        self.graph_hash, self.camera_session = graph_hash, camera_session
        self.read_navigation, self.read_observation = read_navigation, read_observation
        self.offered = {a.id: a.region for a in offered}
        self.pending = None

    def navigate(self, directory, anchor, room, *, station=None):
        # FieldSearch also accepts an already judged arrival, bypassing attempt().
        # Do not forward it, even on a stopped V4 leg.
        _require(self.pending is None and station is None and self.target == "bowl"
                 and type(anchor.id) is int and anchor.id in self.offered and self.offered[anchor.id] == anchor.region
                 and directory == self.out / f"hypothesis-{self.count + 1:02d}", "invalid V5 round")
        del self.offered[anchor.id]
        approved = self.search.stations[anchor.id]
        nav = self.read_navigation(directory, anchor, room)
        _require(nav.get("arrived_capture") is None and nav.get("capture_trigger") != "arrived",
                 "prejudged V5 arrival refused")
        if nav.get("status") != "completed":
            return nav
        call = dict(session_id=self.out.name, hypothesis_id=directory.name,
                    v4_session=nav["v4_session"], command_id=nav["command_id"])
        identity = dict(anchor_id=anchor.id, request_id=nav["request_id"], robot_id=self.session.robot_id,
                        map_version=approved.map_version, viewpoint_id=approved.viewpoint_id, **call)
        _require(nav.get("current_room") == anchor.region and all(map(_named, call.values()))
                 and _named(nav["request_id"]), "wrong V5 room or call")
        expected = {**identity, "scene_sha256": self.graph_hash}
        del expected["v4_session"]  # V4 puts this on the envelope only.
        _settled(nav, expected, approved)
        context = nav["inspection_context"]
        scope = self.search.begin_visit(
            self.session, anchor.id, nav_request_id=nav["request_id"],
            camera_session=self.camera_session, field_call=call,
            field_full_coverage_preverified=context.get("full_coverage_preverified") is True)
        self.pending = directory, identity, deepcopy(context), scope
        return nav

    def attempt(self, directory, pending, context):
        _require(self.pending is not None, "no paired V5 visit")
        root, identity, original, scope = self.pending
        _require(directory == root / "inspection-01" and _encode(identity) == _encode(pending)
                 and _encode(original) == _encode(context), "foreign V5 inspection")
        self.count += 1
        evidence = self.read_observation(deepcopy(scope), self.search.stations[scope["table_id"]])
        _require(not (self.out / "hume_stop.json").exists(), "stopped during inspection")
        report = self.search.record_visit(self.session, scope["hypothesis_id"], **evidence)
        self.pending = None
        # Keep the V5 round id and native visit id separate. Never invent an object node.
        result = {**report, **identity, "observation_id": scope["hypothesis_id"],
                  "provenance": "offline.host.table_search", "synthetic": True,
                  "inspection_attempt": self.count, "retry_available": False}
        with (directory / "verdict.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        return result


def replay_table_search(search, session, *, field_search, out, data, start, basis, route, policy,
                        describe, v5, camera_session, read_navigation, read_observation, inventory=None):
    """Run the actual host loop with one authoritative verdict and durable native eligibility.

    inventory can be the host's already restricted inventory (e.g. cable limits).
    Returned status concerns the search only. Reopen with a fresh V5 directory
    and the original task to resume. An interrupted pending visit blocks replay.
    """
    graph_hash = _same_scene(search.scene, data)
    progress = search.progress(session)
    _require(route["original_instruction"] == session.goal and route["route"] == "bowl_tabletop"
             and route.get("target") == progress["target_label"] == "bowl"
             and route["scene_identity"] == data["hashes"] and _named(camera_session)
             and progress["grounding"] in ("needs_observation", "bound"), "unsupported or foreign V5 task")
    _require(progress["search_status"] == "observation_required",
             "no new inspection: " + progress["search_status"])
    eligible = {c["table_id"] for c in progress["candidates"] if c["can_review"]}
    regions, anchors, mentions = (inventory(data, v5["search"]) if inventory is not None
                                  else v5["search"].inventory(data))
    _same_scene(search.scene, data)
    assigned = {}
    for record in data["overlay"]["object_region_index"]:
        key = record["object_id"]
        _require(type(key) is int and key not in assigned, "ambiguous V5 region index")
        assigned[key] = record["region_id"] if record["status"] == "assigned" else None
    offered = tuple(a for a in anchors if type(a.id) is int and a.id in eligible)
    _require(len({a.id for a in offered}) == len(offered)
             and all(_named(a.region) and assigned.get(a.id) == regions.get(a.id) == a.region for a in offered),
             "ambiguous or foreign V5 inventory")
    _require(offered, "no shared eligible V5 table")
    limit = route.get("max_rounds", 5)
    _require(type(limit) is int and 1 <= limit <= 5, "invalid V5 round limit")
    adapter = _Inspection(search, session, out, graph_hash, camera_session, read_navigation, read_observation, offered)
    host = field_search(out, data, start, basis, policy, describe, v5, adapter.navigate,
                        task_instruction=session.goal, limit=min(limit, progress["visits_remaining"]),
                        inspection=adapter, scope="tabletop", inventory=lambda *_: (regions, offered, mentions))
    return host.run()
