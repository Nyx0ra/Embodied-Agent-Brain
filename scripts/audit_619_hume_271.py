"""Reconcile one historical open search with the pinned V5 offline. No ZIP code imports."""
import argparse
from collections import namedtuple
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from scene_memory.household_grounding import TableScene
from scripts.replay_619_v5 import D3, V5, check, check_checkout, offline

PACKAGE = "619_HUME_20261211_160935_ID271"
DIGEST = "dcb62baaa42d750bd9dcb98d0d5722778602c95ba7934ee641b8912a1de6101b"
HUME = "01_HUME/field_hume_20261211_160935_29d55d6c/"
UI = "02_UI/field_ui_20261211_160938_c37e9f7a/"
NODE = UI + "v4/nodes/node_001/"
NAV = "03_navigation/task_002/"


def digest(data):
    return sha256(data).hexdigest()


def load(path):
    blob = path.read_bytes()
    check(digest(blob) == DIGEST, "unexpected archive")
    with ZipFile(io.BytesIO(blob)) as archive:
        prefix = PACKAGE + "/"
        files = {name.removeprefix(prefix): archive.read(name) for name in archive.namelist()}
        check(len(files) == len(archive.namelist()), "duplicate member")
    expected = {name: value for value, name in
                (line.split("  ", 1) for line in files["SHA256SUMS"].decode().splitlines())}
    actual = {k: digest(v) for k, v in files.items() if k != "SHA256SUMS"}
    check(actual == expected, "member SHA mismatch")
    sources = list(csv.DictReader(io.StringIO(files["source_files.csv"].decode("utf-8-sig"))))
    check(all(actual[row["archive_path"]] == row["sha256"] for row in sources), "source list mismatch")
    policy = json.loads(files[HUME + "summary.json"])["policy"]
    for folder, key in (("v5", "v5_sources_sha256"), ("upstream", "hume_sources_sha256")):
        for name, value in policy[key].items():
            check(actual[f"06_inputs/{folder}/{name}"] == value, "source version mismatch")
    return files, dict(archive=DIGEST, checked=len(actual), source_rows=len(sources))


def proposal(files, summary, hypothesis):
    request = json.loads(files[HUME + "model_calls/call-01.request.json"])
    response = json.loads(files[HUME + "model_calls/call-01.response.json"])
    body = request["body"]
    choice = hypothesis["selection"]
    check(digest(json.dumps(body, ensure_ascii=False).encode()) == request["body_sha256"]
          == response["request_body_sha256"] and response["http_status"] == 200
          and summary["model_calls"] == choice["model_calls"] == [response], "model exchange mismatch")
    observed = choice["observation_sent"]
    system, user = body["messages"]
    check(system["role"] == "system" and isinstance(system["content"], str) and user["role"] == "user"
          and str(observed) in user["content"] and observed["task_instruction"] == summary["task_instruction"]
          and not observed["verified_feedback"] and summary["anchor_preselected"] is None, "prompt mismatch")
    offered = observed["known_inspectable_anchors"]
    check([dict(anchor_id=a["source_id"], label=a["label"], region=a["region"]) for a in offered]
          == summary["anchors_offered"], "offered anchors mismatch")
    content = response["body"]["choices"][0]["message"]["content"].strip()
    predicted, = json.loads(content.removeprefix("```json").removesuffix("```"))
    key = hypothesis["anchor_id"]
    check(choice["model_hypothesis"] == dict(predicted, is_verified=False)
          and key == choice["anchor_id"] == 271 and "(At bowl1 anchor271)" in predicted["content"]["bowl1"]
          and choice["actions"] == [["approach", "robot", "origin", "anchor271"],
                                    ["verify_h1", "robot", "bowl1", "anchor271"]], "proposal mismatch")
    return dict(requested=body["model"], returned=response["body"]["model"], body_sha256=request["body_sha256"],
                count=len(offered), selected=key, order=[a["source_id"] for a in offered].index(key) + 1,
                table_labels=[a["source_id"] for a in offered if any(k in a["label"].lower()
                                                                    for k in ("table", "desk"))],
                tabletop_descriptions=[a["source_id"] for a in offered if "tabletop" in a["description"].lower()],
                anchor_fields=sorted(offered[0]), actions=choice["actions"])


def navigation(files, job, nav):
    from embodied_pipeline.room_recursive import node_adapters_v4 as adapters, segment_planner_v3 as planner
    from embodied_pipeline.ui import v4_field_bridge as bridge

    def node(name):
        return json.loads(files[NODE + name + ".json"])

    command = node("engineering_plan")["command"]
    sent, terminal, dispatch = node("sent"), node("terminal"), node("dispatch_record")
    observed, verdict = node("observation"), node("verdict")
    task = json.loads(files[NAV + "task.json"])
    outcome = json.loads(files[NAV + "outcome.json"])
    trace = json.loads(files[NAV + "trajectory.json"])
    check(command["task_id"] == job["session_id"] == nav["v4_session"]
          and planner.sha256_json(job["scene"]) == command["scene_sha256"]
          and task["data"]["source_action_id"] == command["command_id"] == dispatch["command_id"] == nav["command_id"]
          and task["data"]["target_element_id"] == command["segment"]["locked_target_id"] == 271,
          "wrong command")
    for receipt in (sent, terminal, observed):
        bridge.check(receipt, command)
    check(nav["request_id"] == task["request_id"] == sent["request_id"] == terminal["request_id"]
          == trace["request_id"] == outcome["raw_event"]["request_id"]
          and terminal["transport_feedback"] == outcome["raw_event"]
          and trace["map_sha256"] == digest(files["03_navigation/map.npz"]), "wrong request or map")
    check(files["03_navigation/g1_request.jsonl"].splitlines() ==
          next(b for k, b in files.items() if k.endswith("/g1_619_calls.jsonl")).splitlines()[233:262],
          "shared log mismatch")
    evidence, = verdict["evidence"]
    check(observed == node("observation_input") and digest(files[NODE + "observation.json"])
          == evidence["metadata"]["sha256"], "observation mismatch")
    replay = adapters.verify_result(command, dispatch, observed, evidence, bridge.G1FieldExecutor,
                                    bridge.FieldObserver, adapters.ArrivalVerifier())
    check(replay == verdict == nav["v4_stop"]["detail"] and verdict["conclusion"] == "uncertain"
          and observed["robot_region_id"] is None and observed["near_object_ids"] is None, "verdict mismatch")
    goal = task["data"]["goal"]
    target = [goal[k] for k in ("g_x", "g_y", "g_yaw")]
    result = terminal["transport_feedback"]["data"]["result"]
    pose = result["final_pose"]["pose"]
    q = pose["orientation"]
    check(q["x"] == q["y"] == 0 and math.isclose(math.hypot(q["z"], q["w"]), 1), "nonplanar pose")
    end = [pose["position"]["x"], pose["position"]["y"], 2 * math.atan2(q["z"], q["w"])]
    check(target == sent["approved_pose_xy_yaw"] and all(math.isclose(x, y) for x, y in
          zip(end, trace["trajectory"][-1], strict=True)), "pose mismatch")
    distances = [math.dist(p[:2], target[:2]) for p in trace["trajectory"]]
    check(math.isclose(distances[-1], result["internal_error"], abs_tol=1e-6), "error mismatch")
    return dict(request=task["request_id"], command=command["command_id"], controller=result["reason"],
                target=target, terminal=end, position_error_m=distances[-1], pos_tol_m=goal["pos_tol"],
                yaw_error_rad=abs(math.remainder(end[2] - target[2], math.tau)), yaw_tol_rad=goal["yaw_tol"],
                samples=len(distances), within_pos_tol=sum(d <= goal["pos_tol"] for d in distances),
                closest_m=min(distances), physical_stop_confirmed=dispatch["physical_stop_confirmed"],
                independent_arrival=terminal["physical_arrival_independently_verified"],
                observation_delay_s=observed["observed_at"] - dispatch["action_finished_at"],
                verdict=replay["conclusion"], reason=replay["reason"])


def replay_search(files, job, summary, hypothesis, work):
    from embodied_pipeline.ui import cable_area_619 as area, hume_field_session, navigation_plot, v5_task_route

    data = job["scene"]
    blobs = [files[UI + "scene/" + name + ".json"] for name in ("scene_graph", "scene_graph_edges", "scene_metadata")]
    scene = TableScene.from_json(*blobs, floor_z_m=0, min_table_height_m=.3)
    hashes = dict(zip(("graph_hash", "edges_hash", "metadata_hash"), map(digest, blobs)))
    check(scene.digest == D3 and hashes == summary["scene_identity"] == job["scene_identity"] == data["hashes"]
          and data["nodes"] == json.loads(blobs[0]) and data["edges"] == json.loads(blobs[1]), "scene mismatch")
    source = dict(nodes=data["nodes"], metadata=json.loads(blobs[2]), **hashes)
    grid_path = work / "map.npz"
    grid_path.write_bytes(files["03_navigation/map.npz"])
    grid = navigation_plot.Grid(grid_path)
    check(grid.sha256 == area.GRID_SHA and hashes["graph_hash"] == area.REVIEWED_619_GRAPH
          and list(area.BOUNDS) == summary["search_map_review"]["cable_station_bounds_xy"], "grid mismatch")
    # Reconstruct the pinned inventory predicate only. Never import code from the received package.
    regions = {a["object_id"]: a["region_id"] for a in data["overlay"]["object_region_index"]
               if a["status"] == "assigned"}
    Anchor = namedtuple("Anchor", "id label region")
    nodes = {n["id"]: n for n in data["nodes"] if n.get("active", True) and n["id"] in regions}
    tables = [Anchor(i, n["object_tag"], regions[i]) for i, n in nodes.items()
              if n["object_tag"].strip().lower() in {"table", "table top", "table surface"}]
    search = SimpleNamespace(Anchor=Anchor, inventory=lambda _: (regions, tables, []))
    instruction = summary["task_instruction"]
    route = v5_task_route.classify(instruction, source)
    check(route["route"] == "bowl_open" and summary["search_scope"] == "open", "unexpected search route")
    opened, base, review = v5_task_route.search_scene(data, route["route"])
    initial = base(opened, search)[1]
    inventory = area.restricted_inventory(base, source, grid)
    eligible = inventory(opened, search)[1]
    anchors = hypothesis["selection"]["observation_sent"]["known_inspectable_anchors"]
    captions = {n["id"]: n["caption"] for n in opened["nodes"]}
    check([(a.id, a.label, a.region, captions[a.id]) for a in eligible] ==
          [(a["source_id"], a["label"], a["region"], a["description"]) for a in anchors], "inventory mismatch")
    filtered = area.restricted_inventory(None, source, grid)(data, search)[1]
    local = [t["table_id"] for t in scene.ground("find a bowl on the table")["candidates"]]
    ring = list(area.space.ring_candidates(nodes[179], area.MIN_CLEARANCE_M))
    inside = [p for p in ring if area.contains(p["x"], p["y"], area.space.FOOTPRINT_RADIUS_M)]
    # Only the correlated stopped navigation may be replayed. Never wait for or synthesize a new observation.
    row, = summary["rounds"]
    nav = row["navigation"]
    check(nav["status"] == "stopped" and nav["v4_conclusion"] == "uncertain", "not a stopped visit")

    def recorded_navigation(directory, anchor, room):
        check(anchor.id == row["anchor_id"] == 271 and directory.name == row["hypothesis_id"], "wrong anchor")
        return nav

    policy = SimpleNamespace(generator=SimpleNamespace(replaced=hypothesis["language_goal_replacements"]),
                             propose=lambda *_: hypothesis["selection"])
    model = SimpleNamespace(positive_plan=lambda: hypothesis["model"])
    host = hume_field_session.FieldSearch(work / summary["session_id"], opened, job["start_region"],
                                         job["scope_basis"], policy, {"backend": "recorded"},
                                         dict(search=search, model=model), recorded_navigation,
                                         task_instruction=instruction, limit=summary["round_limit"],
                                         scope="open", inventory=inventory, map_review=review, surface_timeout=0)
    result = host.run()
    check(all(result[k] == summary[k] for k in ("anchors_offered", "stop", "status", "binding",
                                                "supporting_surface", "physical_result_verified")),
          "different host result")
    check(nodes[271] == json.loads(files["04_ID271/node_271.json"]), "wrong mapping node")
    return dict(scene_digest=scene.digest, grid=grid.sha256, initial=len(initial), offered=len(eligible),
                centers_in_bounds=sum(area.contains(*nodes[a.id]["bbox_center"][:2]) for a in initial),
                table_candidates=[a.id for a in tables], table_eligible=[a.id for a in filtered],
                local_table_candidates=local, local_in_open=sorted(set(local) & {a.id for a in eligible}),
                ring_179=len(ring), inside_179=len(inside),
                clear_179=sum(area.space.point_check(grid, p)["free"] for p in inside),
                status=result["status"], stage=result["stop"]["stage"], binding=result["binding"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(offline)
    check_checkout(args.checkout)
    files, verified = load(args.zip)
    summary = json.loads(files[HUME + "summary.json"])
    hypothesis = json.loads(files[HUME + "hypothesis-01/hypothesis.json"])
    job = json.loads(files[UI + "v4_job.json"])
    with TemporaryDirectory() as temp:
        result = dict(checkout=V5, verified=verified, historical=proposal(files, summary, hypothesis),
                      navigation=navigation(files, job, summary["rounds"][0]["navigation"]),
                      replay=replay_search(files, job, summary, hypothesis, Path(temp)), new_model_calls=0)
    check_checkout(args.checkout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(args.out)


if __name__ == "__main__":
    main()
