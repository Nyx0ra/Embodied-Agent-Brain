"""Offline intake of the 12/12 full scene. Probe state reads only, never bind a robot map."""
import argparse
import asyncio
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from core.structured_output import strict_json
from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch
from scripts.audit_619_hume_271 import HUME, UI, digest, load
from scripts.replay_619_v5 import StateReader, check, offline


PACKAGE_SHA = "165b27b6550b1545b34e2d8286a2bd56176040927b6999ee56e800f9563c289f"
HEIGHT = dict(floor_z_m=0, min_table_height_m=.3)


def read_package(path):
    raw = path.read_bytes()
    check(digest(raw) == PACKAGE_SHA, "unexpected full-scene package")
    with ZipFile(BytesIO(raw)) as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
        manifest = members.pop("SHA256SUMS").decode().splitlines()
        expected = {name: h for h, name in (r.split("  ", 1) for r in manifest)}
        check(len(members) == len(manifest) == len(archive.namelist())-1
              and expected == {n: digest(b) for n, b in members.items()}, "bad member digest or duplicate")
    return members


def tabletop_pixels(members, root, ids):
    """Independently check the two earlier table patches against the October input."""
    header, body = members["results/semantic_cloud.ply"].split(b"end_header\n", 1)
    check(b"format binary_little_endian" in header and b"element vertex 307977\n" in header,
          "wrong PLY layout")
    points = np.frombuffer(body, dtype=[("xyz", "<f8", 3), ("rgb", "u1", 3), ("id", "<u2"),
                                       ("class", "<u2"), ("source", "u1"), ("quality", "u1")])
    with np.load(BytesIO(members["results/evidence.npz"]), allow_pickle=False) as evidence:
        check(np.array_equal(points["id"], evidence["object_id"]) and
              np.array_equal(points["source"], evidence["source"]), "PLY order mismatch")
        uvf = evidence["uv_frame"].astype(int)
    manifest = strict_json((root/"manifest.json").read_bytes())
    K = np.array(manifest["camera"]["K_undistorted"])
    poses = np.loadtxt(root/"traj.txt").reshape(-1, 4, 4)
    check(len(poses) == len(manifest["frames"]) == 483 and
          b"png_depth_scale: 1000.0" in (root/"replica_config.yaml").read_bytes(), "wrong D3 sequence")
    tables = {}
    for key in ids:
        select = points["id"] == key
        table = points[select]
        u, v, frame = uvf[select].T
        check(len(table) and (table["source"] == 2).all() and (frame < len(poses)).all()
              and (frame >= 0).all() and (u >= 0).all() and (v >= 0).all(), "bad table provenance")
        errors = []
        for i in np.unique(frame):
            hit = frame == i
            x, y = u[hit], v[hit]
            pose = poses[i]
            check(manifest["frames"][i]["index"] == i, "view mismatch")

            def pixels(name, ext):
                with Image.open(root/"results"/f"{name}{i:06}.{ext}") as image:
                    check(image.size == (1280, 960), "changed image dimensions")
                    return np.asarray(image)[y, x]

            depth = pixels("depth", "png") / 1000
            check(np.all((depth > 0) & (depth <= manifest["max_depth_m"])) and
                  not pixels("mask", "png").any() and np.array_equal(pixels("frame", "jpg"), table["rgb"][hit]),
                  "invalid source depth, mask or colour")
            rays = np.linalg.inv(K) @ np.vstack((x, y, np.ones(len(x))))
            xyz = (pose[:3, :3] @ rays * depth).T + pose[:3, 3]
            errors.append(float(np.abs(xyz-table["xyz"][hit]).max()))
        check(max(errors) < 1e-8, "table pixels disagree with October geometry")
        tables[key] = dict(samples=len(table), frames=np.unique(frame).tolist(), max_axis_error_m=max(errors),
                           quality_low_two_bits=Counter((table["quality"] & 3).tolist()))
    return dict(sequence=Path(manifest["source_keyframes"]).name, tables=tables)


def experiment(nodes, edges, frame, pool, *, map_completeness):
    # Region membership and field metadata did not ship with these edited graphs.
    # The diagnostic scene must never collide with the field scene or its ledger.
    if map_completeness:
        data = strict_json(nodes)
        for node in data:
            flag = node.get("evidence", {}).get("complete_object")
            if flag is False:
                check(node.get("is_complete_object", False) is False, "conflicting completeness")
                node["is_complete_object"] = False
        nodes = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    meta = dict(scene_id="offline-only-" + digest(nodes), coordinate_frame=frame, up_axis="z",
                unit="metre", edges_are_verified=False)
    scene = TableScene.from_json(nodes, edges, json.dumps(meta).encode(), **HEIGHT)
    anchors = [dict(anchor_id=k, label=pool["open_tether_labels"][str(k)], region="offline-unspecified")
               for k in pool["open_tether"]]
    return scene, anchors


async def state(scene, anchors, summary, parts=()):
    reader = StateReader(summary["task_instruction"])
    with TemporaryDirectory() as folder:
        service = build_task_service(reader, Path(folder)/"memory")
        try:
            tool = TableSearch(service.agent, scene, max_visits=summary["round_limit"],
                               map_version="offline-no-grid",
                               open_inventory=dict(anchors=anchors, parts=parts,
                                                   scene_sha256=digest(("fixture:"+scene.digest).encode())))
            session, view = await reader.read(service)
            rows = tool.open_search.reviews()
            check(view["eligible_ids"] == list(tool.open_search.proposal_inputs(session))
                  == [r["anchor_id"] for r in rows if r["eligible"]], "Agent eligibility mismatch")
            return dict(scene_digest=scene.digest, counts=Counter(r["reason"] for r in rows),
                        eligible=view["eligible_ids"], review_only=view["parent_review_only"], rows=rows)
        finally:
            await service.close()


async def audit(package, history, rgbd):
    members = read_package(package)
    field, provenance = load(history)
    summary = strict_json(field[HUME+"summary.json"])
    replay = strict_json(members["results/hume_replay.json"])
    recorded, pools = replay["recorded_20261211_1609"], replay["pools"]
    nodes, edges, metadata = [field[UI+"scene/"+name+".json"]
                              for name in ("scene_graph", "scene_graph_edges", "scene_metadata")]
    check(nodes == members["original/scene_graph.json"] and edges == members["original/scene_graph_edges.json"]
          and digest(nodes) == recorded["source_graph"] and recorded["grid"] == digest(field["03_navigation/map.npz"])
          and recorded["search_sha256"] == digest(field["06_inputs/v5/search.py"]), "historical input mismatch")
    anchors = summary["anchors_offered"]
    check([(a["anchor_id"], a["label"]) for a in anchors] ==
          [(k, pools["recorded"]["open_tether_labels"][str(k)]) for k in pools["recorded"]["open_tether"]],
          "historical inventory differs")
    original = TableScene.from_json(nodes, edges, metadata, **HEIGHT)
    part = dict(scene_digest=original.digest, source_ref="04_ID271/object_271.json",
                record=strict_json(field["04_ID271/object_271.json"]))
    cases = dict(recorded=await state(original, anchors, summary, [part]))
    for name, folder in (("prior", "prior_tables"), ("checked", "second_results"), ("full", "results")):
        graph, relations = (members[f"{folder}/{item}.json"] for item in ("scene_graph", "scene_graph_edges"))
        pool = pools[name]
        scene, offered = experiment(graph, relations, original.coordinate_frame, pool, map_completeness=False)
        cases[name] = await state(scene, offered, summary)
    graph, relations = members["results/scene_graph.json"], members["results/scene_graph_edges.json"]
    pool = pools["full"]
    mapped, offered = experiment(graph, relations, original.coordinate_frame, pool, map_completeness=True)
    cases["full_explicit_incomplete"] = await state(mapped, offered, summary)
    labels = pool["open_tether_labels"]
    floors = [k for k in pool["open_tether"] if "floor" in labels[str(k)].casefold()]
    check(floors == pool["floor_labels_in_open"] and
          [k for k in pool["open_tether"] if k not in floors] == pool["open_excluding_floor_labels"],
          "floor comparison differs")
    check(all(n["deployable"] is False and n["current_pose_verified"] is False for n in strict_json(graph)),
          "expected experimental nodes")
    return dict(scope="Agent state only; no V5 planning, grid binding, robot or physical outcome",
                fixtures="isolated identities and map version; edited scenes use diagnostic metadata and region",
                package_sha256=PACKAGE_SHA, checked_files=len(members), history=provenance,
                full_graph_sha256=digest(graph), reported_tables=replay["tables"]["full"],
                reported_open_ids=pool["open_tether"], floor_substring_ids=floors, cases=cases,
                geometry=tabletop_pixels(members, rgbd, (373, 374)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "history", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--rgbd", type=Path, default=Path("data/handover/d3_619_v1/rgbd_conceptgraphs"))
    args = parser.parse_args()
    # Windows creates a loopback socket pair during event-loop construction.
    with asyncio.Runner() as runner:
        sys.addaudithook(offline)
        report = runner.run(audit(args.package, args.history, args.rgbd))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as dst:
        dst.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    for k, v in report["cases"].items():
        print(k, v["counts"])
