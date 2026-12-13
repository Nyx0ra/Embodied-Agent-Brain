"""Offline host contract replay. See docs/verification/2026-12-12-619-v5-integration.md."""
import argparse
import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from primitive_vla.planning import Decision

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TOOL, TableSearch, TableStation
from scene_memory.v5_table_search import replay_table_search
from scripts.v5_table_fixtures import navigation, observation

V5 = "48426ab96828336ad02ca56121a010f17564fc4c"
D3 = "b50201336d4fe5087a40783300c87eb95e101d9e46b37bf891bb67f472699f1d"
GOAL = "帮我找一个在桌子上的碗"


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("network disabled for replay")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_checkout(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    check(git("rev-parse", "HEAD") == V5 and not git("status", "--porcelain"), "expected clean V5 " + V5)
    spec = find_spec("embodied_pipeline")
    check(spec and [Path(p).resolve() for p in spec.submodule_search_locations] ==
          [root.resolve() / "embodied_pipeline"], "put the pinned checkout on PYTHONPATH")


def scene_input(source):
    options = dict(floor_z_m=0, min_table_height_m=.3)
    if source:
        scene = TableScene.load(source, **options)
        check(scene.digest == D3, "expected the original 619 D3 triplet")
        return scene
    nodes = [dict(id=i, object_tag="table", bbox_center=[j, 1, height], bbox_extent=[1, 1, 2 * height])
             for j, (i, height) in enumerate([(85, .4), (130, .04), (179, .4), (188, .4)])]
    meta = dict(scene_id="fixture", coordinate_frame="fixture", up_axis="z", unit="metre")
    return TableScene.from_json(json.dumps(nodes).encode(), b"[]", json.dumps(meta).encode(), **options)


class StateReader:
    """Controlled planner. Stop at the next planning context after the native tool call."""

    def __init__(self, goal=GOAL):
        self.goal = goal

    async def decide(self, context):
        if not self.requested:
            self.requested = True
            return Decision("call_tool", {"name": TOOL, "arguments": {}})
        self.received.set_result(context.data["last_result"])
        await asyncio.Future()  # interrupted by TaskService.pause

    async def read(self, service, sid=None):
        self.requested = False
        self.received = asyncio.get_running_loop().create_future()
        if sid is None:
            session = service.start(self.goal, "fixture-g1", "fixture", allowed_tools=(TOOL,))
        else:
            service.resume(sid)
            session = service.agent.sessions[sid]
        try:
            result = await asyncio.wait_for(self.received, 10)
        finally:
            await service.pause(session.id)
        check(result.get("status") == "completed", f"missing Agent tool result: {result}")
        return session, result["result"]["payload"]


class FixturePolicy:
    generator = SimpleNamespace(replaced=())

    def __init__(self, advice):
        self.advice, self.rows = advice, []

    def propose(self, target, room, anchors, history, hops):
        check(target == "bowl" and list(history) == self.rows, "feedback/history mismatch")
        untried = [a.id for a in anchors if a.id in hops and a.id not in dict(history)]
        if untried:
            preferred = self.advice["table_id"]
            return {"anchor_id": preferred if preferred in untried else untried[0]}

    def feedback(self, entry):
        self.rows.append((entry["anchor_id"], entry["conclusion"]))


def inventory(data, search):
    # Simulate a host restriction. 188 is withheld, 130 must fail local geometry.
    regions = {a["object_id"]: a["region_id"] for a in data["overlay"]["object_region_index"]}
    anchors = [SimpleNamespace(id=n["id"], label=n["object_tag"], region=regions[n["id"]])
               for n in data["nodes"] if n["id"] in (85, 130, 179)]
    return regions, anchors, []


async def run_case(folder, scene, host, hume, *, sid=None, fault=None):
    reader = StateReader()
    service = build_task_service(reader, folder / "memory")
    stations = [TableStation(i, (x, 1., 0.), .04, .1, f"fixture-view-{i}", scene.digest,
                             "fixture-grid", scene.coordinate_frame, "fixture-coverage")
                for x, i in enumerate((85, 179, 188))]
    search = TableSearch(service.agent, scene, max_visits=3, stations=stations,
                         map_version="fixture-grid", control_session=lambda _: "fixture-control")
    try:
        session, before = await reader.read(service, sid)
        policy = FixturePolicy(before["next_observation"])
        sequence = 3 - before["visits_remaining"]

        def read_nav(directory, anchor, room):
            nonlocal sequence
            sequence += 1
            return navigation(hume, directory, anchor, room, station=search.stations[anchor.id],
                              robot_id=session.robot_id, graph_hash=host["data"]["hashes"]["graph_hash"],
                              seq=sequence)

        def read_observation(scope, station):
            if fault == "interrupted":
                raise OSError("fixture interruption after reservation")
            packet = observation(scope, station, seen=station.table_id == 179,
                                 coverage="full" if station.table_id == 85 else "partial")
            if fault == "stale" and station.table_id == 179:
                del packet["capture"]["exposure"]
            return packet

        out = folder / ("resume" if sid else "initial")
        try:
            report = replay_table_search(search, session, **host, out=out, policy=policy,
                                         describe={"backend": "fixture"}, camera_session="fixture-camera",
                                         read_navigation=read_nav, read_observation=read_observation)
        except ValueError as exc:
            check(str(exc) == "no new inspection: " + before["search_status"] and not out.exists()
                  and sequence == 3 - before["visits_remaining"], "unexpected replay rejection")
            return dict(blocked=before["search_status"], advice=before["next_observation"],
                        remaining=before["visits_remaining"], pending=before["pending"])
        _, after = await reader.read(service, session.id)
        check(report["synthetic"] and report["binding"] is None and not report["physical_result_verified"]
              and not after["allows_3d_object_binding"] and not service.agent.ledgers, "unexpected execution")
        check(report["round_limit"] == before["visits_remaining"] and 3 - sequence == after["visits_remaining"],
              "visit budget mismatch")
        if policy.rows:
            check(report["rounds"][-1]["observation_id"] == after["latest_review"]["hypothesis_id"]
                  and policy.rows[-1][1] == after["latest_review"]["hume_status"], "unpaired feedback")
        return dict(session=session.id, task=session.task_id, status=report["status"],
                    offered=[a["anchor_id"] for a in report["anchors_offered"]], feedback=policy.rows,
                    answer=report["supporting_surface"], remaining=after["visits_remaining"],
                    search_status=after["search_status"], advice=after["next_observation"], pending=after["pending"])
    finally:
        await service.close()


async def replay(out, scene, hume, host):
    direct = await run_case(out / "direct", scene, host, hume)
    check(direct["status"] == "completed" and direct["feedback"] == [(85, "failure"), (179, "success")]
          and direct["answer"]["anchor_id"] == 179 and direct["advice"]["action"] == "report_sighting",
          f"direct path failed: {direct}")
    done = await run_case(out / "direct", scene, host, hume, sid=direct["session"])
    check(done["blocked"] == "found_at_visit" and done["advice"]["reason"] == "historical_sighting",
          "restart treated a sighting as live")
    stale = await run_case(out / "retry", scene, host, hume, fault="stale")
    check(stale["feedback"] == [(85, "failure"), (179, "uncertain")] and stale["status"] == "stopped"
          and stale["answer"] is None and stale["advice"]["action"] == "request_fresh_frame", "stale accepted")
    retry = await run_case(out / "retry", scene, host, hume, sid=stale["session"])
    check(retry["task"] == stale["task"] and retry["offered"] == [179] and retry["status"] == "completed"
          and retry["feedback"] == [(179, "success")] and retry["remaining"] == 0, "recovery failed")
    failed = await run_case(out / "pending", scene, host, hume, fault="interrupted")
    check(failed["status"] == "error" and len(failed["pending"]) == 1 and not failed["feedback"],
          "interruption lost")
    pending = await run_case(out / "pending", scene, host, hume, sid=failed["session"])
    check(pending["blocked"] == "awaiting_evidence" and pending["pending"] == failed["pending"]
          and pending["remaining"] == 2, "pending replayed")
    return dict(direct=direct, after_success=done, stale=stale, retry=retry, interrupted=failed, pending=pending)


def main(runner):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="original 619 D3 ZIP or directory (default synthetic)")
    args = parser.parse_args()
    for key in ("OPENAI_API_KEY", "QWEN_API_KEY", "DASHSCOPE_API_KEY"):
        os.environ.pop(key, None)
    sys.addaudithook(offline)
    check_checkout(args.checkout)
    from embodied_pipeline.ui import field_backend, hume_field_session as hume, v4_field_runner, v5_task_route

    scene = scene_input(args.scene)
    with TemporaryDirectory() as temp:
        for name, raw in zip(("scene_graph", "scene_graph_edges", "scene_metadata"),
                             (scene.nodes, scene.edges, scene.metadata)):
            (Path(temp) / (name + ".json")).write_bytes(raw)
        source = field_backend.load_scene(temp)
        route = v5_task_route.classify(GOAL, source)
        data, start, basis = v4_field_runner.scene_for_run(source, declared_single=True)
        data, original, review = v5_task_route.search_scene(data, route["route"])
        check(original is None and review is None, "unexpected V5 inventory override")
    model = SimpleNamespace(INITIAL="fixture", positive_plan=lambda: "fixture", advance=lambda *_: "fixture")
    host = dict(field_search=hume.FieldSearch, data=data, start=start, basis=basis, route=route,
                v5=dict(search=None, model=model), inventory=inventory)
    args.out.mkdir(parents=True, exist_ok=False)
    cases = runner.run(replay(args.out, scene, hume, host))
    result = dict(checkout=V5, original_scene=bool(args.scene), scene_digest=scene.digest, route=route,
                  synthetic=["inventory", "policy", "belief", "stations", "receipts", "pixels", "judgments"],
                  physical_result_verified=False, model_calls=0, **cases)
    check_checkout(args.checkout)
    (args.out / "replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("offline contract passed", args.out / "replay.json")


if __name__ == "__main__":
    # Windows asyncio builds its internal loopback socket pair during initialization.
    with asyncio.Runner() as runner:
        main(runner)
