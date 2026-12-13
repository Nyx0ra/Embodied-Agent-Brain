"""Real local JPEG inference in isolated native sessions, plus a frozen stress-test replay."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from primitive_vla.planning import Decision
from scene_memory.adaptive_observation import recognition_need
from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch, TableStation, TOOL
from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA
from scripts.evaluate_619_bowl_pixels import REPORT
from scripts.replay_619_v5 import check, offline


def frozen(path, expected):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == expected, "unexpected replay input")
    return json.loads(data)


def fixture(tool, session, rgb):
    scope = tool.begin_visit(session, 9, nav_request_id="fixture-nav", camera_session="fixture-cam")
    digest = sha256(rgb).hexdigest()
    exposure = dict(source_ref="fixture-clock", session="fixture-cam", frame_id=1, stop_record_id="stop",
                    clock_id="test", stop_clock_id="test", exposure_start_ms=200, settled_by_ms=175,
                    buffer_refreshed=True, image_sha256=digest)
    return dict(hypothesis_id=scope["hypothesis_id"], rgb=rgb,
                navigation=dict(scope=scope, source_ref="fixture-nav", status="arrived",
                                final_pose=dict(x=1., y=2., yaw=0.)),
                stop=dict(scope=scope, source_ref="fixture-stop", standstill=True,
                          stop_record_id="stop", received_ns=1),
                capture=dict(scope=scope, source_ref="fixture-camera", stop_record_id="stop",
                             requested_ns=2, call_id="fixture-observe",
                             meta=dict(session="fixture-cam", frame_id=1, device_timestamp_ms=198,
                                       producer_age_s=.05), image_sha256=digest, exposure=exposure))


async def native(folder, detector, rgb, expected):
    service = build_task_service(None, folder)
    try:
        node = dict(id=9, object_tag="table", bbox_center=[1, 2, .4], bbox_extent=[1, 1, .8])
        meta = dict(scene_id="fixture", coordinate_frame="map", up_axis="z", unit="metre")
        scene = TableScene.from_json(json.dumps([node]).encode(), b"[]", json.dumps(meta).encode(),
                                     floor_z_m=0, min_table_height_m=.3)
        station = TableStation(9, (1, 2, 0), .05, .1, "fixture", scene.digest, "grid", "map", "coverage/1")
        agent = service.agent
        tool = TableSearch(agent, scene, max_visits=2, map_version="grid", stations=[station],
                           control_session=lambda _: "fixture", surface_priority=True, appearance=detector,
                           observation_requests=True, adaptive_observation=True)
        session = agent.create_session("帮我找一个在桌子上的碗", "fixture-g1", "fixture")
        reads = set()

        async def read():
            call = Decision("call_tool", {"name": TOOL, "arguments": {}})
            result = await agent._dispatch(session, call, 0, 5)
            check(result["status"] == "completed", "native read failed")
            reads.add(result["call_id"])
            return result["result"]["payload"]
        first = await read()
        args = fixture(tool, session, rgb)
        check(tool.progress(session)["observation_request"] is None, "pending observation leaked")
        report = tool.record_visit(session, **args)
        state = await read()
        req = state["observation_request"]
        v = report["visual"]
        check(v["output_sha256"] == expected["output_sha256"] and v["status"] == expected["status"]
              and v["reason"] == expected["reason"] and v["image_sha256"] == sha256(rgb).hexdigest(),
              "detector drift")
        check(state["visits_remaining"] == 1 and state["search_status"] == "observation_required"
              and report["verdict"] == "uncertain" and not agent.ledgers
              and len(reads) == 2 and set(agent.router.calls) == reads,
              f"unexpected state {state['visits_remaining']} {state['search_status']} {report['verdict']} "
              f"{len(agent.ledgers)} ledgers {len(agent.router.calls)} calls")
        check(req and req["recognition_feedback"]["priority"] == recognition_need(v)
              and req["recognition_feedback"]["image_sha256"] == v["image_sha256"]
              and req["binding_record_id"] == first["observation_request"]["binding_record_id"],
              "missing current feedback")
        tool.control_session = lambda _: "changed"
        check(tool.progress(session)["observation_request"] is None, "stale feedback reused")
        return dict(initial=first["observation_request"], request=req, native_advice=state["next_observation"],
                    status=v["status"], reason=v["reason"], output_sha256=v["output_sha256"],
                    remaining=state["visits_remaining"], verdict=report["verdict"])
    finally:
        await service.close()


def paired(cases):
    """Only the first prediction chooses the intervention. Labels enter after choice."""
    index = {(c["frame"], c["width_bin"], c["side"], c["fraction"]): c
             for c in cases if c["natural"] is None}
    larger = {24: 48, 48: 72, 72: 96, 96: "native"}
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
    rows = []
    for (frame, width, side, fraction), item in index.items():
        if width not in larger or side not in opposite:
            continue
        priority = recognition_need(item["result"])
        action = {"detail": "enlarge", "alternate_view": "change_side", "coverage": "change_side"}.get(priority)
        row = dict(source=item["raw"], frame=frame, width=width, side=side, fraction=fraction,
                   priority=priority, action=action, first=item["unique_at_roi"])
        if action:
            candidates = dict(enlarge=index[frame, larger[width], side, fraction],
                              change_side=index[frame, width, opposite[side], fraction])
            row["followups"] = {k: dict(raw=v["raw"], hit=v["unique_at_roi"], status=v["result"]["status"])
                                for k, v in candidates.items()}
            row["adaptive_hit"] = candidates[action]["unique_at_roi"]
        rows.append(row)
    check(len(rows) == 72, "incomplete paired replay")
    return rows


async def run(args):
    sys.addaudithook(offline)
    source = args.root/"2026-12-12_619_v5/semantic_vision"
    stress = frozen(args.root/"2026-12-13_619_target_visibility/cpu/pixels.json",
                    "b373d048c19cf9d1c082305d82386fab186c8dcbf04a89a70c9cd4aeb2e0e0c6")
    detector = TabletopDetector(args.model)
    results = {}
    for group, sha, numbers in [
            ("household", REPORT, (1, 3, 11, 12, 13, 14)),
            ("m3", "0ccfa9b4bed5b4240505a69694717ede2ce0aa75974d4e84804d5de73b02c281", (14, 15, 19))]:
        data = frozen(source/group/"report.json", sha)
        for n in numbers:
            record = data["frames"][n-1]
            rgb = (source/group/record["image"]).read_bytes()
            check(sha256(rgb).hexdigest() == record["image_sha256"], "image changed")
            with TemporaryDirectory() as folder:
                results[f"{group}/{n}"] = await native(Path(folder), detector, rgb, record["results"]["bowl"])
    with args.out.open("x", encoding="utf8") as out:
        json.dump(dict(scope="real images, synthetic receipts, no physical results", model=MODEL_SHA,
                       native=results, paired=paired(stress["cases"])), out, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
