"""Offline counterfactual eligibility and independent intake of the original 16:09 failure."""
import argparse
import asyncio
from collections import namedtuple
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch
from scripts.audit_619_hume_271 import HUME, NODE, NAV, UI, digest, load, navigation, proposal
from scripts.replay_619_v5 import V5, StateReader, check, check_checkout, offline


def inputs(files):
    summary = json.loads(files[HUME + "summary.json"])
    hypothesis = json.loads(files[HUME + "hypothesis-01/hypothesis.json"])
    proposal(files, summary, hypothesis)
    job = json.loads(files[UI + "v4_job.json"])
    row, = summary["rounds"]
    nav = row["navigation"]
    navigation(files, job, nav)
    blobs = [files[UI + "scene/" + name + ".json"] for name in ("scene_graph", "scene_graph_edges", "scene_metadata")]
    scene = TableScene.from_json(*blobs, floor_z_m=0, min_table_height_m=.3)
    evidence = {k: json.loads(files[NODE + k + ".json"]) for k in ("sent", "terminal", "observation", "verdict")}
    evidence.update(task=json.loads(files[NAV + "task.json"]), dispatch=json.loads(files[NODE + "dispatch_record.json"]))
    scope = dict(session_id=summary["session_id"], hypothesis_id=row["hypothesis_id"], anchor_id=row["anchor_id"],
                 region=row["region_id"], request_id=nav["request_id"], v4_session=nav["v4_session"],
                 command_id=nav["command_id"], scene_sha256=evidence["sent"]["scene_sha256"],
                 coordinate_frame=scene.coordinate_frame, graph_hash=digest(blobs[0]),
                 map_version=digest(files["03_navigation/map.npz"]))
    part = dict(scene_digest=scene.digest, source_ref="04_ID271/object_271.json",
                record=json.loads(files["04_ID271/object_271.json"]))
    config = dict(anchors=summary["anchors_offered"], scene_sha256=scope["scene_sha256"], parts=[part])
    return scene, config, scope, evidence, summary, job


def probe_v5(search, session, job, scope, config):
    from embodied_pipeline.ui import hume_field_session as hume, v5_task_route

    source = job["scene"]
    route = v5_task_route.classify(session.goal, dict(nodes=source["nodes"], **source["hashes"]))
    reviewed, _, review = v5_task_route.search_scene(source, route["route"])
    # Use the exact previously audited post-cable inventory. Do not widen to all graph nodes.
    Anchor = namedtuple("Anchor", "id label region")
    anchors = [Anchor(a["anchor_id"], a["label"], a["region"]) for a in config["anchors"]]
    descriptions, inventory = search.v5_inputs(
        session, route=route, source=source, map_version=scope["map_version"],
        inventory=lambda *_: ({a.id: a.region for a in anchors}, anchors, []))
    seen = []

    def probe(target, room, offered, history, hops):
        seen.extend(a.id for a in offered)
        check(target == "bowl" and seen == list(descriptions) and set(hops) == set(seen), "proposal mismatch")
        # There is no model response for these changed inputs. Don't make up a new selection.
        return {"declined": True, "reason": "offline_inventory_probe_only"}

    def reject_motion(*args, **kwargs):
        raise AssertionError("no dispatch in inventory probe")

    with TemporaryDirectory() as tmp:
        result = hume.FieldSearch(Path(tmp) / "probe", reviewed, job["start_region"], job["scope_basis"],
                                  SimpleNamespace(propose=probe, descriptions=descriptions), dict(backend="probe"),
                                  dict(search=None, model=None), reject_motion, task_instruction=session.goal,
                                  scope="open", inventory=inventory, map_review=review, surface_timeout=0).run()
        check(result["status"] == "stopped" and seen and not result["rounds"], "unexpected probe outcome")
    check(scope["anchor_id"] not in seen, "recorded anchor still eligible")
    try:
        search.begin_visit(session, scope)
    except ValueError as exc:
        check(str(exc) == "no eligible open visit", "wrong proposal refusal")
    else:
        raise AssertionError("withheld proposal accepted")
    return descriptions


async def run(files, out, *, surface_priority=False):
    scene, config, scope, evidence, summary, job = inputs(files)
    reader = StateReader(summary["task_instruction"])

    def create():
        service = build_task_service(reader, out / "memory")
        tool = TableSearch(service.agent, scene, max_visits=summary["round_limit"],
                           map_version=scope["map_version"], open_inventory=config, surface_priority=surface_priority)
        return service, tool.open_search

    service, search = create()
    try:
        session, before = await reader.read(service)
        descriptions = probe_v5(search, session, job, scope, config)
        check(list(descriptions) == before["eligible_ids"], "Agent and V5 disagree")
        # Ingest the actual historical failure separately, even though the new rule would withhold it.
        visit = search.begin_visit(session, scope, stopped_history=evidence)
        _, after = await reader.read(service, session.id)
        check(after["pending"] == [visit] and after["search_status"] == "arrival_unresolved"
              and not after["eligible_ids"] and not after["outcomes"], "failure lost or turned into absence")
    finally:
        await service.close()

    service, search = create()
    try:
        reopened, recovered = await reader.read(service, session.id)
        check(after == recovered and reopened.task_id == session.task_id and not search.proposal_inputs(reopened)
              and recovered["visits_remaining"] == before["visits_remaining"] - 1, "changed on recovery")
        check(search.record_arrival(reopened, visit, evidence) == recovered["latest_arrival"]
              and search.progress(reopened) == recovered, "non-idempotent receipt")
        return dict(task=summary["task_instruction"], source_session=summary["session_id"],
                    policy_descriptions=descriptions, inventory=search.reviews(), initial_context=before,
                    historical_reopen=recovered, new_model_calls=0, new_navigation_calls=0,
                    new_selection=None, physical_result_verified=False, checkout=V5)
    finally:
        await service.close()


def main(runner):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--surface-priority", action="store_true",
                        help="Offer the first available surface tier instead of the historical flat list.")
    args = parser.parse_args()
    sys.addaudithook(offline)
    check_checkout(args.checkout)
    files, verified = load(args.zip)
    args.out.mkdir(parents=True, exist_ok=False)
    result = runner.run(run(files, args.out, surface_priority=args.surface_priority))
    check_checkout(args.checkout)
    output = args.out / "review.json"
    output.write_text(json.dumps(dict(verified=verified, **result), ensure_ascii=False, allow_nan=False, indent=2),
                      encoding="utf-8")
    print(output, len(result["policy_descriptions"]), result["historical_reopen"]["next_observation"])


if __name__ == "__main__":
    with asyncio.Runner() as runner:
        main(runner)
