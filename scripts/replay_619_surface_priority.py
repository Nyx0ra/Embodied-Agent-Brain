"""Read the native Agent's two search plans on Chen's pinned offline inventories."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from core.structured_output import strict_json
from scene_memory.host_bridge import build_task_service
from scene_memory.household_grounding import TableScene
from scene_memory.table_search import TableSearch
from scripts.audit_619_full_scene import HEIGHT, PACKAGE_SHA, experiment, read_package
from scripts.audit_619_hume_271 import HUME, UI, digest, load
from scripts.replay_619_v5 import StateReader, check, offline


TABLE_GOAL = "帮我找桌上的碗"


async def read_plan(scene, anchors, tables, parts, goal, budget, scope):
    """Each query has an empty journal and no motion providers, stations or live map."""
    reader = StateReader(goal)
    offered = [a["anchor_id"] for a in anchors] if scope == "open" else tables
    with TemporaryDirectory() as folder:
        service = build_task_service(reader, Path(folder) / "memory")
        try:
            inventory = dict(anchors=anchors, parts=parts, scene_sha256=digest(("fixture:"+scene.digest).encode()))
            tool = TableSearch(service.agent, scene, max_visits=budget, map_version="offline-no-grid",
                               surface_priority=True, tabletop_ids=tables, open_inventory=inventory)
            session, view = await reader.read(service)
            plan = view["surface_plan"]
            check(plan["scope"] == scope and view["scene_digest"] == scene.digest
                  and view["allows_3d_object_binding"] is False and not view["pending"],
                  "wrong search scope or unexpected observation")
            if scope == "open":
                eligible = view["eligible_ids"]
                check(eligible == list(tool.open_search.proposal_inputs(session)),
                      "proposal inventory disagrees with Agent")
            else:
                eligible = [c["table_id"] for c in view["candidates"] if c["can_review"]]
                check(not eligible, "no table station was supplied")
            tiers = plan["tiers"]
            hints = tiers["table"] + tiers["other_support"] + tiers["floor"]
            check(len(hints) == len(set(hints)) and set(eligible) <= set(hints) <= set(offered)
                  and set(eligible).isdisjoint(plan["review_only_ids"]), "inventory or review boundary changed")
            return dict(task=goal, offered_ids=offered, search_status=view["search_status"],
                        surface_plan=plan, eligible_ids=eligible)
        finally:
            await service.close()


def source_cases(package, history):
    """Share the two verified sources and version-specific host limits across offline probes."""
    members = read_package(package)
    field, source = load(history)
    summary = strict_json(field[HUME + "summary.json"])
    pools = strict_json(members["results/hume_replay.json"])["pools"]
    original = TableScene.from_json(*(field[UI + "scene/" + key + ".json"]
                                      for key in ("scene_graph", "scene_graph_edges", "scene_metadata")), **HEIGHT)
    check(original.nodes == members["original/scene_graph.json"]
          and original.edges == members["original/scene_graph_edges.json"], "unmatched source scene")
    inputs = {}
    versions = (("recorded", None), ("prior", "prior_tables"), ("checked", "second_results"),
                ("full", "results"), ("full_explicit_incomplete", "results"))
    for name, folder in versions:
        mapped = name == "full_explicit_incomplete"
        pool = pools["full" if mapped else name]
        if folder is None:
            scene, anchors = original, summary["anchors_offered"]
            parts = [dict(scene_digest=scene.digest, source_ref="04_ID271/object_271.json",
                          record=strict_json(field["04_ID271/object_271.json"]))]
        else:
            scene, anchors = experiment(members[folder + "/scene_graph.json"],
                                        members[folder + "/scene_graph_edges.json"],
                                        original.coordinate_frame, pool, map_completeness=mapped)
            parts = []
        check([(a["anchor_id"], a["label"]) for a in anchors] ==
              [(i, pool["open_tether_labels"][str(i)]) for i in pool["open_tether"]],
              "changed host inventory")
        inputs[name] = scene, anchors, pool["table_tether"], parts, mapped
    return summary, source, inputs


async def replay(package, history):
    summary, source, inputs = source_cases(package, history)
    cases = {}
    for name, (scene, anchors, tables, parts, mapped) in inputs.items():
        case = dict(graph_sha256=digest(scene.nodes), scene_digest=scene.digest,
                    part_sources=[p["source_ref"] for p in parts], mapped_incomplete=mapped)
        for scope, goal in (("open", summary["task_instruction"]), ("tabletop", TABLE_GOAL)):
            case[scope] = await read_plan(scene, anchors, tables, parts, goal,
                                          summary["round_limit"], scope)
        cases[name] = case
    return dict(package_sha256=PACKAGE_SHA, history=source, cases=cases,
                scope="State reads only. Eligible IDs indicate proposal or station checks, never permission to move.",
                fixtures="Isolated sessions, placeholder map and V4 identity. Edited scenes use diagnostic metadata "
                         "and region. Table goal and explicit completeness mapping are local comparisons.",
                model_calls=0, navigation_calls=0, physical_outcome="unknown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "history", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    # Create the Windows event loop's internal socket pair before disabling connections.
    with asyncio.Runner() as runner:
        sys.addaudithook(offline)
        report = runner.run(replay(args.package, args.history))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as dst:
        dst.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
