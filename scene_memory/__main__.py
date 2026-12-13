"""Offline S1 snapshot description and context query."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from . import Fact, Relation, SceneMemory


def table_search(argv):
    from zipfile import BadZipFile
    from .household_grounding import TableScene

    parser = argparse.ArgumentParser(description="Inspect static tabletop candidates for bowls, cups or bottles.")
    parser.add_argument("scene", type=Path, help="scene/ directory or D3 input ZIP")
    parser.add_argument("instruction")
    parser.add_argument("--floor-z-m", required=True, type=float)
    parser.add_argument("--min-table-height-m", required=True, type=float)
    args = parser.parse_args(argv)
    try:
        scene = TableScene.load(args.scene, floor_z_m=args.floor_z_m, min_table_height_m=args.min_table_height_m)
        result = {"scene_id": scene.scene_id, "scene_digest": scene.digest, "coordinate_frame": scene.coordinate_frame,
                  "floor_z_m": scene.floor_z_m, "min_table_height_m": scene.min_table_height_m,
                  "instruction": args.instruction, "scope": "static_graph_only", **scene.ground(args.instruction)}
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == 'table-search':
        return table_search(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == 'clarify':
        from .clarify_cli import main as clarify_main
        return clarify_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == 'inspect-replay':
        from .replay_inspect import main as inspect_main
        return inspect_main(sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--extensions", type=Path)
    parser.add_argument("--task", required=True, help="JSON task with target_id or target_label")
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--byte-budget", type=int, required=True,
                        help="UTF-8 byte bound proxy, not measured model tokens")
    args = parser.parse_args()
    try:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
        ext = json.loads(args.extensions.read_text(encoding="utf-8")) if args.extensions else {}
        memory = SceneMemory.from_snapshot(snapshot,
            relations=[Relation(**x) for x in ext.get("relations", [])],
            facts=[Fact(**x) for x in ext.get("facts", [])])
        task = json.loads(args.task)
        result = memory.query_context(task, args.region_id, args.byte_budget)
        print(json.dumps({"descriptions_outside_budget": [asdict(memory.describe(i)) for i in sorted(memory.objects)],
                          "query_diagnostics_outside_budget": asdict(result),
                          "context_payload": json.loads(result.context_json())}, ensure_ascii=False, indent=2))
        return 0 if result.status == "ready" else 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
