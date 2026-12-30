"""Review saved TopAgent observations or archived single-image receipts. Never capture or submit."""
import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from core.structured_output import strict_json
from scene_memory.topagent_cups import borrowed_overrides, borrowed_roles, dexhand_scope
from scene_memory.topagent_goals import review_goals
from scene_memory.topagent_inventory import archive_inventory, cpu_inventory, observation_inventory
from scene_memory.topagent_memory import review_group
from scene_memory.topagent_observation_needs import observation_needs
from scene_memory.topagent_scene import map_source
from scene_memory.topagent_preflight import inspect_step
from scene_memory.topagent_relations import review_relations
from scene_memory.topagent_readonly import validate_saved_capture


def _summary(inventory, goal, *, cup_evidence=None):
    result = dict(inventory=inventory, execution_authorized=False, sent=False,
                  needs={"05": observation_needs(inventory, "05"),
                         "02": observation_needs(inventory, "02", cup_evidence=cup_evidence)},
                  physical_result_verified=False)
    if goal is not None:
        result["group"] = review_group(inventory, **goal)
    return result


def review_cpu_history(raw, images):
    """Re-check archived provider outputs against the original image bytes. No model calls."""
    from PIL import Image

    history = strict_json(raw)
    if history.get("execution_authorized") is not False or not history.get("rows"):
        raise ValueError("Expected archived CPU outputs")
    sources = {}
    for row in history["rows"]:
        inventory = row["inventory"]
        path = (images / row["image"]).resolve()
        if (images.resolve() not in path.parents or path.name != "input.jpg"
                or inventory.get("source_kind") != "archived_rgb" or inventory.get("archived") is not True
                or inventory["source_id"] in sources):
            raise ValueError("Invalid archive reference")
        jpeg = path.read_bytes()
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            if image.size != (640, 480) or image.mode != "RGB":
                raise ValueError("Unexpected original image")
            image.load()
        ref = sha256(jpeg).hexdigest()
        if ref != inventory["evidence_ref"] or ref != row["semantic"]["image_sha256"]:
            raise ValueError("Mismatched detector image")
        sources[inventory["source_id"]] = dict(_summary(inventory, None), image=row["image"],
                                                original_sha256=ref, dimensions=[640, 480])
    return dict(mode="archived_cpu", history_sha256=sha256(raw).hexdigest(),
                model_sha256=history["model_sha256"], sources=sources)


def compare_table_attributes(raw, sources):
    """Compare independent evidence of a table attribute. No instance alignment."""
    graph = map_source(strict_json(raw), sha256(raw).hexdigest())
    tables = {oid: dict(color=item.get("color"), caption=graph["evidence"][oid].get("caption"))
              for oid, item in graph["objects"].items() if item["noun"] == "table"}
    views = {key: entry["needs"]["02"]["facts"]["brown_table_candidate"] for key, entry in sources.items()}
    return dict(map_sha256=graph["evidence_ref"], node_count=graph["source_count"],
                map_tables=tables, local_tables=views, instance_alignment="unknown",
                map_updated=False, execution_authorized=False)


def _pixel_hash(raw):
    from PIL import Image

    with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
        if image.size != (320, 180) or image.mode != "RGB":
            raise ValueError("Unexpected report image")
        return sha256(image.tobytes()).hexdigest()


def _snapshot_index(captures):
    from scripts.check_619_topagent_rgbd import read_snapshot, snapshot_checksums

    checksums = snapshot_checksums(captures)
    index = {}
    for path in sorted(captures.glob("Snapshot_*/rgb.jpg")):
        manifest, jpeg, _ = read_snapshot(path.parent, checksums)
        dt = int(manifest["rgbTimestampNanoseconds"]) - int(manifest["sourceDepthTimestampNanoseconds"])
        index.setdefault(_pixel_hash(jpeg), []).append(dict(
            snapshot=path.parent.name, rgb_minus_depth_ms=dt / 1e6,
            depth_sha256=checksums[path.parent.name + "/depth.bin"]))
    if not index:
        raise ValueError("No capture snapshots")
    return index


def review_tables(report, *, goal=None, captures=None):
    """Do not combine views, even when two rows have the same id or colour."""
    data, _ = json.JSONDecoder().raw_decode(report.decode("utf-8-sig").split("const DATA=", 1)[1])
    sources, paired = {}, []
    index = _snapshot_index(captures) if captures is not None else None
    for key, record in data["records"].items():
        if len(record["frames"]) > 1:
            paired.append(key)
            continue
        inventory = review_relations(archive_inventory(record))
        if key != inventory["source_id"]:
            raise ValueError("Frame label mismatch")
        sources[key] = _summary(inventory, goal)
        if index is not None:
            # Pixel equality permits retrieval of an archived depth file only.
            # Association stays outside the inventory and never promotes a relation.
            image = data["img"][str(record["frames"][0])]
            digest = _pixel_hash(b64decode(image.removeprefix("data:image/png;base64,"), validate=True))
            matches = index.get(digest, [])
            sources[key]["archive_lookup"] = dict(
                rgb_pixels_sha256=digest, exact_matches=len(matches),
                depth_reference=matches[0] if len(matches) == 1 else None)
    if not sources:
        raise ValueError("No single-image receipts")
    return dict(mode="archive", tables_sha256=sha256(report).hexdigest(),
                skipped_multi_view=paired, sources=sources)


def review_folder(folder, receipt=None, *, model=None, profile=None, relations=None, goal=None,
                  brain_root=None, cup_evidence=None):
    """Use the host's original log verifier and binding code without modifying the run."""
    if (receipt is None) == (model is None) or (profile is not None and model is None):
        raise ValueError("Choose one of receipt or model. A profile requires a model.")

    from agent_v1.observe_only import review
    from agent_v1.scene_bridge.common import strict_json
    from agent_v1.scene_bridge.coral import linked_observation

    jpeg = (folder / "color.jpg").read_bytes()
    packet = strict_json((folder / "capture.json").read_bytes())
    events = [strict_json(line) for line in
              (folder / "events.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    obs = linked_observation(events, packet, jpeg)
    validate_saved_capture(folder, packet, jpeg, data=obs["data"])
    evidence = None if relations is None else strict_json(relations)
    if relations is not None and evidence is None:
        raise ValueError("Missing relation evidence")
    if model is not None:
        inventory = cpu_inventory(jpeg, obs["data"], model, profile=profile, relations=evidence)
    else:
        inventory = observation_inventory(jpeg, obs["data"], strict_json(receipt), relations=evidence)
    host = review(folder, inventory=inventory, brain_root=brain_root)
    if (not host["host_link_verified"] or host["sent"] is not False
            or host["execution_authorized"] is not False or host["physical_result_verified"] is not False
            or host["observation_id"] != obs["observation_id"]):
        raise ValueError("Unexpected host response")
    inventory = dict(inventory, observation_id=obs["observation_id"])
    cups = strict_json(cup_evidence) if cup_evidence is not None else None
    if cup_evidence is not None and not isinstance(cups, dict):
        raise ValueError("Missing linked cup evidence")
    return dict(mode="saved_observation", host=host, **_summary(inventory, goal, cup_evidence=cups))


def compare_goals(result, skills, *, whole_body, overrides=None):
    """Keep proposal checks separate from the original fixed 05 host preview."""
    report = review_goals(skills, whole_body=whole_body, overrides=overrides)
    frames = result["sources"] if result["mode"] == "archive" else {"current": result}
    original = {r["call_id"]: r for r in skills["rows"]}
    readers = {}
    for row in report["rows"]:
        if "group" in row:
            row["capacity_by_frame"] = {
                name: review_group(entry["inventory"], **row["group"]) for name, entry in frames.items()
            }
        if row["skill"] not in ("move_slot", "store_old_cup", "retrieve_cup", "tilt_empty") or "queries" not in row:
            continue
        from scripts.check_619_topagent import archive_reader

        # Replay each frame in isolation. No cross-table ID transfer or live bindings.
        row["dexhand_scope"] = dexhand_scope(row)
        checks = row["cup_checks_by_frame"] = {}
        for name, entry in frames.items():
            source = entry["inventory"]
            if name not in readers:
                readers[name] = archive_reader([source])
                readers[name]("observe", {})
            trial = inspect_step(readers[name], dict(row, run_id=original[row["call_id"]]["run_id"]))
            for role in ("cup", "protected"):
                choice = trial["roles"].get(role)
                if choice and choice["status"] == "ready":
                    oid, = choice["candidate_ids"]
                    item = source["objects"][oid]
                    if (item.get("inside") or item.get("held_by") or item.get("occluded")
                            or item.get("placement_status") == "conflict"):
                        trial["followup"][role] = "recheck_placement"
                        trial["decision"] = "defer_step"
            checks[name] = dict(decision=trial["decision"], followup=trial["followup"],
                                roles={role: dict(status=r["status"], candidate_ids=r["candidate_ids"],
                                                  query=r["query"]) for role, r in trial["roles"].items()},
                                evidence_ref=source["evidence_ref"], execution_authorized=False)
    return report


def review_cup_trials(raw, skills):
    """Replay only the observed views, ignoring prior decisions and ground truth."""
    history = strict_json(raw)
    if (history.get("scope") != "offline_fixed_04_phone_rgb"
            or history.get("execution_authorized") is not False
            or history.get("physical_result_verified") is not False or not history.get("trials")):
        raise ValueError("Expected archived 04 video observations")
    results = {}
    for label, trial in history["trials"].items():
        start, end = trial["departure"]["view"], trial["final"]["view"]
        changes = borrowed_overrides(start)
        goals = []
        if changes:
            adjusted = review_goals(skills, overrides=changes)
            goals = [dict(row, dexhand_scope=dexhand_scope(row)) for row in adjusted["rows"]
                     if row["key"] in changes]
        results[label] = dict(video_sha256=trial["video_sha256"], departure=start, returned=end,
                              goals=goals, decision=borrowed_roles(start, end),
                              without_departure=borrowed_roles(None, end))
    return dict(mode="archived_cup_trials", trials=results, execution_authorized=False,
                physical_result_verified=False, sent=False, observations_sha256=sha256(raw).hexdigest())


def _note_reset(report, raw):
    """Keep operator context separate from both the original run and an independent verdict."""
    from scene_memory.action_evidence import _id
    from scene_memory.topagent_effect import _external
    from scene_memory.v6_log import _matches, _require

    note = strict_json(raw)
    _require(report.get("control_returned") is True and report.get("review_template")
             and len(report["observations"]) == 3, "missing_place_or_handback")
    place, final = report["receipts"][1], report["observations"][2]
    _require(_external(note) and _matches(note, source="operator_report", operator=report["operator"],
             kind="object_reset_before_view3", run_id=report["run_id"], task_id=report["task_id"],
             place_invocation_ref=place["invocation_ref"], view3_sha256=final["image_sha256"])
             and _id(note.get("report_ref")), "foreign_intervention")
    report["operator_intervention"] = dict(kind=note["kind"], source=note["source"],
        operator=note["operator"], report_ref=note["report_ref"], sha256=sha256(raw).hexdigest(),
        place_invocation_ref=place["invocation_ref"], view3_sha256=final["image_sha256"],
        view3_usable_for_placement=False, independent_verdict=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tables", type=Path, help="Archived tables.html")
    source.add_argument("--cpu-history", type=Path, help="Historical CPU receipt, no inference")
    parser.add_argument("--images", type=Path, help="Original image root for --cpu-history")
    parser.add_argument("--scene-map", type=Path, help="Read-only table attribute comparison with --tables")
    source.add_argument("--cup-trials", type=Path, help="Archived 04 RGB observations.json, with --skills")
    source.add_argument("--fixed-trial", type=Path, help="Saved 619 DexHand single grasp/place directory")
    parser.add_argument("--visual-review", type=Path, help="Independent visual record for --fixed-trial")
    parser.add_argument("--operator-intervention", type=Path, help="Operator report of a reset before view3")
    source.add_argument("--run", type=Path, help="TopAgent observe-only run directory")
    parser.add_argument("--captures", type=Path, help="Optional RGB-D archive for --tables only")
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--receipt", type=Path, help="Single-frame detector output for --run")
    detector.add_argument("--model", type=Path, help="Pinned local RT-DETRv2 for --run or --fixed-trial")
    parser.add_argument("--profile", type=Path, help="Optional pink appearance profile for --model")
    parser.add_argument("--relations", type=Path, help="Independent review of that exact receipt")
    parser.add_argument("--cup-evidence", type=Path, help="Optional same-frame cup and slot review for --run")
    parser.add_argument("--brain-root", type=Path)
    parser.add_argument("--group", type=Path, help="Optional JSON object with nouns, count and destination")
    parser.add_argument("--skills", type=Path, help="Check archived skill requests against TopAgent")
    parser.add_argument("--overrides", type=Path, help="Optional goal changes by task.subgoal for --skills")
    parser.add_argument("--output", type=Path, required=True, help="New review file outside the run")
    args = parser.parse_args()
    if args.visual_review and not args.fixed_trial:
        parser.error("--visual-review requires --fixed-trial")
    if args.operator_intervention and not args.fixed_trial:
        parser.error("--operator-intervention requires --fixed-trial")
    if args.fixed_trial:
        allowed = ("fixed_trial", "visual_review", "operator_intervention", "output", "model", "profile")
        if (any(v for k, v in vars(args).items() if k not in allowed)
                or args.fixed_trial.resolve() in args.output.resolve().parents):
            parser.error("Use --fixed-trial with --output outside the run and optional visual review or CPU model")
    if bool(args.images) != bool(args.cpu_history) or args.scene_map and not args.tables:
        parser.error("Use --images with --cpu-history, --scene-map with --tables")
    if args.cup_evidence and not args.run:
        parser.error("Use --cup-evidence with --run")
    if args.overrides and not args.skills:
        parser.error("--overrides requires --skills")
    if args.group and args.skills:
        parser.error("Use the 01.water override to specify a single group goal with --skills")
    if args.profile and not args.model:
        parser.error("--profile requires --model")
    goal = None
    if args.group:
        goal = json.loads(args.group.read_text(encoding="utf-8-sig"))
        if not isinstance(goal, dict) or set(goal) != {"nouns", "count", "destination"}:
            parser.error("Group must specify nouns, count and destination")
    if args.fixed_trial:
        from scene_memory.fixed_trial import review_fixed_trial

        review = strict_json(args.visual_review.read_bytes()) if args.visual_review else None
        def detect(jpeg, data):
            return cpu_inventory(jpeg, data, args.model, profile=args.profile)

        result = review_fixed_trial(args.fixed_trial, review=review, detector=detect if args.model else None,
                                    include_placement_photo=True)
        if args.operator_intervention:
            _note_reset(result, args.operator_intervention.read_bytes())
    elif args.cpu_history:
        if any((args.skills, args.captures, args.receipt, args.relations, args.model, args.group, args.brain_root)):
            parser.error("Use --cpu-history only with --images and --output")
        result = review_cpu_history(args.cpu_history.read_bytes(), args.images)
    elif args.cup_trials:
        if not args.skills or any((args.captures, args.receipt, args.relations, args.model, args.group,
                                   args.overrides, args.brain_root)):
            parser.error("Use --cup-trials only with --skills and --output")
        raw = args.skills.read_bytes()
        result = review_cup_trials(args.cup_trials.read_bytes(), strict_json(raw))
        result["skills_sha256"] = sha256(raw).hexdigest()
    elif args.tables:
        if args.receipt or args.model or args.relations or args.brain_root:
            parser.error("Archived reports do not accept host inputs")
        result = review_tables(args.tables.read_bytes(), goal=goal, captures=args.captures)
        if args.scene_map:
            result["table_comparison"] = compare_table_attributes(args.scene_map.read_bytes(), result["sources"])
    else:
        if args.captures or not (args.receipt or args.model) or args.run.resolve() in args.output.resolve().parents:
            parser.error("Provide --receipt or --model and write outside the original run")
        result = review_folder(args.run, args.receipt.read_bytes() if args.receipt else None,
                               model=args.model, profile=args.profile, goal=goal, brain_root=args.brain_root,
                               relations=args.relations.read_bytes() if args.relations else None,
                               cup_evidence=args.cup_evidence.read_bytes() if args.cup_evidence else None)
    if args.skills and not args.cup_trials:
        from agent_v1.whole_body import WHOLE_BODY

        raw = args.skills.read_bytes()
        overrides = strict_json(args.overrides.read_bytes()) if args.overrides else {}
        if not isinstance(overrides, dict):
            parser.error("Expected an object of goal overrides")
        comparison = compare_goals(result, strict_json(raw), whole_body=WHOLE_BODY, overrides=overrides)
        result["goal_comparison"] = dict(comparison, skills_sha256=sha256(raw).hexdigest(),
                                         overrides=overrides, changes_host_preview=False)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(text + "\n")
    print(result["mode"], result["status"] if args.fixed_trial else
          result.get("host", {}).get("status", "archive_only"), args.output)


if __name__ == "__main__":
    main()
