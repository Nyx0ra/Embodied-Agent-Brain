"""Review a saved 05 observe-only run. Reads local files and prints JSON only."""
import argparse
import json
from pathlib import Path

from scene_memory.station_frame import normalize_initial_coral_frame
from scene_memory.topagent_readonly import review_run


def image_diagnostic(jpeg, weights, profile_path):
    """Inspect exactly this original, without editing the host's observation or its verdict."""
    from scene_memory.bowl_appearance import BowlAppearance
    from scene_memory.tabletop_semantics import TabletopDetector
    from scene_memory.topagent_shelf import PINK_PROFILE_ID, appearance_regions, semantic_regions

    profile = BowlAppearance(**json.loads(profile_path.read_bytes())["profile"])
    if profile.profile_id != PINK_PROFILE_ID:
        raise ValueError("unexpected_pink_profile")
    cues = appearance_regions(jpeg, profile)
    result = semantic_regions(jpeg, TabletopDetector(weights), cues)
    return dict(scope=result["scope"], image_sha256=result["image_sha256"], objects=result["objects"],
                screen_conflicts=result["screen_conflicts"], used_for_preview=False,
                reasons={k: v["reason"] for k, v in result["detections"].items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with capture.json + color.jpg or a CoralSite receipt")
    parser.add_argument("--receipt", type=Path, help="Override native CORAL receipt path")
    parser.add_argument("--image", type=Path, help="Override original JPEG path")
    parser.add_argument("--model", type=Path, help="Optional pinned RT-DETRv2 weights for separate CPU diagnostics")
    parser.add_argument("--profile", type=Path,
                        default=Path("data/619-v5/prop-track/tracks.json"))
    parser.add_argument("--inventory", type=Path, default=Path("data/topagent"),
                        help="Directory with reviewed skills.json and field.json")
    args = parser.parse_args(argv)
    direct = args.receipt is None and (args.run / "capture.json").is_file()
    events_path = args.run / "events.jsonl"
    paths = {"receipt": args.receipt or args.run / ("capture.json" if direct else "receipt.json"),
             "frame": args.image or args.run / ("color.jpg" if direct else "frame.jpg")}
    frame_only = direct and not events_path.exists()
    if not frame_only:
        paths.update(events=events_path, skills=args.inventory / "skills.json", field=args.inventory / "field.json")
    missing = [name for name, path in paths.items() if not path.is_file()]
    blocked = dict(status="blocked", preview=None, sent=False, actual_host_request=False,
                   execution_authorized=False, physical_result_verified=False)
    if missing:
        result = dict(blocked, missing=missing)
    else:
        try:
            receipt = json.loads(paths["receipt"].read_bytes())
            jpeg = paths["frame"].read_bytes()
            if frame_only:
                result = dict(blocked, status="frame_only", frame=normalize_initial_coral_frame(jpeg, receipt),
                              host_link_verified=False, missing=["events"])
            else:
                events = [json.loads(line) for line in events_path.read_text("utf-8-sig").splitlines()]
                skills, field = (json.loads(paths[k].read_bytes()) for k in ("skills", "field"))
                result = review_run(events, receipt, jpeg, skills["catalog"], field, direct_capture=direct)
            if args.model and result["status"] != "blocked":
                result["local_image_diagnostic"] = image_diagnostic(jpeg, args.model, args.profile)
        except ImportError:
            result = dict(blocked, reason="check_reviewed_topagent_and_dependencies")
        except (OSError, ValueError, KeyError, AttributeError, IndexError, TypeError) as exc:
            result = dict(blocked, reason=str(exc) if type(exc) is ValueError else type(exc).__name__)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "preview_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
