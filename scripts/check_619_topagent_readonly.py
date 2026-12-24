"""Review a saved 05 observe-only run. Reads local files and prints JSON only."""
import argparse
import json
from pathlib import Path

from core.structured_output import strict_json
from scene_memory.camera_diagnostics import safe_camera_error
from scene_memory.topagent_readonly import review_run, validate_saved_capture


def _failed_observation(folder):
    """No image is available. Report only an error linked to the one observe call."""
    def read(name):
        path = folder / name
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError("unexpected_log")
        return [strict_json(line) for line in path.read_text("utf-8-sig").splitlines()]

    try:
        events = read("events.jsonl")
        call, = [e for e in events if e.get("event") == "call_created"]
        error, = [e for e in events if e.get("event") == "handler_error"]
        scope = {k: call[k] for k in ("run_id", "task_id", "call_id")}
        if (call.get("skill") != "observe" or call.get("driver") != "local_observe_only"
                or call.get("synthetic") is not False or error["seq"] <= call["seq"]
                or any(not isinstance(v, str) or not v or error[k] != v for k, v in scope.items())):
            return None
        error_type = error["error"]
        failed = dict(scope, error_type=error_type)
        log = folder / "camera_diagnostics.jsonl"
        if not log.exists():
            if error_type == "TimeoutError":
                return dict(failed, code="capture_timeout", reason="旧回件仅记录观察超时，具体原因未知")
            return None
        rows = read(log.name)
        failed_row = rows[-1]
        source = failed_row["source"]
        if (not rows or source not in ("dexhand", "coral") or failed_row["phase"] != "failed"
                or failed_row["error_type"] != error_type or rows[0]["phase"] != "started"
                or any(r["source"] != source or r["attempt"] != 1 or r["seq"] != i
                       or r["run_id"] != scope["run_id"] or r["task_id"] != scope["task_id"]
                       or r["observation_call_id"] != scope["call_id"] for i, r in enumerate(rows, 1))):
            return None
        # Do not reprint arbitrary service text or infer a cause from elapsed time.
        if source == "coral" and error_type == "TimeoutError":
            exc = TimeoutError("取图超时，" + failed_row["reason"])
        elif source == "dexhand" and error_type == "CameraError":
            from scene_memory.dexhand_camera import CameraError
            exc = CameraError(failed_row["code"])
        else:
            return None
        diagnostic = safe_camera_error(exc, source=source)
        if all(failed_row[k] == v for k, v in diagnostic.items()):
            return dict(scope, source=source, **diagnostic)
    except (OSError, ValueError, TypeError, AttributeError, IndexError, KeyError):
        return None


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
        if "frame" in missing and "receipt" in missing and events_path.is_file():
            failure = _failed_observation(args.run)
            if failure:
                result["camera_failure"] = failure
    else:
        try:
            receipt = strict_json(paths["receipt"].read_bytes())
            jpeg = paths["frame"].read_bytes()
            if frame_only:
                result = dict(blocked, status="frame_only", frame=validate_saved_capture(args.run, receipt, jpeg),
                              host_link_verified=False, missing=["events"])
            else:
                events = [strict_json(line) for line in events_path.read_text("utf-8-sig").splitlines()]
                skills, field = (json.loads(paths[k].read_bytes()) for k in ("skills", "field"))
                result = review_run(events, receipt, jpeg, skills["catalog"], field,
                                    direct_capture=direct, folder=args.run)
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
