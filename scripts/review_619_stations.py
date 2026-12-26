"""Review local D3, G1_NAV and operation-view files. No device or model calls."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from core.structured_output import strict_json
from scene_memory.d3_scene import load_d3_scene
from scene_memory.d3_stations import observation_stations, saved_camera_lens
from scene_memory.g1config_status import review_g1config_status
from scene_memory.posnav_review import review_navigation_log
from scene_memory.topagent_skills import SHELF
from scene_memory.topagent_stations import inspect_map, review_station_view


# Discovery probes only. Neither the action script nor station selection is fixed here.
PROBES = [
    dict(target_label="sofa", attributes=dict(color="white")),
    dict(target_label="chair"), dict(target_label="table", attributes=dict(color="brown")),
    dict(target_label="box", attributes=dict(has_items=False)), dict(target_label="drawer"),
    dict(target_label="cup", attributes=dict(color="blue")), dict(target_label="mat"),
    dict(target_label="bowl", attributes=dict(color="pink")), dict(target_label="rack"),
]

# Original 2026-10-21 map, cleaned and packaged as 619_go2base. This check is
# deliberately restricted to the known grid layout, not arbitrary NPZ exports.
GO2BASE = "bc56e8d1e48fd363101723d10c5e392d22b40f65c8729fe88b11a0c8bf37effd"
ARCHIVE = Path("data/619-navigation")


def diagnose_identity(scene, reports, raw, *, backoff=None):
    """Negative control only: what if the old zero transform were reused?"""
    if sha256(raw).hexdigest() != GO2BASE:
        raise ValueError("unrecognised 619_go2base grid")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        cells, origin, resolution = data["occ"], data["origin"], float(data["res"])
    high = origin + resolution * np.array(cells.shape[::-1])

    def inside(xy):
        return bool(np.all(origin <= xy) and np.all(xy < high))

    outside = [node["id"] for node in scene.nodes if not inside(node["bbox_center"][:2])]
    rows = []
    for report in reports:
        if report["map_id"] != scene.map_id:
            raise ValueError("foreign scene samples")
        goals = [tuple(c["scene_pose"][k] for k in ("x", "y", "yaw")) for c in report["candidates"]]
        row = dict(target_id=report["target_id"], samples=len(goals),
                   within_grid=sum(inside(p[:2]) for p in goals))
        if backoff:
            # Compare the field GUI and exact coordinates on the SAME old,
            # static grid. Do not retain adjusted goals or create a registration.
            filtered = [backoff(cells, origin, resolution, p, radius=5, limit=.40) for p in goals]
            row.update(unchanged=sum(x is not None and x[1] == 0 for x in filtered),
                       would_move=sum(x is not None and x[1] > 0 for x in filtered),
                       rejected=sum(x is None for x in filtered))
        rows.append(row)
    return dict(hypothesis="old_identity_only", reference_grid_sha256=GO2BASE,
                lower_xy_m=origin.tolist(), upper_exclusive_xy_m=high.tolist(),
                resolution_m=resolution, outside_ids=outside, centres=len(scene.nodes), samples=rows,
                registration_verified=False, execution_authorized=False)


def _read(path):
    return strict_json(path.read_bytes()) if path else None


def review_navigation_archive(root=ARCHIVE):
    """Recompute the two independent diagnostics from the original 619 files.

    The three files are archival inputs. A controller-local run number cannot
    identify a TopAgent task. Neither the old grid nor a later dashboard snapshot
    is evidence of the map actually loaded for any specific navigation request.
    """
    root = Path(root)
    graph, grid, log = (root / name for name in (
        "scene.zip", "619_go2base.npz", "controller.log"))
    sources = {"scene": graph.as_posix(), "grid": grid.as_posix(), "controller": log.as_posix()}
    errors = {}
    identity, navigation = None, None
    try:
        scene = load_d3_scene(graph)
        identity = diagnose_identity(scene, [], grid.read_bytes())
        identity.update(scene_map_id=scene.map_id, scene_frame=scene.coordinate_frame)
    except (OSError, ValueError, KeyError) as exc:
        errors["map"] = str(exc)
    try:
        with log.open(encoding="utf-8-sig") as lines:
            navigation = review_navigation_log(lines)
        traces = navigation["traces"]
        navigation["terminal_counts"] = dict(Counter(t["status"] for t in traces))
        navigation["completed_commands"] = [t["run"] for t in traces if t["completion_reported"]]
        navigation["host_verified_arrivals"] = []
        navigation["host_verified_stops"] = []
        # A compact per-run index. The log subcommand retains every phase change.
        for trace in traces:
            trace.pop("changes", None)
        if not traces or navigation["malformed_lines"]:
            errors["controller"] = "missing_or_malformed_controller_trace"
    except (OSError, UnicodeDecodeError) as exc:
        errors["controller"] = str(exc)
    return dict(status="paused", reason="archive_incomplete" if errors else "unregistered_scene_and_unlinked_calls",
                sources=sources, errors=errors, identity_diagnostic=identity, navigation=navigation,
                missing=["same_origin_map_or_bounded_registration", "loaded_navigation_version_and_station",
                         "original_host_request_effective_goal_and_reply", "controller_session_and_run_link",
                         "measured_final_pose_and_station_tolerance", "StopMove", "BalanceStand",
                         "control_released", "receiver_accepted", "post_transfer_exposure_on_common_clock",
                         "camera_calibration_and_skill_envelope"],
                next_step="bind_one_navigation_map_station_and_retain_same_call_return_before_operation_review",
                execution_authorized=False, sent=False, retry_allowed=False, physical_result_verified=False)


def review(args):
    if args.command == "archive":
        return review_navigation_archive(args.root)
    if args.command == "status":
        return review_g1config_status(_read(args.snapshot))
    if args.command == "log":
        with args.log.open(encoding="utf-8-sig") as lines:
            return review_navigation_log(lines)
    if args.command == "view":
        context = _read(args.context) if args.context else dict(
            skill=SHELF, target=dict(target_label="bowl", attributes=dict(color="pink")))
        return review_station_view(_read(args.review), **context)
    scene = load_d3_scene(args.graph)
    report = inspect_map(scene, _read(args.queries) if args.queries else PROBES)
    camera, registration = _read(args.camera), _read(args.registration)
    if args.camera_run:
        lens = report["lens"] = saved_camera_lens(args.camera_run)
        if camera is not None:
            if (camera.get("source_id") != lens["source_id"]
                    or camera.get("intrinsics", lens["intrinsics"]) != lens["intrinsics"]):
                raise ValueError("calibration does not match the saved camera")
            camera = dict(camera, intrinsics=lens["intrinsics"])
    report["stations"] = [observation_stations(scene, i, clearance_m=args.clearance_m,
                                               camera=camera, registration=registration)
                          for i in dict.fromkeys(args.target_id)]
    backoff = None
    if args.desktop_filter:
        if not args.reference_bev:
            raise ValueError("--desktop-filter needs --reference-bev")
        from desktop.goal_filter import backoff
    if args.reference_bev:
        report["identity_diagnostic"] = diagnose_identity(
            scene, report["stations"], args.reference_bev.read_bytes(), backoff=backoff)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="Original D3, 619_go2base and local G1_NAV diagnostics")
    archive.add_argument("--root", type=Path, default=ARCHIVE)
    status = commands.add_parser("status", help="Review an archived 619 dashboard sample, never a live gate")
    status.add_argument("--snapshot", type=Path, required=True)
    graph = commands.add_parser("map", help="Local D3 ZIP and optional target IDs for scene-frame sampling")
    graph.add_argument("--graph", type=Path, required=True)
    graph.add_argument("--queries", type=Path, help="JSON array of inspect_binding arguments")
    graph.add_argument("--target-id", type=int, action="append", default=[], help="Repeatable exported ID")
    graph.add_argument("--clearance-m", type=float, help="Preview only. Defaults to V5's BBOX clearance")
    graph.add_argument("--camera", type=Path, help="Fixed camera intrinsics and optical_from_floor_flu")
    graph.add_argument("--camera-run", type=Path, help="Reuse a checked A/B lens. Extrinsics still require --camera")
    graph.add_argument("--registration", type=Path, help="Owner frame, map, clock, interval_s and alignment")
    graph.add_argument("--reference-bev", type=Path, help="Check old identity assumption on 619_go2base only")
    graph.add_argument("--desktop-filter", action="store_true", help="Compare the locally available 619 desktop filter")
    log = commands.add_parser("log", help="One chronological navigation.log file, diagnostics only")
    log.add_argument("--log", type=Path, required=True)
    view = commands.add_parser("view", help="Saved frame review or inventory and optional linked evidence")
    view.add_argument("--review", type=Path, required=True)
    view.add_argument("--context", type=Path, help="review_station_view keywords. Default is a 05 bowl check")
    for sub in (graph, log, view, status, archive):
        sub.add_argument("--output", type=Path, help="New report file, otherwise stdout")
    args = parser.parse_args(argv)
    try:
        result = review(args)
        report = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    except (ValueError, KeyError, OSError, TypeError, ImportError, AttributeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    else:
        print(report)
    # A parsed map/log report is diagnostic only. A view exit code never authorises execution.
    if args.command == "view" and result["status"] != "host_review":
        return 2
    if args.command == "status" and result["status"] != "archived":
        return 2
    if args.command == "archive" and result["errors"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
