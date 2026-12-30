"""Review local D3, G1_NAV and operation-view files. No device or model calls."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np

from core.structured_output import strict_json
from scene_memory.d3_scene import load_d3_scene
from scene_memory.d3_stations import observation_stations, saved_camera_lens
from scene_memory.g1config_status import review_g1config_status
from scene_memory.household_grounding import _bbox
from scene_memory.posnav_review import (FIELD20, is_field20, review_desktop_navigation_log,
                                         review_navigation_log, review_posnav)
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
PAIR = Path("navigation/map.zip")
CONTROLLER_WINDOW = ("2026-12-24T13:17:00+08:00", "2026-12-24T13:25:00+08:00")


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
    boxes = [node["id"] for node in scene.nodes
             if not all(inside(p) for p in product(*_bbox(node)[:2]))]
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
                resolution_m=resolution, outside_ids=outside, boxes_outside_ids=boxes,
                centres=len(scene.nodes), samples=rows,
                registration_verified=False, execution_authorized=False)


def _read(path):
    return strict_json(path.read_bytes()) if path else None


def _controller_window(traces, source):
    start_ns, end_ns = (int(datetime.fromisoformat(stamp).timestamp()) * 10**9
                        for stamp in CONTROLLER_WINDOW)
    rows = []
    for trace in traces:
        stamps = trace.get("pose_stamps_ns")
        if stamps and stamps[0] is not None and start_ns <= stamps[0] < end_ns:
            rows.append({k: trace.get(k) for k in (
                "run", "first_line", "last_line", "goal", "status", "reason", "last_pose",
                "distance_m", "yaw_error_rad", "terminal_body_gap_m", "completion_reported")})
    return dict(source=source, start=CONTROLLER_WINDOW[0], end_exclusive=CONTROLLER_WINDOW[1],
                selection="initial_controller_pose_stamp_ns", traces=rows,
                request_correlation="unavailable_in_navigation_log", stop_verified=False)


def _old_exports(pack, identity):
    """Cross-check only the known October grid. Never convert an unbound Action pose."""
    from scene_memory.d3_nav_transform import OCTOBER, DECEMBER_08, load_planar_transform

    transforms = {key: load_planar_transform(pack.transforms, pack.coordinates, source=key)
                  for key in (OCTOBER, DECEMBER_08)}
    results = {key: t.report for key, t in transforms.items()}
    if identity is None:
        return results
    if (identity["scene_map_id"] != pack.scene.map_id or
            identity["outside_ids"] != pack.report["objects"]["untransformed_centres_outside_old_grid_csv"]):
        raise ValueError("old grid and scene comparison disagree")
    old = transforms[OCTOBER]

    def inside(xy):
        mapped = old.to_old(dict(x=xy[0], y=xy[1], yaw=0.))
        return all(a <= mapped[k] < b for k, a, b in zip(
            ("x", "y"), identity["lower_xy_m"], identity["upper_exclusive_xy_m"]))

    nodes = pack.scene.nodes
    results[OCTOBER] = dict(old.report, offline_reference_sha256=GO2BASE,
                            centres_outside=[n["id"] for n in nodes if not inside(n["bbox_center"])],
                            boxes_outside=[n["id"] for n in nodes if not all(
                                inside(corner) for corner in product(*_bbox(n)[:2]))])
    return results


def _desktop_filter(status=None):
    """Keep the original directed-body filter distinct from the 12/28 GUI."""
    from inspect import getsourcefile
    from os import environ

    root = Path(environ["G1_NAV_ROOT"])
    path = root / "desktop/goal_filter.py"
    hashes = dict(backoff=sha256(path.read_bytes()).hexdigest())
    if hashes["backoff"] == "184496b41978b993083b5d15e7cca394c6cd28d50f8064c28aed0501e445f19b":
        # The published field20 endpoint uses 1 cell. The GUI can also
        # receive the stop layer (2); neither is a path or body check.
        radius = 1 if status is None else status.get("goal_inflation_cells")
        if (type(radius) is not int or radius not in (1, 2)
                or status is not None and status.get("navigation_build") != FIELD20):
            raise ValueError("expected field20 navigation_status and endpoint radius")
        source = "field20_published_endpoint" if status is None else "field20_navigation_status"
    else:
        body = root / "tools/g1_motion_policy.py"
        hashes["body_gap"] = sha256(body.read_bytes()).hexdigest()
        if status is not None or hashes != dict(
                backoff="749f56eb79a8f3438aac928f1b221fefb09ec1a03d39b9393f019c3a7bef138c",
                body_gap="1f23b4dcfcdcd7e5e85274e3462bbe453a04d4adea75610553253c40897b0ae9"):
            raise ValueError("unreviewed workstation filter")
        from desktop.goal_filter import body_gap
        if not Path(getsourcefile(body_gap)).samefile(body):
            raise ValueError("unexpected workstation body filter import")
        radius, source = 5, "archived_20261224"
    from desktop.goal_filter import backoff
    if not Path(getsourcefile(backoff)).samefile(path):
        raise ValueError("unexpected workstation filter import")
    return backoff, hashes, radius, source


def _paired_report(path, graph, identity, *, target_ids, clearance_m, desktop_filter, compact, navigation_status):
    from scene_memory.d3_nav_pack import load_nav_pack
    from scene_memory.d3_nav_stations import review_offline_stations

    pack = load_nav_pack(path, graph)
    transforms = _old_exports(pack, identity)
    if navigation_status is not None and (not desktop_filter or not isinstance(navigation_status, dict)):
        raise ValueError("field20 navigation_status requires a desktop filter and status object")
    backoff, hashes, radius, source = _desktop_filter(navigation_status) if desktop_filter else (None, None, 5, None)
    stations = review_offline_stations(pack, target_ids=target_ids, clearance_m=clearance_m,
                                       backoff=backoff, goal_inflation_cells=radius)
    stations["goal_inflation_source"] = source
    if compact:
        for row in stations["targets"]:
            del row["candidates"]
    return dict(pairing=pack.report, old_exports=transforms, stations=stations, owner_sha256=hashes,
                deployment_verified=False, action_frame_binding_verified=False)


def review_navigation_archive(root=ARCHIVE, *, nav_pack=None, target_ids=None,
                              clearance_m=None, desktop_filter=False, compact=False, navigation_status=None):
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
        navigation["controller_window"] = _controller_window(traces, sources["controller"])
        # A compact per-run index. The log subcommand retains every phase change.
        for trace in traces:
            trace.pop("changes", None)
        if not traces or navigation["malformed_lines"]:
            errors["controller"] = "missing_or_malformed_controller_trace"
    except (OSError, UnicodeDecodeError) as exc:
        errors["controller"] = str(exc)
    paired = None
    if nav_pack is not None:
        sources["offline_nav_pack"] = Path(nav_pack).as_posix()
        try:
            paired = _paired_report(nav_pack, graph, identity, target_ids=target_ids,
                                    clearance_m=clearance_m, desktop_filter=desktop_filter, compact=compact,
                                    navigation_status=navigation_status)
        except (OSError, ValueError, KeyError, ImportError) as exc:
            errors["offline_nav_pack"] = str(exc)
    reason = "offline_pair_only_runtime_and_handoff_unverified" if paired else "unregistered_scene_and_unlinked_calls"
    missing = (["verified_localization_grid_action_frame_and_overrides"] if paired
               else ["same_origin_map_or_bounded_registration"])
    return dict(status="paused", reason="archive_incomplete" if errors else reason, offline=paired,
                sources=sources, errors=errors, identity_diagnostic=identity, navigation=navigation,
                missing=missing + ["loaded_navigation_version_and_station",
                         "original_host_request_effective_goal_and_reply", "controller_session_and_run_link",
                         "measured_final_pose_and_station_tolerance", "same_request_post_result_odometry",
                         "StopMove", "BalanceStand",
                         "control_released", "receiver_accepted", "post_transfer_exposure_on_common_clock",
                         "camera_calibration_and_skill_envelope"],
                next_step="bind_one_navigation_map_station_and_retain_same_call_return_before_operation_review",
                execution_authorized=False, sent=False, retry_allowed=False, physical_result_verified=False)


def review(args):
    if args.command == "phases":
        from scene_memory.posnav_phases import review_navigation_phases
        capture, stations = _read(args.capture), _read(args.stations)
        if is_field20(capture):
            return review_posnav(capture, stations=stations, require_controller=True)
        return review_navigation_phases(capture, stations=stations)
    if args.command == "paired":
        return review_navigation_archive(args.root, nav_pack=args.pack, target_ids=args.target_id,
                                         clearance_m=args.clearance_m, desktop_filter=args.desktop_filter,
                                         navigation_status=_read(args.navigation_status))
    if args.command == "archive":
        return review_navigation_archive(args.root)
    if args.command == "status":
        return review_g1config_status(_read(args.snapshot))
    if args.command == "log":
        with args.log.open(encoding="utf-8-sig") as lines:
            result = review_navigation_log(lines)
        if args.desktop_log:
            with args.desktop_log.open(encoding="utf-8-sig", errors="replace") as lines:
                result["desktop"] = review_desktop_navigation_log(lines)
        return result
    if args.command == "view":
        context = _read(args.context) if args.context else dict(
            skill=SHELF, target=dict(target_label="bowl", attributes=dict(color="pink")))
        context["require_controller"] = True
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
        backoff, _, radius, _ = _desktop_filter()
        if radius != 5:
            raise ValueError("use paired --desktop-filter for the field20 GUI, not the historical map control")
    if args.reference_bev:
        report["identity_diagnostic"] = diagnose_identity(
            scene, report["stations"], args.reference_bev.read_bytes(), backoff=backoff)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="Original D3, 619_go2base and local G1_NAV diagnostics")
    archive.add_argument("--root", type=Path, default=ARCHIVE)
    paired = commands.add_parser("paired", help="Explicit offline map pair, candidate screening and old-map check")
    paired.add_argument("--root", type=Path, default=ARCHIVE)
    paired.add_argument("--pack", type=Path, default=ARCHIVE.parent / PAIR)
    paired.add_argument("--target-id", type=int, action="append", help="Repeatable. Default all exported IDs")
    paired.add_argument("--clearance-m", type=float, help="Observation stand-off, defaults to V5")
    paired.add_argument("--desktop-filter", action="store_true", help="Also check the exact 619 desktop filter")
    paired.add_argument("--navigation-status", type=Path,
                        help="Saved field20 navigation_status to use its goal_inflation_cells on the offline map")
    phases = commands.add_parser("phases", help="Review the two business updates only, never a handoff")
    phases.add_argument("--capture", type=Path, required=True,
                        help="Host capture with Action updates or field20 CLI, navigation_status and motion_update")
    phases.add_argument("--stations", type=Path, required=True, help="Registered station profiles")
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
    log.add_argument("--desktop-log", type=Path,
                     help="Optionally read a saved nav-window.log beside G1_NAV, without joining them")
    view = commands.add_parser("view", help="Saved frame review or inventory and optional linked evidence")
    view.add_argument("--review", type=Path, required=True)
    view.add_argument("--context", type=Path,
                      help="review_station_view inputs with an explicit controller link. Default is a 05 bowl check")
    for sub in (graph, log, view, status, archive, paired, phases):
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
    if args.command == "phases" and not result["settled_estimate_in_tolerance"]:
        return 2
    if args.command == "status" and result["status"] != "archived":
        return 2
    if args.command in ("archive", "paired") and result["errors"]:
        return 2
    if args.command == "log" and args.desktop_log and (
            result["desktop"]["malformed_lines"] or not (
                result["desktop"]["adjustments"] or result["desktop"]["start_replies"]
                or result["desktop"]["terminal_events"])):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
