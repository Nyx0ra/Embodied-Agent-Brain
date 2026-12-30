"""02-A offline evidence review. No live CLI, sensors, approval or model."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

from core.structured_output import strict_json
from scene_memory.d3_nav_pack import load_nav_pack
from scene_memory.fixed_observation import prepare_view
from scene_memory.single_cup import CLOSED, navigation_plan
from scene_memory.single_cup_host import review_in_host
from scene_memory.single_cup_station import select_single_cup_station
from scene_memory.single_cup_vision import propose_pixel
from scene_memory.v6_log import _require
from scripts.review_619_stations import ARCHIVE, PAIR, _desktop_filter


def station_inputs():
    pack = load_nav_pack(ARCHIVE.parent / PAIR, ARCHIVE / "scene.zip")
    owner, hashes, radius, source = _desktop_filter()
    _require(radius in (1, 2), "field20_filter_required")
    return pack, owner, radius, dict(hashes=hashes, source=source)


def _saved_view(folder, stage=1, **options):
    cap = strict_json((folder / "capture.json").read_bytes())
    return prepare_view(folder, **{k:cap[k] for k in ("run_id","task_id","observation_call_id","after_call_id")},
                        namespace=folder.parent.name, scene_version=stage, **options)


def _archive(index):
    folder, = Path("data/observations", f"window-{index:08d}").glob("transfer-*/view1")
    view = _saved_view(folder)
    capture = view["capture"]
    now = capture["dexhand"]["stamp"] + capture["producer_age_s"]
    cases = {}
    for key, box in (("desk", [205,230,285,310]), ("bowl_inside", [390,215,470,295])):
        # Counterfactual clear-support labels deliberately test the RGB-D veto.
        region = dict(instance_id="controlled", slot_id=key, image_sha256=capture["sha256"],
                      web_frame_id=capture["web_frame_id"], depth_sha256=capture["depth_sha256"],
                      clear_support=True, footprint_px=30, fully_visible=True, conflicts=[],
                      noun="table", bound=True, bbox_xyxy=box)
        cases[key] = propose_pixel(view, action="place", region=region, now_s=now)
    return dict(folder=folder.as_posix(), original_frame=capture["web_frame_id"],
                source="archived_bowl_rgbd_with_controlled_regions_and_replayed_clock", cases=cases)


def archive_review(xml=None):
    pack, owner, radius, meta = station_inputs()
    trials = []
    for table, work in [(41, [-12.65,-2.94]), (29, [-16.,-2.3]), (88, [-17.995,-2.681])]:
        request = dict(map_version=pack.report["map_version"], frame_id=pack.report["frame_id"],
                       unit="m", angle_unit="rad", table_id=table, table_ref=f"controlled-{table}",
                       work_xy_m=work, start_pose=dict(x=-12.81911,y=-.73285,yaw=-1.57),
                       start_ref="controlled-start", distance_m=[.4,1.3])
        trials.append(select_single_cup_station(pack, request, backoff=owner, goal_inflation_cells=radius))
    result = dict(CLOSED, station_filter=meta, stations=trials, source="paired_static_map_controlled_work_and_start",
                  table_verified=False, deployment_verified=False, original_views=[_archive(i) for i in (4,5)],
                  device_reads=0, external_sends=0, model_requests=0)
    if xml:
        props = {}
        expected = {"native_single_cup", "single_cup_proposals", "g1config_nav_memory",
                    "g1config_move_memory", "single_cup_finish", "single_cup_map_host"}
        for case in ElementTree.parse(xml).iter("testcase"):
            if any(case.find(tag) is not None for tag in ("error","skipped","failure")):
                continue
            for prop in case.iter("property"):
                key = prop.get("name")
                if key in expected or key in ("single_cup_transport", "single_cup_finish_side"):
                    _require(key not in props, "duplicate_review_record")
                    raw = prop.get("value")
                    props[key] = strict_json(raw) if raw.startswith("{") else raw
        _require(expected.issubset(props), "single_cup_native_evidence_incomplete")
        result["transport_fallback_checked"] = "single_cup_transport" in props
        # Older archives predate the side-grip case. Never infer it from auto.
        result["side_finish_checked"] = "single_cup_finish_side" in props
        result["controlled_tests"] = props
    return result


def review_saved(record, *, fixed=None):
    """Report partial or conflicting evidence without generating an action."""
    try:
        return _review_saved(record, fixed=fixed)
    except ValueError as exc:
        return dict(CLOSED, status="paused", reason=str(exc))
    except (AttributeError, KeyError, TypeError, OSError, ArithmeticError, IndexError):
        return dict(CLOSED, status="paused", reason="invalid_saved_observation")


def _review_saved(record, *, fixed):
    """JSON replay, with optional prepared fixed captures from a local run."""
    if record.get("unresolved") is not None:
        return dict(CLOSED, status="query_original_only", original=record["unresolved"])
    pack, owner, radius, _ = station_inputs()
    request = record["station_request"]
    candidate = select_single_cup_station(pack, request, backoff=owner,
                                          goal_inflation_cells=record.get("goal_inflation_cells",radius))
    if candidate["status"] != "candidate":
        return candidate
    candidate["registration"] = record.get("registration")
    try:
        plan = navigation_plan(record["sample"], candidate, **record["dispatch"])
    except ValueError as exc:
        return dict(CLOSED, status="paused", reason=str(exc), candidate=candidate)
    inputs = dict(opening=dict(sample=record["sample"], candidate=candidate, plan=plan,
        **{k:record[k] for k in ("arrival","layout","envelope","adjustment","previous_move","unresolved")
           if k in record}))
    for key in ("held","link","final","returned"):
        if key in record:
            inputs[key] = record[key]
    for i, action in enumerate(("grasp","place"), 1):
        if action not in record:
            continue
        _require(fixed is not None, "original_fixed_folder_required")
        opts = {} if i == 1 else dict(previous=inputs["grasp"]["view"], after_ns=inputs["held"]["completed_ns"])
        view = _saved_view(fixed / f"view{i}", i, **opts)
        capture = view["capture"]
        inputs[action] = dict(view=view, region=record[action], action=action,
                              now_s=capture["dexhand"]["stamp"]+capture["producer_age_s"])
    if fixed is not None and "returned" in record:
        inputs["folder"] = fixed
    return review_in_host(inputs, checkpoint=record.get("checkpoint"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--boundary-xml", type=Path)
    parser.add_argument("--fixed", type=Path, help="Local original transfer folder for --input")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input:
        result = review_saved(strict_json(args.input.read_bytes()), fixed=args.fixed)
    else:
        result = archive_review(args.boundary_xml)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
    print("02-A", result.get("report",result).get("status","offline archive"), args.out)


if __name__ == "__main__":
    main()
