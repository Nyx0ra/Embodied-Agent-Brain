"""Synthetic inputs for the offline V5 table replay. No controller or camera calls."""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

from PIL import Image


def navigation(hume, directory, anchor, room, *, station, robot_id, graph_hash, seq):
    """Exercise the pinned client's settled-arrival observer on paired fixture files."""
    if type(seq) is not int or seq < 0 or anchor.id != station.table_id:
        raise ValueError("expected a fixture sequence and matching table")
    table = hume.table
    pose = list(station.pose)
    tolerance = station.position_tolerance_m
    point = dict(robot_id=robot_id, map_version=station.map_version, scene_sha256=graph_hash,
                 anchor_id=station.table_id, viewpoint_id=station.viewpoint_id,
                 expected_pose_xy_yaw=pose, pose_tolerance_xy_yaw=[tolerance, tolerance, station.yaw_tolerance_rad],
                 view_description="synthetic tabletop station", full_coverage_preverified=bool(station.coverage_profile))

    def settled(request, *, timeout):
        return dict(request, synthetic=True, settled_confirmed=True, independent_of_executor=True,
                    final_pose_xy_yaw=pose, near_object_ids=[anchor.id], region_id=anchor.region)

    site = SimpleNamespace(station=lambda scene, key: point, settled=settled)
    inspection = table.Inspection(site, vision=None, trigger="settled", synthetic=True)
    folder = directory / f"fixture-v4-{seq}"
    observer = inspection.arrival(folder, graph_hash, anchor, directory)
    command = dict(command_id=f"fixture-command-{seq}", node_id=f"fixture-node-{seq}",
                   task_id=folder.name, scene_sha256=graph_hash)
    request_id = f"fixture-request-{seq}"
    channel = table.channel(folder, command)
    channel.mkdir(parents=True)
    bound = table.bound(command, request_id=request_id, synthetic=True)
    table.publish(channel / "sent.json", dict(bound, approved_pose_xy_yaw=pose))
    table.publish(channel / "terminal.json", dict(bound, status="succeeded",
                  g1_classification=dict(code="arrived", request_id=request_id, terminal=True),
                  physical_arrival_independently_verified=False))
    measured = observer.observe(command)
    if (not measured or not measured["synthetic"] or measured["robot_region_id"] != anchor.region
            or anchor.id not in measured["near_object_ids"]):
        raise ValueError("fixture station not confirmed")
    table.publish(channel / "arrival.json", measured)
    return dict(status="completed", v4_session=folder.name, v4_task_status="completed", v4_stop=None,
                instruction=f"Navigate to the {anchor.label} (ID {anchor.id}).",
                attempts=1, node_id=command["node_id"], command_id=command["command_id"],
                request_id=request_id, v4_conclusion="success", current_room=measured["robot_region_id"],
                arrival_basis=observer.source, capture_trigger=inspection.trigger,
                inspection_context=observer.receipt, settled_evidence=observer.receipt)


def observation(scope, station, *, seen, coverage="partial"):
    """Feed TableSearch.record_visit a synthetic review, independent of image content."""
    seq = scope["visit_number"]
    camera = scope["camera_session"]
    if (scope["table_id"] != station.table_id or type(seen) is not bool
            or coverage not in ("full", "partial")):
        raise ValueError("invalid fixture table review")
    stream = BytesIO()
    Image.new("RGB", (32, 32), (seq * 40, 70, 30)).save(stream, format="JPEG")
    rgb = stream.getvalue()
    digest = sha256(rgb).hexdigest()
    stop_id, call_id = f"fixture-stop-{seq}", f"fixture-observe-{seq}"
    exposure = dict(source_ref=f"fixture-clock-{seq}", session=camera, frame_id=seq, stop_record_id=stop_id,
                    clock_id="fixture", stop_clock_id="fixture", exposure_start_ms=1000 * seq,
                    settled_by_ms=1000 * seq - 25, buffer_refreshed=True, image_sha256=digest)
    nav = dict(scope=scope, source_ref=f"fixture-nav-{seq}", status="arrived",
               final_pose=dict(zip(("x", "y", "yaw"), station.pose)))
    stop = dict(scope=scope, source_ref=f"fixture-standstill-{seq}", standstill=True,
                stop_record_id=stop_id, received_ns=1000000000 * seq - 20000000)
    review = dict(scope=scope, image_sha256=digest, observe_call_id=call_id)
    capture = dict(scope=scope, source_ref=f"fixture-camera-{seq}", stop_record_id=stop_id, call_id=call_id,
                   requested_ns=stop["received_ns"] + 1, exposure=exposure, image_sha256=digest,
                   meta=dict(session=camera, frame_id=seq, device_timestamp_ms=1000 * seq, producer_age_s=.05),
                   coverage_check=dict(review, source_ref=f"fixture-coverage-{seq}",
                                       profile=station.coverage_profile, all_regions_clear=coverage == "full"))
    judgment = dict(review, source_ref=f"fixture-review-{seq}", target_label="bowl",
                    table_correspondence_verified=True, method="fixture", reviewer="synthetic",
                    reviewed_at=seq + .1, coverage=coverage, recognition_reliable=True, visible_on_table=seen)
    return dict(navigation=nav, stop=stop, capture=capture, judgment=judgment, rgb=rgb)
