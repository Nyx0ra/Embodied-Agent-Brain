"""Local TopAgent adapters. Keep map discovery, navigation and camera evidence separate."""
from types import SimpleNamespace

from .d3_stations import observation_stations
from .g1config_dexhand import review_dexhand_pixel
from .g1config_status import review_g1config_status
from .handoff_review import pose_errors
from .operation_view import review_operation_view
from .posnav_review import review_posnav
from .topagent_scene import map_noun, map_source
from .v6_log import _matches, _require


def inspect_map(scene, queries):
    """Run TopAgent's non-binding inspect_binding on exactly one archival source."""
    from agent_v1.object_binding import load_provider
    from agent_v1.scene_bridge.binding import binding_specs

    source = map_source(scene.nodes, scene.map_id)
    inspect = next(s for s in binding_specs(load_provider()) if s.name == "inspect_binding")
    scope = dict(run_id="offline_" + scene.map_id, task_id="map_discovery", scene_version=1)
    data = dict(source, **scope, synthetic=False, archived=True, observation_call_id="read_archive",
                after_call_id=None)
    obs = dict(subject="world", observation_id="map_" + scene.graph_sha256,
               scene_version=1, after_call=data["observation_call_id"], target_call_id=None, data=data)
    context = SimpleNamespace(**scope, observations=[obs], skill=inspect.name, emit=None,
                              clarification=None, exclusions=[])
    results = []
    for query in queries:
        args = dict(query, target_label=map_noun(query["target_label"]))
        answer = inspect.handler(args, context)["data"]
        _require(answer["selected_object_id"] is None and answer["execution_authorized"] is False
                 and answer["evidence_ref"] == scene.map_id, "discovery_contract_changed")
        results.append(answer)
    return dict(map_id=scene.map_id, coordinate_frame=scene.coordinate_frame, graph_sha256=scene.graph_sha256,
                source_counts=scene.metadata["counts"], inventory=source, queries=results,
                sent=False, physical_result_verified=False, execution_authorized=False)


def preview_station(scene, target_id, sample, *, camera, registration, grid, backoff,
                    start, bridge_status, source_action_id, clearance_m=None):
    """Check one chosen sample with the owner filter before a TopAgent TCP preview.

    This is not the workstation's native PosNav transport. No request is sent.
    """
    from agent_v1.navigation import FIELD_LIMITS, Pose2D, Registration, build_preview

    _require(type(sample) is int and camera and registration and grid and callable(backoff),
             "station_screen_inputs_required")
    review = observation_stations(scene, target_id, clearance_m=clearance_m, camera=camera,
                                  registration=registration, grid=grid, backoff=backoff)
    candidate = next((p for p in review["candidates"] if p["sample"] == sample), None)
    _require(candidate is not None, "sample_excluded")
    pos, yaw = candidate["alignment_error_m_rad"]
    _require(pos <= FIELD_LIMITS["pos_tol"] and yaw <= FIELD_LIMITS["yaw_tol"],
             "registration_exceeds_host_limits")
    _require(isinstance(bridge_status, dict) and bridge_status.get("map_version"),
             "bridge_map_version_required")
    _require(bridge_status["map_version"] == review["navigation_map"], "bridge_map_mismatch")
    transform = registration["alignment"]["frames"][scene.coordinate_frame]
    bridge_map = Registration(registration["frame_id"], (*transform["translation_m"], transform["yaw_rad"]))
    source = f"{scene.map_id}/o{target_id}/sample/{sample}"
    goal = Pose2D(**candidate["scene_pose"], frame=scene.coordinate_frame, source=source)
    preview = build_preview(goal_scene=goal, start=start, registration=bridge_map,
                            bridge_status=bridge_status, source_action_id=source_action_id)
    if preview["packet"] is not None:
        packet = preview["packet"]
        projected = {k: packet["goal"]["g_" + k] for k in ("x", "y", "yaw")}
        _require(packet["operator_confirmed"] is False and
                 max(pose_errors(candidate["map_pose"], projected)) < 1e-8, "host_goal_mismatch")
    _require(preview["sent"] is False, "preview_contract_changed")
    return dict(preview, execution_authorized=False, physical_result_verified=False,
                grid_stamp_ns=review["grid_stamp_ns"], navigation_map=review["navigation_map"],
                calibration_ref=review["calibration_ref"], alignment_ref=review["alignment_ref"])


def review_station_view(inventory, *, skill, target, capture=None, handoff=None, stations=None,
                        envelope=None, attempts=0, budget=1, require_controller=False):
    """A missing navigation result does not suppress diagnostics on a saved A/B frame."""
    data = inventory.get("inventory", inventory) if isinstance(inventory, dict) else None
    nav = review_posnav(capture, stations=stations, handoff=handoff, inventory=data,
                        require_controller=require_controller)
    view = review_operation_view(inventory, skill=skill, target=target, navigation=nav,
                                 envelope=envelope, attempts=attempts, budget=budget)
    return dict(view, navigation=nav)


def review_station_pixel(*, request, observation, capture, jpeg, binding, pixel_evidence,
                         host_state, snapshot, now, clock_id, navigation_capture,
                         handoff, stations, skill, envelope, require_controller=True):
    """TopAgent's post-navigation check. No movement or control-socket operations.

    The world observation must contain the reviewed inventory. 'capture' is its
    original camera record, 'navigation_capture' the earlier host CLI record.
    Never infer a handoff, an empty hand or exposure time from dashboard data.
    The navigation capture must include an independent controller-run link.
    Both 'now' and 'clock_id' are supplied independently on the workstation.
    """
    status = review_g1config_status(snapshot, now=now, clock_id=clock_id)
    report = dict(status="paused", dashboard=status, sent=False, retry_allowed=False,
                  execution_authorized=False, allows_motion=False, physical_result_verified=False)
    try:
        _require(require_controller is True, "controller_link_required")
        data = observation["data"]
        view = review_station_view(data, skill=skill, target=binding["query"], envelope=envelope,
                                   capture=navigation_capture, handoff=handoff, stations=stations,
                                   require_controller=True)
        report["station"] = view
        if view["status"] != "host_review":
            return dict(report, reason=view["reason"])
        _require(view["target_id"] == binding["selected_object_id"], "different_station_target")
        _require(_matches(capture, **{k: data[k] for k in (
            "map_version", "clock_id", "timestamp_source", "exposure_ns", "after_call_id")}),
            "unlinked_exposure")
        _require(status["status"] == "observed", "current_uncontested_dashboard_required")
        signals = status["signals"]
        _require(all(signals[k] == "online" for k in ("body", "arms", "hands", "camera")),
                 "feedback_unavailable")
        _require(status["dexhand_service"] == "online", "arm_or_skill_unavailable")
        _require(host_state.get("service_status", "online") == "online", "conflicting_service_status")
        # This is the only field the two listeners can supply to the pixel check.
        pixel = review_dexhand_pixel(
            request, observation=observation, capture=capture, jpeg=jpeg, binding=binding,
            pixel_evidence=pixel_evidence, now=now,
            host_state=dict(host_state, service_status=status["dexhand_service"]))
        report["pixel"] = pixel
        if pixel["status"] != "preview":
            return dict(report, reason=pixel["reason"])
        return dict(report, status="preview", reason="independent_execution_required")
    except ValueError as exc:
        return dict(report, reason=str(exc))
    except (AttributeError, TypeError, KeyError, OverflowError):
        return dict(report, reason="invalid_station_inputs")
