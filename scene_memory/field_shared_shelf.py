"""619 B: compare a read-only station snapshot, then review native pending roles.

This adapter never produces argv, grants approval, starts a station or infers a
controller receipt. Imported by the isolated field kit as camera619.field_shared_shelf.
"""
from hashlib import sha256
import json
import re


# sha256(canonical {relative_path:git_blob}) for the 21 reviewed G1config files
# at 0ac769e. Covers the transport guard, shared reader, launcher and handoff.
REVIEWED = "f0aedefdc4f5b42e3649b565740ae3e0fe021d9655a0d5e78f9344ff8dcc28ab"
# The two identifiers from the original shelf619 deployment check. A release
# name or a step count alone is not the identity of the deployed adapter.
SHELF_ARTIFACT = "e51ff51263a51a6acae1049f24a8717d5b2edb1de13c3d6b0cff72f85e3ce239"
SHELF_WEIGHT = "53b776fd2a3cdb47caed52aaabe18892905d0b6fc5d78ae89051d69dee8c6ae8"
_STATION_FILES = frozenset({
    "run.sh", "guard.sh", "base.sh",
    *(f"transport/{file}" for file in ("arm.sh", "start.sh", "pane.sh", "panel.py", "panel.js")),
    *(f"G1Skills/configs/{file}" for file in ("skills.json", "env.sh")),
    *(f"G1Skills/handoff/{file}" for file in ("check.sh", "rig.py", "sport_handoff.py", "relay.cpp")),
    *(f"G1Skills/skills/{file}" for file in ("shared_camera.py", "model.py", "client.py", "start.sh",
                                            "weights.py", "select_task.py", "serve.sh")),
})


def compare_station(snapshot, *, release, artifact, weight):
    """Only compare saved, read-only facts. No inference of live resource state."""
    task, step, _, instruction = release
    issues = []
    if not isinstance(snapshot, dict):
        raise ValueError("expected_station_snapshot")
    try:
        blobs = {k: v["git_blob"] for k, v in snapshot["files"]["G1config"].items()}
        digest = sha256(json.dumps(blobs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    except (AttributeError, KeyError, TypeError, ValueError):
        digest = None
    if digest != REVIEWED:
        issues.append("review_shared_station_code")
    if snapshot.get("matched_config_paths") is not True:
        issues.append("check_shared_camera_and_weight_paths")
    profile = snapshot.get("profile")
    if not isinstance(profile, dict):
        profile = {}
    run = profile.get("release_run")
    if (not isinstance(run, str) or not run.strip() or profile.get("instruction") != instruction
            or type(profile.get("release_step")) is not int or profile["release_step"] != step):
        issues.append("review_shared_release")
    rows = snapshot.get("weights")
    expected = dict(task_id=task, step=step, run=run, artifact_id=artifact, weight_sha256=weight,
                    raw_state_dimension=41, controller_action_dimension=76)
    if not (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) and all(
            type(rows[0].get(k)) is type(v) and rows[0][k] == v for k, v in expected.items())):
        issues.append("check_unique_deployed_adapter")
    return dict(status="review_station" if issues else "profile_matches", issues=issues, git_blobs_sha256=digest,
                source="G1config", task=task, step=step, snapshot_at=snapshot.get("at"),
                legacy_direct_compatible=False, live_resources_checked=False,
                sent=False, execution_authorized=False, physical_result_verified=False)


def _file_ids(row):
    pair = row["git_blob"], row["sha256"]
    if not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{%d}" % n, s) for s, n in zip(pair, (40, 64))):
        raise ValueError("invalid_station_file_hash")
    return pair


def review_shelf_archive(root="data/619-shelf"):
    """Compare the two read-only inventories. Do not copy missing weights across dates."""
    from pathlib import Path
    from agent_v1.whole_body import WHOLE_BODY, RELEASE
    from core.structured_output import strict_json

    root = Path(root)
    baseline = root / "station.json"
    current = root / "station_sources.json"
    result = dict(status="review_station", sources=[baseline.as_posix(), current.as_posix()],
                  sent=False, execution_authorized=False, physical_result_verified=False,
                  loaded_weights_verified=False, level_basis_verified=False)
    try:
        old, field = (strict_json(p.read_bytes()) for p in (baseline, current))
        release = WHOLE_BODY["shelve_bowl"]
        report = compare_station(old, release=release, artifact=SHELF_ARTIFACT, weight=SHELF_WEIGHT)
        if report["issues"] or RELEASE[release[0]]["release_run"] != old["profile"]["release_run"]:
            raise ValueError("shelf_baseline_or_release_changed")
        previous, files = old["files"]["G1config"], field["files"]
        changed, same, conflicts = [], [], []
        for path in sorted(previous.keys() & files.keys()):
            a, b = _file_ids(previous[path]), _file_ids(files[path])
            (same if a == b else changed).append(path)
            if ((a[0] == b[0]) != (a[1] == b[1])
                    or files[path].get("result") != ("same" if a == b else "changed")):
                conflicts.append(path)
        missing, extra = sorted(previous.keys() - files.keys()), sorted(files.keys() - previous.keys())
        result.update(baseline=report, snapshot_at=field["at"], compared=len(same) + len(changed),
                      changed=changed, unchanged=same, missing_files=missing, extra_files=extra,
                      conflicts=conflicts, deployment_observed_at=old["at"], baseline_weight=old["weights"][0],
                      # B is only a file comparison. No current weight or counting convention is in it.
                      latest_deployment_verified=False,
                      rack_review="OFFLINE.md",
                      reason="station_file_inventory_conflict" if missing or extra or conflicts else
                             "review_shared_station_code" if changed else "current_weight_and_rack_profile_required")
        result["issues"] = list(dict.fromkeys([result["reason"], "current_weight_and_rack_profile_required"]))
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        result.update(reason="invalid_shelf_archive", issues=[str(exc)])
    return result


def _field_profile(profile, run_id, task_id):
    """Check the operator-provided deployment for this story, never a previous B review."""
    from agent_v1.whole_body import WHOLE_BODY, RELEASE
    from .action_evidence import _id
    from .topagent_effect import _external
    from .v6_log import _matches, _require

    _require(_external(profile) and _matches(profile, run_id=run_id, task_id=task_id)
             and all(_id(profile.get(k)) for k in ("source_ref", "station_id", "bowl_instance_id",
                                                    "rack_instance_id"))
             and profile["bowl_instance_id"] != profile["rack_instance_id"], "shelf_field_profile_required")
    station = profile.get("station")
    # An outer session label cannot turn a historical comparison into an
    # independently measured station record from this run.
    _require(_external(station) and _id(station.get("at")) and _id(station.get("source_ref"))
             and station["source_ref"] != profile["source_ref"]
             and station.get("source_kind") in ("sensor_review", "visual_review", "rgbd")
             and _matches(station, run_id=run_id, task_id=task_id, station_id=profile["station_id"],
                          measured=True, independent_of_executor=True, rack_instance_id=profile["rack_instance_id"]),
             "shelf_station_snapshot_required")
    # This 619 cart has four physical levels. The earlier three-level test
    # cannot define which side to count from on this rack.
    _require(_matches(profile, layer_count=4) and profile.get("level_basis") in ("top_down", "bottom_up")
             and _matches(station, layer_count=4, level_basis=profile["level_basis"]),
             "shelf_layer_convention_conflict")
    files = station.get("files", {}).get("G1config")
    _require(isinstance(files, dict) and _STATION_FILES <= files.keys(), "shelf_station_inventory_incomplete")
    for row in files.values():
        _file_ids(row)
    release = WHOLE_BODY["shelve_bowl"]
    report = compare_station(station, release=release, artifact=SHELF_ARTIFACT, weight=SHELF_WEIGHT)
    issues = [issue for issue in report["issues"] if issue != "review_shared_station_code"]
    if issues:
        raise ValueError(issues[0])
    if "review_shared_station_code" in report["issues"]:
        # A new owner-reviewed installation is admissible only as that exact snapshot.
        review = profile.get("code_review")
        _require(_external(review) and _id(review.get("source_ref")) and _matches(
                     review, compatible=True, git_blobs_sha256=report["git_blobs_sha256"]),
                 "review_shared_station_code")
    _require(RELEASE[release[0]]["release_run"] == station["profile"]["release_run"],
             "review_shared_release")


def review_story_shelf(session, *, step_id, args, review_for, catalog):
    """Review the decision and the final pre-approval exposure in a running 05 story.

    The historical isolated B entry below has exactly two views. The native
    session may have a separate desk opening, prior stations and re-observations.
    Take only the reviewed pair for this step, plan and binding. A host field
    profile also pins physical rack, counting convention, bowl and start stance.
    """
    from copy import deepcopy
    from .action_evidence import _id
    from .station_frame import exposure_bounds, same_camera_service
    from .topagent_effect import _external
    from .topagent_handoff import _missing
    from .topagent_skills import SHELF
    from .v6_log import _matches, _require, digest

    result = dict(status="needs_observation", sent=False, execution_authorized=False,
                  physical_result_verified=False, step_id=step_id)
    try:
        state = session.state
        profile = catalog[SHELF].get("field_profile")
        if state.get("story_context") or profile is not None:
            _field_profile(profile, session.run_id, session.task_id)
        pair = [o for o in state["observations"] if o["subject"] == "world"][-2:]
        _require(len(pair) == 2 and pair[-1]["scene_version"] == state["scene_version"]
                 and state["calls"][pair[-1]["after_call"]].get("host") == "preaction"
                 and state["calls"][pair[0]["after_call"]].get("host") != "preaction",
                 "shelf_decision_and_preflight_required")
        checks = [e for e in session.audit if _matches(
            e, event="skill_io", stage="step_review", action_step=step_id)][-2:]
        _require(len(checks) == 2 and _matches(args, layer=2), "shelf_step_reviews_required")
        previous = None
        for obs, check in zip(pair, checks):
            data = obs["data"]
            _require(_matches(check, observation=obs["observation_id"], version=state["plan_version"],
                              args_sha256=digest(args))
                     and _matches(check.get("proposal"), decision="review_with_operator"),
                     "shelf_review_for_current_plan_required")
            review = review_for(deepcopy(obs))
            _require(_external(review) and review.get("stage") in ("shelf_pre_action", "desk_opening")
                     and (review["stage"] != "desk_opening" or review["facts"].get("desk"))
                     and _id(review.get("station_id")) and _id(review.get("review_ref"))
                     and _matches(review, independent_of_executor=True, observation_id=obs["observation_id"],
                                  **{k: data[k] for k in ("run_id", "task_id", "observation_call_id",
                                      "image_sha256", "evidence_ref", "map_version", "clock_id", "exposure_ns",
                                      "scene_version", "after_call_id")})
                     and _matches(data, timestamp_source="exposure")
                     and exposure_bounds(data)[0] >= 0,
                     "current_shelf_stage_required")
            shelf = review["facts"].get("shelf")
            _require(_external(shelf) and _matches(shelf, bowl_id=args["bowl_id"], rack_id=args["rack_id"])
                     and ("layer" not in shelf or _matches(shelf, layer=2)), "shelf_role_conflict")
            if previous:
                old, review0 = previous
                _require(_matches(review, stage=review0["stage"], station_id=review0["station_id"])
                         and review["review_ref"] != review0["review_ref"] and same_camera_service(old, data)
                         and _matches(data, **{k: old[k] for k in ("map_version", "clock_id",
                                                                   "camera_session", "source_id")})
                         and exposure_bounds(old)[1] < exposure_bounds(data)[0]
                         and all(old[k] < data[k] for k in ("frame_id", "device_timestamp_ms",
                                                           "scene_version"))
                         and all(old[k] != data[k] for k in ("observation_call_id", "evidence_ref", "image_sha256")),
                         "shelf_pair_changed_or_reused")
            previous = data, review
            if profile:
                _require(review["station_id"] == profile["station_id"]
                         and data.get("robot_station", profile["station_id"]) == profile["station_id"] and _matches(
                    shelf, layer=2, start_pose_ok=True, entry_clear=True, withdrawal_clear=True,
                    **{k: profile[k] for k in ("bowl_instance_id", "rack_instance_id", "level_basis",
                                               "layer_count")}), "shelf_rack_layer_or_stance_unverified")
                for role in ("bowl", "rack"):
                    item = data["objects"][args[role + "_id"]]
                    expected = profile[role + "_instance_id"]
                    _require(_external(item) and item.get("instance_id", expected) == expected,
                             "shelf_physical_role_conflict")
            missing = _missing(obs, args, catalog, session.run_id, session.task_id, obs["scene_version"])
            if missing:
                return dict(result, reason=missing[0], issues=missing)
        return dict(result, status="preview_only", reason="same_story_shelf_pair_checked",
                    observation_ids=[o["observation_id"] for o in pair], plan_version=state["plan_version"])
    except ValueError as exc:
        return dict(result, reason=str(exc))
    except ImportError:
        return dict(result, reason="shelf_release_catalog_unavailable")
    except (KeyError, TypeError, AttributeError, OverflowError, IndexError):
        return dict(result, reason="incomplete_story_shelf_evidence")


def review_pending(host, snapshot, provider, *, review_frame):
    """Read both saved views through the local rack reviewer, never a model-supplied verdict."""
    from agent_v1.scene_bridge import handoff
    from agent_v1.scene_bridge.common import _matches, _id
    from agent_v1.whole_body import WHOLE_BODY
    from shelf619 import ARTIFACT, WEIGHT_SHA
    from camera619.source import DEXHAND_SOCKET

    result = compare_station(snapshot, release=WHOLE_BODY["shelve_bowl"],
                             artifact=ARTIFACT, weight=WEIGHT_SHA)
    if result["issues"]:
        return result
    session = host.session
    if (host.kind != "B" or host.camera.source != "dexhand" or str(host.camera.address) != DEXHAND_SOCKET
            or session.status != "waiting_approval" or host.request is not None):
        raise ValueError("expected_pending_shared_shelf")
    state, pending = session.state, session.pending
    observations = state["observations"]
    call = state["calls"].get(pending["call_id"])
    if (not _matches(state, run_id=host.run, task_id="05") or len(observations) != 2
            or not _matches(pending, kind="approval", skill="shelve_bowl")
            or not _id(pending["call_id"]) or not _matches(
                call, call_id=pending["call_id"], status="awaiting_approval", skill="shelve_bowl",
                args=pending["args"], scene_version=state["scene_version"], step_id=pending["step_id"])
            or call.get("retry") or len(host.views) != 2):
        raise ValueError("invalid_shelf_pending_scope")
    latest = observations[-1]
    if not _matches(call["preflight"], observation_id=latest["observation_id"],
                    scene_version=state["scene_version"]):
        raise ValueError("stale_shelf_binding")
    for i, (obs, view) in enumerate(zip(observations, host.views), 1):
        if (not _id(obs["after_call"]) or obs["target_call_id"] is not None
                or not _matches(obs["data"], source_kind="dexhand", image_sha256=view["hash"],
                                observation_call_id=obs["after_call"], run_id=host.run, task_id="05",
                                frame_id=view["number"], camera_session=view["session"], synthetic=False,
                                web_frame_id=view["web"], source_id=view["serial"])):
            raise ValueError("invalid_shelf_observation")
        review = review_frame(view["folder"])
        if review["status"] != "facts_established":
            return dict(result, status="needs_observation", view=i,
                        issues=[review.get("reason") or "missing_shelf_facts"])
        receipt = obs["data"].get("receipt_sha256")
        if (not _id(receipt) or review.get("operator_review_sha256") != receipt
                or not _matches(review["inventory"], source_kind="dexhand", image_sha256=view["hash"],
                                frame_id=view["number"], camera_session=view["session"],
                                web_frame_id=view["web"], source_id=view["serial"],
                                evidence_ref=obs["data"]["evidence_ref"],
                                run_id=host.run, task_id=host.task, observation_call_id=obs["after_call"])):
            raise ValueError("foreign_shelf_review")
    catalog = {result["task"]: dict(configured=True, instruction_matches=True, release_step=result["step"])}
    missing = handoff._missing(latest, pending["args"], catalog, host.run, host.task,
                               state["scene_version"], provider)
    return dict(result, status="needs_observation" if missing else "preview_only", issues=missing,
                run_id=host.run, task_id=host.task, call_id=call["call_id"], step_id=call["step_id"],
                observation_id=latest["observation_id"], scene_version=state["scene_version"],
                observation_call_id=latest["after_call"], image_sha256=latest["data"]["image_sha256"],
                agent_call_linked_to_controller=False, control_returned=None)
