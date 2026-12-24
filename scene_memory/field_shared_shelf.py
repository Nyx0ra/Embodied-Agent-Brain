"""619 B: compare a read-only station snapshot, then review native pending roles.

This adapter never produces argv, grants approval, starts a station or infers a
controller receipt. Imported by the isolated field kit as camera619.field_shared_shelf.
"""
from hashlib import sha256
import json


# sha256(canonical {relative_path:git_blob}) for the 21 reviewed G1config files
# at 0ac769e. Covers the transport guard, shared reader, launcher and handoff.
REVIEWED = "f0aedefdc4f5b42e3649b565740ae3e0fe021d9655a0d5e78f9344ff8dcc28ab"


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
    return dict(status="review_station" if issues else "profile_matches", issues=issues,
                source="G1config", task=task, step=step, snapshot_at=snapshot.get("at"),
                legacy_direct_compatible=False, live_resources_checked=False,
                sent=False, execution_authorized=False, physical_result_verified=False)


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
