"""A matched file snapshot never proves resource availability or authority."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scene_memory import field_shared_shelf as shared
from scene_memory.topagent_skills import SHELF
from scene_memory.v6_log import digest


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.setattr(shared, "REVIEWED", sha256(b'{"a":"b"}').hexdigest())
    return dict(files={"G1config": {"a": {"git_blob": "b"}}}, matched_config_paths=True,
                profile=dict(release_run="release", release_step=40000, instruction="shelf"),
                weights=[dict(task_id="task", step=40000, run="release", artifact_id="one",
                              raw_state_dimension=41, controller_action_dimension=76, weight_sha256="abc")])


def check(snapshot):
    return shared.compare_station(snapshot, release=("task", 40000, (), "shelf"),
                                  artifact="one", weight="abc")


def test_only_shared_profile(snapshot):
    result = check(snapshot)
    assert result["status"] == "profile_matches"
    for k in ("sent", "execution_authorized", "live_resources_checked",
              "legacy_direct_compatible", "physical_result_verified"):
        assert result[k] is False


def test_shelf_release_compares_exact_saved_files_and_preserves_live_requirements(monkeypatch):
    profile = field_profile()
    station = profile["station"]
    run = station["profile"]["release_run"]
    skills = json.dumps({SHELF: station["profile"]}).encode()
    config_sha = sha256(skills).hexdigest()
    meta = dict(task_id=SHELF, raw_state_dimension=41, controller_action_dimension=76,
                weights_sha256=shared.SHELF_WEIGHT, rank=16)
    meta["artifact_id"] = digest(meta)
    monkeypatch.setattr(shared, "SHELF_ARTIFACT", meta["artifact_id"])
    row = dict(task=SHELF, ckpt="ckpt_40000", state=41, action=76, size=1, shelf_sha256=shared.SHELF_WEIGHT,
               path=f"{run}/checkpoints/ckpt_40000/adapter/adapter.safetensors")
    inventory = dict(read_at="earlier", reference_hash={"g1config/G1Skills/configs/skills.json": config_sha},
                     releases={SHELF: dict(step=40000, file_present=True)}, weights=[row])
    adapter = json.dumps(meta).encode()
    saved = shared.review_release_files(inventory, skills, adapter)
    assert saved["status"] == "release_files_match"
    assert not any(saved[k] for k in ("sent", "execution_authorized", "physical_result_verified",
                                      "loaded_weights_verified", "geometry_verified", "level_basis_verified"))
    changed = json.dumps(dict(meta, rank=32)).encode()
    assert shared.review_release_files(inventory, skills, changed)["reason"] == "shelf_adapter_metadata_conflict"
    assert shared.review_release_files(inventory, skills+b" ", adapter)["reason"] == "shelf_config_snapshot_conflict"
    for bad in ([row, row], [dict(row, shelf_sha256="b"*64)], [dict(row, path="different-run")]):
        assert shared.review_release_files(dict(inventory, weights=bad), skills, adapter)["reason"] == (
            "shelf_weight_file_conflict")
    # Saved artifacts cannot supersede a fresh station check or the skill owner's applicability.
    station["weights"][0]["artifact_id"] = meta["artifact_id"]
    profile["release_applicability"]["artifact_id"] = meta["artifact_id"]
    profile["release_files"] = saved
    with pytest.raises(ValueError, match="shelf_release_files_changed"):
        shared._field_profile(profile, "run", "task")
    station["files"]["G1config"]["G1Skills/configs/skills.json"]["sha256"] = config_sha
    station["weights"][0]["path"] = row["path"]
    assert shared._field_profile(profile, "run", "task")["layer_from_top"] == 2
    profile.pop("release_applicability")
    with pytest.raises(ValueError, match="shelf_release_applicability_required"):
        shared._field_profile(profile, "run", "task")


@pytest.mark.parametrize("key,value", [
    ("matched_config_paths", 1), ("files", None), ("files", {"G1Skills": {}}),
    ("profile", {}), ("weights", []), ("weights", [None]),
])
def test_missing_facts(snapshot, key, value):
    assert check(dict(snapshot, **{key: value}))["status"] == "review_station"


@pytest.mark.parametrize("field,value", [
    ("run", "other"), ("step", 40000.0), ("artifact_id", "old"), ("weight_sha256", "other"),
    ("task_id", "other"), ("controller_action_dimension", 41), ("raw_state_dimension", 76),
])
def test_release_pins(snapshot, field, value):
    snapshot["weights"][0][field] = value
    assert "check_unique_deployed_adapter" in check(snapshot)["issues"]


def test_duplicate_checkpoint(snapshot):
    snapshot["weights"] *= 2
    assert "check_unique_deployed_adapter" in check(snapshot)["issues"]


def field_profile(*, station_id="station-rack"):
    """Generated station with a changed, explicitly reviewed file set."""
    host = pytest.importorskip("agent_v1.whole_body")
    release = host.WHOLE_BODY["shelve_bowl"]
    task, step, _, instruction = release
    run = host.RELEASE[task]["release_run"]
    files = {path: dict(git_blob=digest(path)[:40], sha256=digest(path)) for path in shared._STATION_FILES}
    station = dict(at="fixture-date", run_id="run", task_id="task", station_id=station_id,
                   source_kind="sensor_review", source_ref="station-inspection", independent_of_executor=True,
                   measured=True, rack_instance_id="rack-instance", layer_count=4, level_basis="top_down",
                   matched_config_paths=True, files=dict(G1config=files),
                   profile=dict(release_run=run, release_step=step, instruction=instruction),
                   weights=[dict(task_id=task, step=step, run=run, artifact_id=shared.SHELF_ARTIFACT,
                                 weight_sha256=shared.SHELF_WEIGHT, raw_state_dimension=41,
                                 controller_action_dimension=76)])
    code = shared.compare_station(station, release=release, artifact=shared.SHELF_ARTIFACT,
                                  weight=shared.SHELF_WEIGHT)
    fit = dict(source_kind="skill_owner_review", source_ref="release-owner-fixture", station_id=station_id,
               rack_instance_id="rack-instance", layer_count=4, layer_from_top=2,
               start_pose_id="base-" + station_id, clearance_profile_ref="approach-withdrawal-fixture",
               **{k: station["weights"][0][k] for k in ("task_id", "step", "run", "artifact_id", "weight_sha256")})
    return dict(run_id="run", task_id="task", source_ref="field-profile", station_id=station_id,
                bowl_instance_id="pink-instance", rack_instance_id="rack-instance", layer_count=4,
                level_basis="top_down", station=station, release_applicability=fit,
                code_review=dict(source_ref="deployment-review",
                compatible=True, git_blobs_sha256=code["git_blobs_sha256"]))


def site_fit(profile, obs):
    fit = profile["release_applicability"]
    oid = obs["observation_id"]
    return dict(observation_id=oid, image_sha256=obs["data"]["image_sha256"], pose_id=obs["data"]["pose_id"],
                layer_from_top=fit["layer_from_top"], clearance_profile_ref=fit["clearance_profile_ref"],
                entry_evidence_ref=f"entry-{oid}", withdrawal_evidence_ref=f"withdrawal-{oid}")


@pytest.fixture
def inventory_paths(tmp_path, monkeypatch):
    station = field_profile()["station"]
    baseline = tmp_path / "station.json"
    baseline.write_text(json.dumps(station), encoding="utf-8")
    monkeypatch.setattr(shared, "REVIEWED", shared._git_blobs_sha256(station["files"]["G1config"]))
    return tmp_path, tmp_path / "current.json", tmp_path / "health.json", station


def test_new_full_snapshot_and_health_only_report_saved_facts(inventory_paths):
    root, station_file, health_file, station = inventory_paths
    station["files"]["G1config"]["run.sh"] = dict(git_blob="a" * 40, sha256="b" * 64)
    station_file.write_text(json.dumps(station), encoding="utf-8")
    saved_health = dict(service="g1-whole-body-skills", status="ok", state_dim=41, action_dim=76,
                        client_connected=False, session=0, last_error=None, task=SHELF,
                        checkpoint_step=station["profile"]["release_step"], rank=16,
                        instruction=station["profile"]["instruction"],
                        artifact_id=shared.SHELF_ARTIFACT)
    health_file.write_text(json.dumps(saved_health), encoding="utf-8")
    result = shared.review_shelf_archive(root, station=station_file, health=health_file)
    assert result["changed"] == ["run.sh"] and not result["conflicts"]
    assert result["changed_file_hashes"]["run.sh"]["observed_sha256"] == "b" * 64
    assert result["git_blobs_sha256"] != result["baseline"]["git_blobs_sha256"]
    assert result["configured"]["status"] == "configuration_matches"
    assert result["runtime"]["status"] == "shelf_adapter_reported"
    assert result["status"] == "review_station"
    for key in ("loaded_weights_verified", "level_basis_verified", "geometry_verified",
                "sent", "execution_authorized", "physical_result_verified"):
        assert result[key] is False


def test_hash_disagreement_and_cached_tasks_do_not_pass(inventory_paths):
    root, station_file, health_file, station = inventory_paths
    station["files"]["G1config"]["run.sh"]["sha256"] = "b" * 64
    station["weights"][0]["weight_sha256"] = "a" * 64
    station_file.write_text(json.dumps(station), encoding="utf-8")
    health_file.write_text(json.dumps(dict(service="g1-whole-body-skills", status="ok", state_dim=41,
                                           action_dim=76, client_connected=False, session=0,
                                           last_error=None, task=None, cached_tasks=5)), encoding="utf-8")
    result = shared.review_shelf_archive(root, station=station_file, health=health_file)
    assert result["reason"] == "station_file_inventory_conflict"
    assert result["conflicts"] == ["run.sh"] and result["git_blobs_sha256"] is None
    assert result["configured"]["issues"] == ["check_unique_deployed_adapter"]
    assert result["runtime"]["status"] == "no_adapter_reported"
    assert result["loaded_weights_verified"] is False


@pytest.fixture
def story_shelf_pair():
    pytest.importorskip("agent_v1.integration")
    from scene_memory.topagent_relations import review_relations
    from scene_memory.topagent_story import _FRAME
    from test_topagent_observation_needs import shelf_frame

    profile = field_profile()
    catalog = {SHELF: dict(configured=True, instruction_matches=True, release_step=40000,
                           simulation_tools=["shelve_bowl"], field_profile=profile)}
    args = dict(bowl_id="bowl", rack_id="rack", layer=2)
    observations = [dict(subject="world", observation_id="earlier-desk")]
    calls, reviews, audit = {}, {}, []
    for index in (4, 5):
        source = shelf_frame()
        call, oid = f"call{index}", f"obs{index}"
        link = dict(evidence_ref=f"coral:camera:cam:{index}", observation_call_id=call,
                    image_sha256=digest(index))
        source.update(**link, frames=[index], frame_id=index, observation_id=oid, scene_version=index,
                      device_timestamp_ms=100.*index, timestamp_source="exposure", exposure_ns=1_000*index,
                      clock_id="session-clock", after_call_id=None, robot_station=profile["station_id"],
                      pose_id=profile["release_applicability"]["start_pose_id"])
        source["relation_evidence"].update(link)
        data = review_relations(source)
        data["relation_evidence_sha256"] = digest(source["relation_evidence"])
        observations.append(dict(subject="world", observation_id=oid, scene_version=index, seq=index,
                                 target_call_id=None, after_call=call, data=data))
        calls[call] = dict(host="preaction" if index == 5 else None)
        audit.append(dict(event="skill_io", stage="step_review", action_step="step", observation=oid,
                          version=3, args_sha256=digest(args), proposal=dict(decision="review_with_operator")))
        shelf = dict(args, start_pose_ok=True, entry_clear=True, withdrawal_clear=True,
                     **{k: profile[k] for k in ("bowl_instance_id", "rack_instance_id", "level_basis", "layer_count")})
        reviews[oid] = dict(observation_id=oid, independent_of_executor=True, review_ref=f"review-{index}",
                            stage="shelf_pre_action", source_kind="visual_review", station_id="station-rack",
                            facts=dict(shelf=shelf), shelf_fit=site_fit(profile, observations[-1]),
                            **{k: data[k] for k in _FRAME})
    session = SimpleNamespace(run_id="run", task_id="task", audit=audit, state=dict(
        observations=observations, calls=calls, scene_version=5, plan_version=3, story_context=dict(number="05")))
    return session, reviews, catalog, args


def test_only_the_shelf_pair_of_this_step_is_used(story_shelf_pair):
    session, reviews, catalog, args = story_shelf_pair
    result = shared.review_story_shelf(session, step_id="step", args=args, catalog=catalog,
                                       review_for=lambda obs: reviews[obs["observation_id"]])
    assert result["status"] == "preview_only", result
    assert result["observation_ids"] == ["obs4", "obs5"]
    assert result["release_applicability"]["layer_from_top"] == 2
    assert not (result["sent"] or result["execution_authorized"] or result["physical_result_verified"])


@pytest.mark.parametrize("change,reason", [
    ("stage", "current_shelf_stage_required"), ("plan", "shelf_review_for_current_plan_required"),
    ("stale", "shelf_pair_changed_or_reused"), ("old_rack", "shelf_rack_layer_or_stance_unverified"),
    ("wrong_bowl", "shelf_physical_role_conflict"), ("pose", "shelf_rack_layer_or_stance_unverified"),
    ("missing_profile", "shelf_field_profile_required"), ("missing_code", "review_shared_station_code"),
    ("partial", "shelf_station_inventory_incomplete"), ("deployment", "check_unique_deployed_adapter"),
    ("changed_after_review", "review_shared_station_code"),
    ("previous_run", "shelf_station_snapshot_required"), ("previous_task", "shelf_station_snapshot_required"),
    ("other_station", "shelf_station_snapshot_required"), ("not_measured", "shelf_station_snapshot_required"),
    ("executor", "shelf_station_snapshot_required"), ("three_layers", "shelf_layer_convention_conflict"),
    ("exposure_overlap", "shelf_pair_changed_or_reused"), ("wrong_basis", "shelf_layer_convention_conflict"),
    ("missing_applicability", "shelf_release_applicability_required"),
    ("wrong_release_weight", "shelf_release_applicability_mismatch"),
    ("wrong_physical_layer", "shelf_release_target_layer_conflict"),
    ("wrong_start_pose", "shelf_release_start_pose_conflict"),
    ("old_clearance", "shelf_same_view_clearance_required"),
    ("executor_clearance", "shelf_same_view_clearance_required"),
    ("missing_withdrawal_ref", "shelf_same_view_clearance_required"),
    ("static_clearance_ref", "shelf_same_view_clearance_required"),
])
def test_field_story_rejects_mismatched_review_or_deployment(story_shelf_pair, change, reason):
    session, reviews, catalog, args = story_shelf_pair
    profile = catalog[SHELF]["field_profile"]
    files = profile["station"]["files"]["G1config"]
    if change == "stage":
        reviews["obs4"]["stage"] = "desk_return"
    elif change == "plan":
        session.audit[0]["version"] -= 1
    elif change == "stale":
        session.state["observations"][-1]["data"]["image_sha256"] = reviews["obs5"]["image_sha256"] = digest(4)
    elif change == "old_rack":
        reviews["obs4"]["facts"]["shelf"]["layer_count"] = 3
    elif change == "wrong_bowl":
        session.state["observations"][-1]["data"]["objects"]["bowl"]["instance_id"] = "replacement"
    elif change == "pose":
        reviews["obs5"]["facts"]["shelf"]["start_pose_ok"] = False
    elif change == "missing_profile":
        catalog[SHELF].pop("field_profile")
    elif change == "missing_code":
        profile.pop("code_review")
    elif change == "partial":
        files.pop("guard.sh")
    elif change == "deployment":
        profile["station"]["weights"][0]["weight_sha256"] = "0"*64
    elif change == "previous_run":
        profile["station"]["run_id"] = "other-run"
    elif change == "previous_task":
        profile["station"]["task_id"] = "previous-task"
    elif change == "other_station":
        profile["station"]["station_id"] = "other-station"
    elif change == "not_measured":
        profile["station"].pop("measured")
    elif change == "executor":
        profile["station"]["source_kind"] = "executor"
    elif change == "three_layers":
        profile["station"]["layer_count"] = profile["layer_count"] = 3
    elif change == "wrong_basis":
        profile["station"]["level_basis"] = "bottom_up"
    elif change == "exposure_overlap":
        for obs in session.state["observations"][-2:]:
            obs["data"]["exposure_error_ns"] = 500
    elif change == "missing_applicability":
        profile.pop("release_applicability")
    elif change == "wrong_release_weight":
        profile["release_applicability"]["weight_sha256"] = "f" * 64
    elif change == "wrong_physical_layer":
        profile["station"]["level_basis"] = profile["level_basis"] = "bottom_up"
        for review in reviews.values():
            review["facts"]["shelf"]["level_basis"] = "bottom_up"
    elif change == "wrong_start_pose":
        session.state["observations"][-1]["data"]["pose_id"] = "nearby-pose"
    elif change == "old_clearance":
        reviews["obs5"]["shelf_fit"] = reviews["obs4"]["shelf_fit"]
    elif change == "executor_clearance":
        reviews["obs5"]["source_kind"] = "executor"
    elif change == "missing_withdrawal_ref":
        reviews["obs5"]["shelf_fit"].pop("withdrawal_evidence_ref")
    elif change == "static_clearance_ref":
        reviews["obs5"]["shelf_fit"]["entry_evidence_ref"] = profile["release_applicability"]["clearance_profile_ref"]
    else:
        files["guard.sh"]["git_blob"] = "e"*40
    result = shared.review_story_shelf(session, step_id="step", args=args, catalog=catalog,
                                       review_for=lambda obs: reviews[obs["observation_id"]])
    assert result["status"] == "needs_observation" and result["reason"] == reason, result


def test_bottom_up_second_layer_can_only_use_release_for_third_from_top(story_shelf_pair):
    session, reviews, catalog, args = story_shelf_pair
    profile = catalog[SHELF]["field_profile"]
    profile["station"]["level_basis"] = profile["level_basis"] = "bottom_up"
    profile["release_applicability"]["layer_from_top"] = 3
    for review in reviews.values():
        review["facts"]["shelf"]["level_basis"] = "bottom_up"
        review["shelf_fit"]["layer_from_top"] = 3
    result = shared.review_story_shelf(session, step_id="step", args=args, catalog=catalog,
                                       review_for=lambda obs: reviews[obs["observation_id"]])
    assert result["status"] == "preview_only", result
    assert result["release_applicability"]["layer_from_top"] == 3


def test_old_snapshot_does_not_become_current_via_a_new_outer_profile(story_shelf_pair):
    session, reviews, catalog, args = story_shelf_pair
    catalog[SHELF]["field_profile"]["station"]["run_id"] = "earlier-run"
    result = shared.review_story_shelf(session, step_id="step", args=args, catalog=catalog,
                                       review_for=lambda obs: reviews[obs["observation_id"]])
    assert result["status"] == "needs_observation" and result["reason"] == "shelf_station_snapshot_required"
