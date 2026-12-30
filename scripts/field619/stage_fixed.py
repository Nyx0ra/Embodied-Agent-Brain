"""Build an isolated fixed host with closed story diagnostics. No SSH or deployment."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from . import review_runtime as rt


# Only the test input closure used by the station's guarded rehearsal.
CHECKS = ("scripts/review_619_autocup.py", *(
    "tests/" + name + ".py" for name in """
    fixture_619_status test_dexhand_camera test_field_cup_return test_fixed_bridge
    test_fixed_admission test_fixed_client test_fixed_guard test_fixed_guard_locks
    test_fixed_arm_gate test_fixed_arm_stream test_fixed_window_locks test_fixed_window_evidence
    test_fixed_station test_fixed_lock_backup test_fixed_sender test_fixed_preview_refresh test_fixed_heartbeat
    test_fixed_departure test_station_offline test_fixed_flow test_fixed_viewer_flow test_single_cup_compare_only test_fixed_observation test_fixed_run test_fixed_transfer
    test_fixed_trial test_topagent_fixed fixture_stock_web test_stock_web_client test_stock_web_backend
    test_stock_guarded_engine test_fixed_observation_review test_fixed_receiver_abort
    test_single_cup_vision test_cup_viewer test_cup_sample test_cup_perception
    test_cup_placement test_cup_autonomy test_cup_outcome
    """.split()))
STORIES = ("scripts/field619/story_check.py", *rt.COMPAT, *(
    "scene_memory/" + name + ".py" for name in """
    box_landing guest_setup topagent_guest_story topagent_cleanup_story topagent_borrow_story
    topagent_desk_story topagent_session topagent_story_host v6_cleanup_guard v6_stage_guard
    topagent_shelf_review topagent_shelf_station field_shelf_return operation_view posnav_review posnav_phases field_shared_shelf
    """.split()))
HOST = ("agent_v1/scene_bridge/planning.py", "agent_v1/scene_bridge/budget.py", "agent_v1/observe_only.py")
CONTRACTS = tuple("primitive_vla/" + name + ".py" for name in
                  ("__init__", "contracts", "tools/__init__", "tools/contracts"))


def _inputs(topagent):
    from scripts.review_619_stories import instructions
    from scene_memory.topagent_skills import _tasks
    catalog = json.loads((topagent / "agent_v1/g1_release.json").read_bytes())
    cue = catalog[_tasks(catalog)["shelf"]]["instruction"]
    prompts = instructions()
    if list(prompts) != ["01", "02", "03", "04", "05"] or not all(prompts.values()) or not cue:
        raise ValueError("missing_story_inputs")
    return dict(prompts=prompts, shelf_instruction=cue)


def _verify_openings(files, inventory):
    """Run imports delayed by planning, binding and checkpoint restore in isolation."""
    with TemporaryDirectory(prefix="619-openings-") as folder:
        stage = Path(folder).resolve() / "runtime"
        for name, data in (*files.items(), ("installed.json", inventory)):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
        env.update(BRAIN_619_RELEASE=str(stage / "agent_v1/g1_release.json"), HOME=folder, USERPROFILE=folder, TEMP=folder, TMP=folder,
                   AGENT_V1_BRAIN_ROOT=str(stage / "selector"))
        report = rt._invoke(sys.executable, stage, env, "-m", "scripts.field619.station_check", "--stories-only")
        if (report["status"] != "checked_until_observation" or len(report["stories"]) != 5
                or not all(s["restored"] and s["progress"]["decision"] == "pause" for s in report["stories"])
                or report["external_sends"] or report["model_requests"] or report["device_reads"]):
            raise ValueError("unexpected_station_opening")


def _incident_reference(path, retired_carry=None):
    """Bind the independent offline review to its original files. No approval here."""
    from core.structured_output import strict_json
    from scene_memory.v6_log import _matches, _require, digest
    from .fixed_window import _archive_digest, _incident_kind, _incident_call, _RETURNED_GRASPS, _HANDOFF
    from .read_status import LEGACY_CARRY

    _require(retired_carry in (None, LEGACY_CARRY), "unexpected_retired_channels")
    record = strict_json(path.read_bytes())
    review = record["review"]
    name = review["previous"]
    _require(_matches(record, status="eligible_for_operator_review_only", execution_authorized=False)
             and isinstance(name, str) and name.startswith("window-") and len(name) == 15
             and name[7:].isascii() and name[7:].isdigit()
             and _incident_kind(review) and _matches(review, retry_allowed=False, control_returned=None)
             and (retired_carry is None or _incident_kind(review) == "expired")
             and _matches(_incident_call(review), run_id=review["ref"], task_id="fixed"),
             "independent_incident_review_required")
    folder = path.resolve(strict=True).parent / name
    _require(folder.resolve(strict=True) == folder and _archive_digest(folder) == review["records_sha256"]
             and digest(strict_json((folder / "keeper.json").read_bytes())) == review["keeper_sha256"]
             and sha256((folder / "bridge.log").read_bytes()).hexdigest() == review["log_sha256"]
             and digest(strict_json((folder / "exit.json").read_bytes())) == review["exit_sha256"],
             "different_incident_archive")
    # Do not include original photographs, raw service responses or credentials.
    kind = _incident_kind(review)
    extra = (("accepted", "completed", "last_grasp", "place_dispatched", "physical_result_verified")
             if kind in _RETURNED_GRASPS else ())
    if kind == _HANDOFF:
        extra += ("last_place",)
    return dict({k: review[k] for k in ("ref", "previous", "operator", "keeper_sha256", "exit_sha256",
                "log_sha256", "records_sha256", "query", "retry_allowed", "dispatched", "control_returned",
                "status", *extra)}, retired_carry=retired_carry)


def build(topagent, brain, *, incident_review=None, retired_carry=None):
    report = rt.review_runtime(topagent, brain)
    root = rt.PROJECT_ROOT
    sources = report["sources"]
    revision = sources["topagent"]["head"]
    if rt.TOPAGENT[revision] != "1915506_native_continuation":
        raise ValueError("current_native_host_required")
    files = {}
    for name, info in report["files"].items():
        path = Path(sources[info["source"]]["root"]) / info["source_path"]
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("runtime_changed_during_staging")
        files[name] = data
    for name, data, _ in rt._sources(root, (*CHECKS, *STORIES), "project", lf=True):
        files[name] = data
    for name, data, _ in rt._sources(Path(sources["topagent"]["root"]), HOST, "topagent", lf=True):
        files[name] = data
    for name, data, _ in rt._sources(Path(os.environ.get("PRIMITIVE_VLA_PARENT", root / "third_party")).resolve(), CONTRACTS, "contracts", lf=True):
        files[name] = data
    for entry, source in (("go", "go_transfer"), ("station", "station"), ("arm-stage", "arm-stage")):
        files[entry] = (root / "scripts/field619" / source).read_bytes().replace(b"\r\n", b"\n")
    project_paths = [k for k, v in report["files"].items() if v["source"] == "project"]
    changed = bool(rt._git(root, "status", "--porcelain", "--untracked-files=all", "--",
                           *project_paths, *CHECKS, *STORIES, "scripts/field619/go_transfer",
                           "scripts/field619/station", "scripts/field619/arm-stage",
                           "scripts/field619/stage_fixed.py",
                           "scripts/review_619_stories.py", *("third_party/" + p for p in CONTRACTS)))
    navigation = root / "Go2_Embodied_Navigation"
    if rt._git(navigation, "status", "--porcelain", "--", "navigation_feedback.py"):
        raise ValueError("changed_navigation_feedback")
    inventory = dict(project=sources["project"]["head"], working_tree_changes=changed, topagent=revision,
                     navigation_feedback=rt._git(navigation, "rev-parse", "HEAD"),
                     selector=rt.BRAIN_REVISION, stories=_inputs(Path(sources["topagent"]["root"])),
                     files={k: sha256(v).hexdigest() for k, v in files.items()})
    if incident_review is not None:
        inventory["incident_review"] = _incident_reference(incident_review, retired_carry)
    elif retired_carry is not None:
        raise ValueError("migration_requires_independent_review")
    data = json.dumps(inventory, sort_keys=True, indent=2).encode()
    _verify_openings(files, data)
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as package:
        for name, buf in files.items():
            package.writestr(name, buf)
        package.writestr("installed.json", data)
    return stream.getvalue(), inventory


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--topagent", required=True, type=Path)
    parser.add_argument("--brain", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--incident-review", type=Path, help="Independent review next to a retained window copy")
    parser.add_argument("--retired-carry", help="Reviewed former carry directory relative to ~/robot, if relocated")
    args = parser.parse_args(argv)
    if args.out.resolve().is_relative_to(rt.PROJECT_ROOT) or args.out.suffix != ".zip":
        parser.error("Use a new .zip file outside the project.")
    package, inventory = build(args.topagent, args.brain, incident_review=args.incident_review,
                               retired_carry=args.retired_carry)
    with args.out.open("xb") as file:
        file.write(package)
    print(json.dumps(dict(files=len(inventory["files"]), sha256=sha256(package).hexdigest(),
                          project=inventory["project"], working_tree_changes=inventory["working_tree_changes"])))


if __name__ == "__main__":
    main()
