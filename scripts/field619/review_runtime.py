"""Verify the fixed-station import closure in a temporary local directory."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENTRY = "scripts.field619.fixed_run"
TOPAGENT = {
    "1caa5e4b3df6148df8120a264395ea01dfcfa6f6": "1915506_native_continuation",
    "1915506e6f1edfa454bf9b44c5d30621775d291d": "1915506_native_continuation",
    "8d83da9ffeb18b534944d7e1925ba40ffe734769": "8d83da9_project_adapter",
}
BRAIN_REVISION = "44ebc78"
BRAIN_SHA256 = "016f2a8c287331bf092dc8ffa8d9ca8fc17cbfb933b3f6bbe712531a5b8a949c"
PREVIOUS = Path("data/station/verified-deployment.json")

# Python files imported by the native registry, including the delayed fixed-host
# factories. No default CLI, simulation scene, V5/CORAL backend or skill client.
HOST = tuple("agent_v1/" + name + ".py" for name in """
    __init__ binding_review clarification dexhand external g1skills hume_search
    integration io_trace llm navigation object_binding object_checks observation
    orchestrator role_labels selection taskplan tools whole_body workstation
    scene_bridge/__init__ scene_bridge/binding scene_bridge/common scene_bridge/continuation
    scene_bridge/coral scene_bridge/cup_layout scene_bridge/effect scene_bridge/handoff
    scene_bridge/memory scene_bridge/preflight scene_bridge/shelf
""".split()) + ("agent_v1/g1_release.json",)

FIELD = tuple("scripts/field619/" + name + ".py" for name in """
    check_fixed check_station_offline fixed_departure fixed_progress fixed_admission fixed_client fixed_host fixed_probe fixed_run fixed_session read_status
    fixed_arm_gate fixed_arm_stream fixed_assembly fixed_service fixed_window fixed_heartbeat
    fixed_station station_check fixed_keeper fixed_driver fixed_lock_backup fixed_launch stock_preview fixed_display fixed_viewer
""".split())
PROJECT = ("core/__init__.py", "core/structured_output.py", *FIELD, *(
    "scene_memory/" + name + ".py" for name in """
    __init__ action_evidence borrowed_cup box_capture_link box_outcome camera_diagnostics cup_memory_trial
    desk_placement desk_reinspection dexhand_camera field_camera field_cup_return fixed_bridge
    fixed_guard fixed_guard_locks fixed_observation fixed_ownership fixed_pixel fixed_sender fixed_transfer fixed_trial
    fixed_window_locks fixed_window_evidence
    g1config_dexhand g1config_status meeting_cleanup observation_request station_frame
    single_cup single_cup_host single_cup_vision stock_web
    cup_autonomy cup_perception cup_placement cup_sample cup_outcome
    table_transfer task_chain topagent_binding topagent_cup_step topagent_cups topagent_cycle
    topagent_effect topagent_entry topagent_fixed topagent_handoff topagent_memory
    topagent_native_slot topagent_fixed_slot topagent_slot_pixel topagent_observation_needs topagent_preflight topagent_preview
    topagent_readonly topagent_relations topagent_scene topagent_shelf topagent_skills
    topagent_steps topagent_table_story v6_chains v6_log
""".split()))
COMPAT = tuple("scene_memory/" + name + ".py" for name in """
    field_rack_review g1_protocol handoff_review topagent_evidence topagent_integration
    topagent_inventory topagent_protection topagent_story v6_alignment v6_navigation
""".split()) + ("Go2_Embodied_Navigation/navigation_feedback.py",)

IMPORT_CHECK = """
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys

def offline(event, args):
    if event.startswith(('socket.', 'winreg.')) or event in (
        'subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.exec', 'os.fork'
    ):
        raise RuntimeError('blocked during fixed runtime import check: ' + event)

sys.addaudithook(offline)
root = Path.cwd()
entry = importlib.util.find_spec('scripts.field619.fixed_run')
if not entry or Path(entry.origin).resolve() != root / 'scripts/field619/fixed_run.py':
    raise RuntimeError('fixed entry did not resolve inside the staged runtime')
from agent_v1.external import ControllerLease
from PIL import Image
from scripts.field619.fixed_run import check, open_fixed_run

result = check()

frames = []
def frame(ctx):
    index = len(frames) + 1
    with BytesIO() as stream:
        Image.new('RGB', (640, 480), (index * 24, 42, 3)).save(stream, 'JPEG')
        jpeg = stream.getvalue()
    frame_hash = sha256(jpeg).hexdigest()
    frames.append(frame_hash)
    return dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                after_call_id=None, serial='runtime-fixture', session='A', frame_id=index,
                baseline_frame_id=index-1, map_version='runtime-fixture', baseline_timestamp_ms=index*100-5,
                device_timestamp_ms=index*100, producer_age_s=.02,
                image_size=[640, 480], sha256=frame_hash), jpeg

def inventory(jpeg, data):
    return dict(data, robot_station='table', held=None, inventory_scope='semantic_2d_only',
                objects={'fixture-bowl': dict(noun='bowl')})

lease = ControllerLease()
host = open_fixed_run(root, enabled=True, run_id='runtime-check', task_id='fixed', noun='bowl',
                      hand='right', method='auto', frame_for=frame, inventory_for_frame=inventory,
                      lease=lease, active_controllers=list)
pending = host.request_approval()
if (len(set(frames)) != 2 or pending['args'] != {'object_id': 'fixture-bowl'} or
    host.session.status != 'waiting_approval' or host.adapter.trial is not None or lease.owner is not None):
    raise RuntimeError('controlled approval boundary was not established')
result['controlled_preapproval'] = dict(status='waiting_approval', jpeg_frames=len(frames), sent=False)
result['python'] = sys.version.split()[0]
result['pillow'] = sys.modules['PIL'].__version__
result['tk'] = sys.modules['tkinter'].TkVersion
result['staged_python_imports'] = sorted(
    Path(module.__file__).resolve().relative_to(root).as_posix()
    for module in tuple(sys.modules.values()) if getattr(module, '__file__', None)
    and Path(module.__file__).resolve().is_relative_to(root)
)
result['python_dependencies'] = {}
for name in ('agent_v1', 'scene_memory', 'core', 'numpy', 'PIL', 'tkinter', 'zmq', 'embodied_pipeline', 'sgtp'):
    module = sys.modules.get(name)
    if module is None:
        continue
    path = Path(module.__file__).resolve()
    if name in ('agent_v1', 'scene_memory', 'core') and not path.is_relative_to(root):
        raise RuntimeError(name + ' did not resolve inside the staged runtime')
    result['python_dependencies'][name] = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
print(json.dumps(result, ensure_ascii=True))
"""


def _git(root, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args],
                                   timeout=15).decode("utf-8").strip()


def _sources(root, names, origin, *, prefix="", lf=False):
    for name in names:
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Unexpected source path: {path}")
        original = path.read_bytes()
        data = original.replace(b"\r\n", b"\n") if lf else original
        if path.suffix == ".py":
            ast.parse(data.decode("utf-8-sig"), filename=name, feature_version=(3, 10))
        else:
            json.loads(data)
        yield prefix + name, data, dict(source=origin, source_path=name,
                                       source_sha256=sha256(original).hexdigest(), sha256=sha256(data).hexdigest())


def _invoke(python, stage, env, *arguments):
    process = subprocess.run([str(python), "-E", "-s", "-B", *arguments], cwd=stage, env=env,
                             capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip() or f"Exit {process.returncode}")
    return json.loads(process.stdout)


def review_runtime(topagent, brain, *, project=PROJECT_ROOT, python=sys.executable, previous=None, checkpoint=None):
    project, topagent, brain = (Path(p).resolve(strict=True) for p in (project, topagent, brain))
    python = Path(python).absolute()  # Preserve the venv interpreter path when it is a symlink.
    if not python.is_file():
        raise ValueError(f"Python interpreter is missing: {python}")
    revision = _git(topagent, "rev-parse", "HEAD")
    if (Path(_git(topagent, "rev-parse", "--show-toplevel")).resolve() != topagent or revision not in TOPAGENT
            or _git(topagent, "status", "--porcelain", "--untracked-files=all", "--", "agent_v1")):
        raise ValueError("Expected clean reviewed TopAgent agent_v1 sources")
    project_revision = _git(project, "rev-parse", "HEAD")
    project_files = (*PROJECT, *COMPAT) if TOPAGENT[revision] == "8d83da9_project_adapter" else PROJECT
    selectors = list(_sources(brain, ("scene_memory/__init__.py",), "brain", prefix="selector/"))
    if selectors[0][2]["sha256"] != BRAIN_SHA256:
        raise ValueError("Expected the original LF Brain selector at 44ebc78")

    previous = Path(previous) if previous is not None else project / PREVIOUS
    prior = json.loads(previous.read_bytes())["files"] if previous.is_file() else {}
    files = {}
    inspection = None
    scratch = Path(gettempdir()).resolve()
    if any(scratch.is_relative_to(root) for root in (project, topagent, brain)):
        raise ValueError("Fixed runtime scratch must be outside the source trees")
    with TemporaryDirectory(dir=scratch, prefix="619-fixed-runtime-") as folder:
        stage = Path(folder).resolve()
        for name, data, meta in (*_sources(project, project_files, "project", lf=True),
                                 *_sources(topagent, HOST, "topagent", lf=True), *selectors):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            files[name] = dict(meta, previous_sha256=prior.get(name))

        env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "SystemDrive") if name in os.environ}
        env.update(HOME=str(stage), USERPROFILE=str(stage), TMP=str(stage), TEMP=str(stage),
                   AGENT_V1_BRAIN_ROOT=str(stage / "selector"))
        guarded = _invoke(python, stage, env, "-c", IMPORT_CHECK)
        check = _invoke(python, stage, env, "-m", ENTRY, "--check")
        if (guarded.get("status") != "assembled" or check.get("status") != "assembled"
                or guarded.get("entry") != TOPAGENT[revision] or check.get("entry") != TOPAGENT[revision]
                or check.get("approvals") != 0 or check.get("model_requests") != 0
                or any(check.get(k) is not False for k in ("sent", "execution_authorized", "physical_result_verified",
                    "camera_checked", "active_bridge_checked", "native_sender_connected"))):
            raise RuntimeError("Unexpected fixed runtime check result")
        if checkpoint is not None:
            # Use the exact same isolated tree for the deferred imports needed
            # after approval. Read the caller's journal in place, never copy it.
            saved = Path(checkpoint).absolute()
            if (not saved.is_file() or saved.resolve(strict=True) != saved
                    or not saved.parent.name.startswith("host-")):
                raise ValueError("Expected an original host checkpoint in the fixed run directory")
            report = _invoke(python, stage, env, "-m", "scripts.field619.fixed_host",
                             "--checkpoint", str(saved), "--root", str(saved.parent.parent))
            if (report.get("query_only") is not True or report.get("resume_allowed") is not False
                    or report.get("physical_result_verified") is not False):
                raise RuntimeError("Expected a read-only journal inspection")
            inspection = {k: report.get(k) for k in ("parent", "query_only", "resume_allowed", "status", "reason",
                          "next_action", "query", "control_returned", "physical_result_verified")}
            inspection.update(checkpoint_sha256=sha256(saved.read_bytes()).hexdigest(),
                              child_ids=[c["call_id"] for c in report["children"]],
                              views=[v["observation_id"] for v in report["observations"]])

    return dict(status="assembled", files=files, python_3_10_syntax_checked=True,
                sources=dict(project=dict(root=str(project), head=project_revision, snapshot="working_tree"),
                             topagent=dict(root=str(topagent), head=revision),
                             brain=dict(root=str(brain), selector_revision=BRAIN_REVISION)),
                previous_manifest=str(previous) if prior else None,
                command=[str(python), "-E", "-s", "-B", "-m", ENTRY, "--check"],
                guarded_import=guarded, check=check, inspection=inspection)


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--topagent", required=True, type=Path, help="Reviewed local TopAgent checkout")
    parser.add_argument("--brain", default=os.environ.get("AGENT_V1_BRAIN_ROOT"),
                        type=Path, help="Original LF selector checkout or AGENT_V1_BRAIN_ROOT")
    parser.add_argument("--python", default=sys.executable, type=Path, help="Existing local Python interpreter")
    parser.add_argument("--checkpoint", type=Path, help="Also inspect a saved host checkpoint in isolation")
    args = parser.parse_args(argv)
    if args.brain is None:
        parser.error("--brain or AGENT_V1_BRAIN_ROOT is required")
    result = review_runtime(args.topagent, args.brain, python=args.python, checkpoint=args.checkpoint)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
