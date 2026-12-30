"""Run the opt-in host and the reviewed CLI against in-memory peers only."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.fixed_sender import projected_line
from scripts.field619 import fixed_host, fixed_run
from scripts.field619.check_fixed import SOURCES
from test_fixed_transfer import (_operator, _window, transfer_case, recorder, snapshot, fake)
from test_fixed_trial import _wire_depth
from test_topagent_fixed import preflight_frames


@pytest.fixture
def installed(transfer_case, tmp_path, monkeypatch):
    pytest.importorskip("agent_v1.external")
    from agent_v1.external import ControllerLease

    make, sensor = transfer_case

    def station(root, *, parent, hand, method, operator, require_wire, managed=None):
        assert hand == "right" and require_wire
        return make(parent, operator, root=root, method=method, require_wire=require_wire, managed=managed)

    frame = preflight_frames(sensor)

    def inventory(jpeg, data):
        return dict(data, robot_station="table", held=None, inventory_scope="semantic_2d_only",
                    objects={"from-real-binding": dict(noun="bowl")})

    monkeypatch.setattr(fixed_host, "open_transfer", station)
    ports = dict(frame_for=frame, inventory_for_frame=inventory, lease=ControllerLease(), active_controllers=list,
                 run_id="check-one", task_id="fixed", hand="right", method="auto", noun="bowl")
    return tmp_path, ports, sensor


def _approved(installed):
    root, ports, sensor = installed
    def reservation():
        return dict(lease_owner=list(ports["lease"].owner), clock_id=run.adapter.trial.meta["clock_id"],
                    bridge_ref=fx.bridge_identity(_window("grasp")), observed_monotonic_s=sensor.clock,
                    exclusion_ref="fixture-dispatcher-only", exclusive_until_handback=True)
    ports["station_exclusion"] = reservation
    run = fixed_run.open_fixed_run(root, enabled=True, **ports)
    pending = run.request_approval()
    assert pending["args"]["object_id"] == "from-real-binding"
    assert run.adapter.trial is None and run.checkpoint.name == "preflight.json"
    run.approve(pending["approval_id"], True, operator="operator-a")
    assert run.inspect()["parent_approval"]["approval_id"] == pending["approval_id"]
    return run, sensor


def _select(run, action):
    trial = run.adapter.trial
    op = dict(_operator(action), **trial.child(action), activity="idle")
    op.pop("observed_monotonic_s")
    if action == "place":
        op.update(holding_after_call_id=trial.child("grasp")["call_id"], holding_ref="person-saw-hold")
    return run.select(action=action, operator_record=op, review_ref="review-" + action)


def test_off_switch_approval_and_restart(installed):
    root, ports, sensor = installed
    assert fixed_run.open_fixed_run(root / "missing") is None
    assert fixed_run.check()["approvals"] == 0
    with pytest.raises(ValueError, match="explicit_fixed_switch"):
        fixed_run.open_fixed_run(root, enabled="false")
    run = fixed_run.open_fixed_run(root, enabled=True, **ports)
    pending = run.request_approval()
    assert len(sensor.requests) == 4  # two advancing preflight pairs
    run.approve(pending["approval_id"], False, operator="operator-a")
    assert not run.adapter.trial and ports["lease"].owner is None and len(sensor.requests) == 4
    with pytest.raises(FileExistsError):
        fixed_run.open_fixed_run(root, enabled=True, **ports)
    with pytest.raises(ValueError, match="no_fixed_parent_pending"):
        run.select(action="grasp", operator_record={}, review_ref="no")


def test_archived_observation_and_real_binding_match_the_original_host_without_opening_a_trial():
    """Keep the original JPEG, timestamps, reviewed inventory and IDs. No approval or action."""
    pytest.importorskip("agent_v1.external")
    from agent_v1.external import ControllerLease
    from agent_v1.orchestrator import Limits
    from collections import deque
    from core.structured_output import strict_json

    evidence = Path(__file__).resolve().parents[1] / "data/observations"
    if not evidence.exists():
        pytest.skip("Original observations stay outside the deployment package")
    for folder in (evidence / "window-00000004", evidence / "window-00000005"):
        view = folder / "view1"
        host, = folder.glob("host-*")
        original = strict_json((host / "host.json").read_bytes())
        state = strict_json((host / "preflight.json").read_bytes())["state"]
        adapter = fixed_host.fixed_host(None, hand=original["hand"], method=original["method"],
            frame_for=lambda ctx: (strict_json((view / "capture.json").read_bytes()), (view / "color.jpg").read_bytes()),
            inventory_for_frame=lambda *_: strict_json((view / "operator-inventory.json").read_bytes()),
            lease=ControllerLease(), active_controllers=list)
        turns = deque([("observe", {}), ("bind_object", {"target_label": original["noun"]})])
        session = adapter.start("Move the " + original["noun"], client=fixed_run.client_for(turns),
            run_id=original["run_id"], task_id=original["task_id"], scene_version=0, limits=Limits())
        session.run(2)
        assert not turns and session.status == "ready" and adapter.trial is None
        assert session.state["observations"] == state["observations"][:1]
        assert session.state["calls"]["fixed.c0002"]["bound"] == state["calls"]["fixed.c0002"]["bound"]


def test_same_fixed_host_reads_cup_sample_without_scripting_an_action_answer(installed):
    root, ports, _ = installed
    ports["noun"] = "cup"
    original = ports["inventory_for_frame"]
    for i, (side, slot) in enumerate((("right","right"), ("left","right"), ("left","center"), ("right","center"))):
        context = dict(noun="cup", reviewed_table="B", operator="operator-a", participant_slot=slot,
                       review_source="operator_visual_review")
        ports["inventory_for_frame"] = lambda jpeg, data: dict(original(jpeg, data), objects={"current":context})
        sample = dict(table="A", noun="cup", operator="operator-a", side=side,
                      source="operator_visual_review", image_sha256=str(i)*64)
        path = root / str(i)
        path.mkdir()
        run = fixed_run.open_fixed_run(path, enabled=True, cup_sample=sample, **ports)
        pending = run.request_approval()
        assert run.comparison["sample_side"] == side and run.comparison["current_slot"] == slot
        assert run.comparison["same_side"] == (slot == side) and not run.adapter.trial
        assert not run.session.state["verified_actions"] and not ports["lease"].owner
        if slot == "center":
            assert pending["skill"] == "fixed_transfer" and pending["args"] == {"object_id":"current"}
        else:
            assert pending is None and run.stage == "comparison_only"
            assert all(c["skill"] != "fixed_transfer" for c in run.session.state["calls"].values())
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if source:
        client = fixed_run.OriginalClient(Path(source).resolve(), clock=lambda: "c"*16)
        run.approve(pending["approval_id"], True, operator="operator-a")
        selected = _select(run, "grasp")
        with pytest.raises(ValueError, match="different_fixed_sender_call"):
            run.deliver(selected, client=client, owner=None)
        client.stop_before_write(selected)
        result = fixed_run._stopped(run)
        assert result["click_to_cutoff_ms"] > 0 and result["measured_scope"] == "intercepted_client_only"
        # A flat depth fixture cannot produce a cup point, even when the operator clicked.
        assert result["stopped_before_first_write"] and result["cup_geometry"]["decision"] == "pause"
        assert result["cup_geometry"]["reason"] == "ambiguous_target_surface"


@pytest.mark.parametrize("method", ["auto", "side"])
def test_console_compares_sample_and_current_cup_and_only_measures_after_cutoff(installed, monkeypatch, method):
    from PIL import Image
    from scripts.field619 import fixed_station
    from test_dexhand_camera import _wire

    root, ports, sensor = installed
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("Requires the checked original client source")
    path = root / "table A.jpg"
    Image.new("RGB", (640, 480), "blue").save(path)
    for mode in ("cup transfer", "bowl observe"):
        with pytest.raises(ValueError, match="cup_comparison_is_observation_only"):
            fixed_station._selection(f"operator-a right {mode} {path}")
    selections = []
    def confirm(jpeg, noun, operator, *, table, physical_submission=False, view=None):
        assert not physical_submission and view == (len(selections) if table == "B" else None)
        assert noun == "cup" and operator == "operator-a"
        selections.append(table)
        if table == "A":
            return "right"
        sensor.clock += .1 if len(selections) == 2 else .2
        return "center"
    monkeypatch.setattr(fixed_run, "_confirm", confirm)
    mode = "side observe" if method == "side" else "observe"
    selected, purpose = fixed_station._selection(f"operator-a right cup {mode} {path}")
    assert purpose == "observe" and selected["cup_sample"]["image_sha256"] == sha256(path.read_bytes()).hexdigest()
    camera = fixed_run.FieldCamera
    monkeypatch.setattr(fixed_run, "FieldCamera", lambda path, task, **kw:
                        camera(path, task, socket_path="/offline/.camera.sock"))
    # Measured synthetic foreground entirely inside the operator's 50 x 60 selection.
    rgb, depth = Image.new("RGB", (640, 480)), Image.new("I;16", (640, 480), 860)
    for image, value in ((rgb, "white"), (depth, 680)):
        image.paste(Image.new(image.mode, (34, 40), value), (238, 170))
    jpg, png = BytesIO(), BytesIO()
    rgb.save(jpg, "JPEG")
    depth.save(png, "PNG")
    meta = json.loads(sensor.responses[1].split(b"\n", 1)[0])
    sensor.responses[1] = _wire(dict(meta, jpg=jpg.tell(), png=png.tell()), jpg.getvalue(), png.getvalue())
    sensor.responses[:0] = [_wire_depth(i) for i in (0, 1, 1, 2)]
    sensor.clock = 30.15
    a = selected["cup_sample"]
    frame, inventory = fixed_run.console_observers(root, ports["run_id"], "cup", "operator-a", cup_sample=a)
    ports.update(frame_for=frame, inventory_for_frame=inventory, noun="cup", cup_sample=a,
                 method=selected.get("method", "auto"))
    run = fixed_run.open_fixed_run(root, enabled=True, **ports)
    approval = run.request_approval()
    assert selections == ["A", "B", "B"] and run.comparison["sample_side"] == "right"
    from scene_memory.single_cup import INSTRUCTION
    assert run.session.messages[1]["content"] == INSTRUCTION
    feedback = [json.loads(m["content"]) for m in run.session.messages if m["role"] == "tool"]
    facts, = [r["data"] for r in feedback if r.get("skill") == "cup_context"]
    assert facts["sample_side"] == "right" and facts["current_slot"] == "center"
    assert "next_skill" not in facts and "destination" not in facts
    run.approve(approval["approval_id"], True, operator="operator-a")
    inv = _select(run, "grasp")
    fixed_run.OriginalClient(Path(source).resolve(), clock=lambda: "c"*16).stop_before_write(inv)
    result = fixed_run._stopped(run)
    comparison = result["cup_geometry"]
    assert inv.call["request"]["method"] == method
    assert result["stopped_before_first_write"] and comparison["decision"] == "comparison_only", str(comparison)
    assert comparison["depth_m"] == pytest.approx(.68) and not comparison["sent"]
    assert "request" not in comparison and "native_args" not in comparison


def test_cross_camera_approval_does_not_open_a_transfer(installed):
    root, ports, sensor = installed
    frame = ports["frame_for"]

    def other_camera(ctx):
        meta, jpeg = frame(ctx)
        return {k: meta[k] for k in ("run_id", "task_id", "observation_call_id", "after_call_id", "serial",
                "session", "frame_id", "baseline_frame_id", "map_version", "baseline_timestamp_ms",
                "device_timestamp_ms", "producer_age_s", "image_size", "sha256")}, jpeg

    ports["frame_for"] = other_camera
    run = fixed_run.open_fixed_run(root, enabled=True, **ports)
    pending = run.request_approval()
    with pytest.raises(ValueError, match="fixed_dexhand_preflight_required"):
        run.approve(pending["approval_id"], True, operator="operator-a")
    assert run.checkpoint.name == "approval-interrupted.json" and run.stage == "stopped"
    assert ports["lease"].owner is None and not run.adapter.trial and len(sensor.requests) == 4


def test_missing_depth_retains_the_selected_pair_and_click_without_entering_submission(installed, monkeypatch):
    run, _ = _approved(installed)
    def missing_depth(*args, **kwargs):
        raise ValueError("missing_pixel_depth")
    monkeypatch.setattr(fixed_run.fixed_session, "fixed_selection", missing_depth)
    with pytest.raises(ValueError, match="missing_pixel_depth"):
        _select(run, "grasp")
    report = run.inspect()
    folder = run.adapter.trial.folder
    raw = json.loads((folder / "grasp-interrupted-selection.json").read_bytes())
    assert raw["click"]["image_sha256"] == sha256((folder / "view1/color.jpg").read_bytes()).hexdigest()
    assert raw["click"]["web_frame_id"] == report["children"][0]["request"]["frame"]
    assert report["reason"] == "missing_pixel_depth" and report["query"] is None
    assert not (folder / "grasp-wire.json").exists() and not report["resume_allowed"]


@pytest.mark.parametrize("loss", ["without_hook", "after_closed"])
def test_conflicting_sender_records_always_query_the_original_child(installed, loss):
    run, _ = _approved(installed)
    inv = _select(run, "grasp")
    call = inv.call
    if loss == "after_closed":
        inv.stop_before_write(projected_line(call["request"]), **call)
        with pytest.raises(ValueError, match="unexpected_write_completion"):
            inv.written()
    else:
        with pytest.raises(ValueError, match="unexpected_or_late_reply"):
            inv.receive_exit(request=call["request"], invocation_ref=call["invocation_ref"],
                             exit_code=None, stdout=b"partial output")
        assert next(run.adapter.trial.folder.glob("quarantine-*.stdout")).read_bytes() == b"partial output"
    report = run.inspect()
    assert report["children"][0]["dispatched"] is None
    assert report["query"]["invocation_ref"] == call["invocation_ref"]
    assert report["next_action"] == "query_original_call_only"
    assert report["reason"] != "stopped_before_first_write" and run.adapter.lease.owner


def test_ownership_diagnostic_has_no_capture_or_status_read(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("passive ownership check must not touch camera, dashboard or controller")

    window = _window("grasp")
    station = fixed_run.check_fixed
    monkeypatch.setattr(station, "source_check", lambda root: SOURCES.copy())
    monkeypatch.setattr(station, "begin_bridge", forbidden)
    monkeypatch.setattr(fixed_run.fixed_session, "current_ownership",
                        lambda active: dict(started_s=10., sampled_s=10.013, pid=active["pid"]))
    monkeypatch.setattr(station, "read_snapshot", forbidden)
    monkeypatch.setattr(fixed_run.fixed_probe, "preflight", forbidden)
    monkeypatch.setattr(fixed_run, "FieldCamera", forbidden)
    monkeypatch.setattr(fixed_run, "check", lambda: dict(status="assembled"))
    assert fixed_run.main(["--sources-only"]) == 0
    assert json.loads(capsys.readouterr().out)["sources"] == SOURCES
    monkeypatch.setattr(station, "begin_bridge", lambda root, request: window)
    assert fixed_run.main(["--ownership-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "ownership_observed" and result["sample_ms"] == 13
    assert not any(result[k] for k in ("sent", "cross_controller_exclusion_verified", "camera_checked",
                                       "dashboard_checked", "real_dispatch_timing_verified"))

    def changed(root):
        raise ValueError("unreviewed_sources grasp/skills/protocol.py, not-an-allowed-path")
    monkeypatch.setattr(station, "source_check", changed)
    assert fixed_run.main(["--ownership-only"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "hold" and result["changed"] == ["grasp/skills/protocol.py"]


def test_console_path_uses_two_distinct_preflights_and_one_closed_click(installed, monkeypatch):
    root, _, sensor = installed
    # Frozen depth fixtures, no real camera, terminal, locks or network.
    sensor.responses[:0] = [_wire_depth(i) for i in (0, 1, 1, 2)]
    sensor.clock = 30.15
    original_camera = fixed_run.FieldCamera
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("Requires the checked original client source")
    client = fixed_run.OriginalClient(Path(source).resolve(), clock=lambda: "c" * 16)
    monkeypatch.setattr(fixed_run.OriginalClient, "workstation", lambda: client)
    monkeypatch.setattr(fixed_run, "FieldCamera", lambda path, task, **kw:
                        original_camera(path, task, socket_path="/offline/.camera.sock"))
    reviewed = []

    def confirm(jpeg, noun, operator, *, physical_submission, view):
        assert not physical_submission and view == len(reviewed) + 1
        reviewed.append(sha256(jpeg).hexdigest())
        sensor.clock = 30.25 if len(reviewed) == 1 else 30.45
        return "bowl"

    folder = root / "console"
    monkeypatch.setattr(fixed_run, "ownership_check", lambda: fixed_run.fixed_probe.preflight())
    monkeypatch.setattr(fixed_run, "_confirm", confirm)
    monkeypatch.setattr("builtins.input", lambda prompt: json.loads(
        next(folder.glob("host-*/preflight.json")).read_bytes())["state"]["pending"]["approval_id"])
    result = fixed_run._observe_only(folder, dict(operator="operator-a", noun="bowl", hand="right"))
    assert result["status"] == "stopped_before_first_write" and not result["projection_only"]
    assert result["client_connection"] == "intercepted"
    closed = json.loads(next(folder.glob("transfer-*/grasp-client-stop.json")).read_bytes())
    assert closed["invocation_ref"] == result["invocation_ref"] and not closed["socket_opened"]
    assert not closed["service_reply"] and not closed["sent"]
    assert closed["trace"] == ["connect_intercepted", "first_write_hook"]
    assert result["query"] is None and result["control_owner"] == "unknown" and result["holding"] is None
    assert result["call_id"] != result["parent"]["call_id"] and not result["retry_allowed"]
    assert result["remaining_frame_ms"] > 0 and len(set(reviewed)) == 2
    age = result["recorded_frame_age_ms"]
    assert age["clicked"] < age["status_started"] <= age["ownership_sampled"] <= age["at_first_write"]
    assert "write_returned" not in age and age["at_first_write"] + result["remaining_frame_ms"] == 250
    assert all((folder / f"view{n}/operator-inventory.json").exists() for n in (1, 2))
    assert not list(folder.glob("transfer-*/*-dispatch.json"))


@pytest.fixture
def original_cli(monkeypatch):
    """Load only the two exact local collaborator files. No import from artifacts or path changes."""
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("Set FIXED_619_STATION_SOURCE to the reviewed local G1config snapshot")
    root = Path(source).resolve()
    assert "artifacts" not in root.parts and root.is_absolute()
    monkeypatch.setitem(sys.modules, "settings", SimpleNamespace(ROOT=Path("/in-memory-only")))
    package = "_619_test_skills"
    monkeypatch.setitem(sys.modules, package, ModuleType(package))
    for name in ("protocol", "cli"):
        checksum = SOURCES["grasp/skills/" + name + ".py"]
        path = root / "grasp" / "skills" / (name + ".py")
        assert path.resolve() == path
        source = path.read_bytes()
        assert sha256(source).hexdigest() == checksum
        module = ModuleType(package + "." + name)
        module.__package__ = package
        monkeypatch.setitem(sys.modules, module.__name__, module)
        # Compile the checked bytes once. Never import a neighboring module or stale .pyc.
        exec(compile(source, str(path), "exec"), vars(module))
    module.socket = module.select = None
    return module


def _invoke(cli, inv, sensor, *, fault=None):
    """The reviewed cli.main owns parsing, request model, heartbeat, errors and output."""
    call = inv.call
    req = call["request"]
    trace = []
    action = req["action"]

    class MemoryOnly:
        def __init__(self, family):
            assert family == "memory"
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def settimeout(self, seconds):
            assert seconds == 3
        def connect(self, target):
            assert target == str(Path("/in-memory-only") / ".skills.sock")
            trace.append("connect")
            if fault == "refused":
                raise ConnectionRefusedError
            sensor.clock += .24 if fault == "slow_connect" else .002

        def sendall(self, data):
            if data == b".\n":
                assert trace[-1] == "fixture_write_return"
                trace.append("heartbeat")
                return
            assert trace == ["connect"]
            trace.append("first_write_hook")
            assert data == projected_line(req)
            if fault == "closed":
                inv.stop_before_write(data, **call)
                raise PermissionError("no send")
            if fault == "altered":
                data = data.replace(b'"x":250', b'"x":251')
            inv.before_first_write(data, **call)
            trace.append("fixture_write_enter")
            sensor.clock += .28 if fault == "slow_write" else .001
            if fault == "partial":
                raise BrokenPipeError("may be partial")
            inv.written()
            trace.append("fixture_write_return")

        def makefile(self, mode):
            assert mode == "rb" and trace[-1] == "heartbeat"
            result = dict(status="completed", finished=True, action=action, hand=req["hand"],
                          completed_hands=[req["hand"]], frame=req["frame"], verified=False)
            if action == "place":
                result.update(estimated_depth=False, estimated_object=False)
            sensor.clock = 31.19 if action == "grasp" else 32.19
            return BytesIO(json.dumps(result).encode() + b"\n")

    def ready(readers, writes, errors, wait):
        assert wait == .15 and not writes and not errors
        if fault == "timeout":
            sensor.clock += 187
        return (readers if "heartbeat" in trace else [], [], [])

    cli.socket = SimpleNamespace(socket=MemoryOnly, AF_UNIX="memory")
    cli.select = SimpleNamespace(select=ready)
    cli.monotonic = lambda: sensor.clock
    stream = StringIO()
    with redirect_stdout(stream):
        code = cli.main(list(call["native_args"]))
    return dict(request=req, invocation_ref=call["invocation_ref"], exit_code=code,
                stdout=stream.getvalue().encode("utf-8"), stderr=b""), trace


def test_original_cli_both_closed_edges_and_controlled_handback(installed, original_cli, record_property):
    run, sensor = _approved(installed)
    trial = run.adapter.trial
    lease = run.adapter.lease
    owner = lease.owner
    traces = []
    for action in ("grasp", "place"):
        inv = _select(run, action)
        raw, trace = _invoke(original_cli, inv, sensor)
        assert raw["exit_code"] == 0 and trace == ["connect", "first_write_hook", "fixture_write_enter",
                                                  "fixture_write_return", "heartbeat"]
        assert inv.boundary["sent"] is False
        inv.receive_exit(**raw)
        assert (trial.folder / (action + ".stdout")).read_bytes() == raw["stdout"]
        assert lease.owner == owner and run.session.pending["call_id"] == trial.parent["call_id"]
        traces.append(trace)
    sensor.clock = 33.19
    run.handback(dict(_operator("place", True), **trial.child("place"),
                      activity="idle", observed_monotonic_s=33.16))
    report = run.inspect()
    assert report["control_returned"] and report["status"] == "needs_independent_review"
    assert not report["resume_allowed"] and not report["physical_result_verified"]
    assert lease.owner is None and not run.session.state["verified_actions"]
    for child in report["children"]:
        assert child["checked_s"] <= child["at_write_s"] < child["write_returned_s"]
        assert child["arm_ownership_at_check"] == "fdinfo_verified"
        assert not child["no_send"] and child["station_exclusion_ref"] == "fixture-dispatcher-only"
        times = child["recorded_frame_age_ms"]
        assert times["registration_complete"] < times["line_prepared"] <= times["checked"]
        assert times["at_first_write"] < times["write_returned"] <= 250
    import agent_v1
    from scripts.field619.review_runtime import review_runtime

    inspection = review_runtime(Path(agent_v1.__file__).resolve().parents[1],
                                os.environ["AGENT_V1_BRAIN_ROOT"], checkpoint=run.checkpoint)["inspection"]
    assert inspection["control_returned"] and inspection["status"] == report["status"]
    assert inspection["parent"] == report["parent"] and inspection["query"] is None
    assert inspection["child_ids"] == [c["call_id"] for c in report["children"]]
    assert inspection["views"] == [v["observation_id"] for v in report["observations"]]
    record_property("fixed_native_cli_cycle", json.dumps(dict(
        entry=run.entry, parent=report["parent"], children=report["children"],
        isolated_inspection=inspection,
        observations=report["observations"], traces=traces, source="original_cli_in_memory_peer",
        external_sends=0, model_requests=0, physical_verified=False, real_sender_connected=False)))
    (trial.folder / "place-wire.json").write_text("{}", encoding="utf-8")
    assert run.inspect()["status"] == "paused"


@pytest.mark.parametrize("target", ["grasp", "place"])
def test_closed_first_write_is_terminal_per_child(installed, original_cli, target, record_property):
    run, sensor = _approved(installed)
    if target == "place":
        first = _select(run, "grasp")
        first.receive_exit(**_invoke(original_cli, first, sensor)[0])
    inv = _select(run, target)
    raw, trace = _invoke(original_cli, inv, sensor, fault="closed")
    assert raw["exit_code"] == 1 and trace == ["connect", "first_write_hook"]
    report = run.inspect()
    child = report["children"][int(target == "place")]
    assert child["stopped_before_first_write"] and child["dispatched"] is False
    assert child["no_send"] and child["station_exclusion_ref"] is None
    assert report["query"] is None and report["status"] == "paused" and run.adapter.lease.owner
    assert not (run.adapter.trial.folder / (target + "-dispatch.json")).exists()
    record_property("fixed_closed_" + target, json.dumps(dict(
        entry=run.entry, parent=report["parent"], child=child, trace=trace,
        prior_grasp_fixture=target == "place", sent=False, real_sender_connected=False,
        native_client="grasp/skills/cli.py", physical_verified=False)))
    # A conflicting partial-write record vetoes even a well-formed no-send marker.
    (run.adapter.trial.folder / (target + "-unknown.json")).write_text("{}", encoding="utf-8")
    assert run.inspect()["query"]["invocation_ref"] == inv.call["invocation_ref"]


@pytest.mark.parametrize("change,reason", [("absent", "workstation_exclusion_required"),
                                            ("expired", "workstation_exclusion_required"),
                                            ("replacement", "workstation_exclusion_changed")])
def test_first_write_requires_continuous_station_exclusion(installed, original_cli, change, reason):
    run, sensor = _approved(installed)
    read = run.adapter.station_exclusion
    if change == "replacement":
        grasp = _select(run, "grasp")
        grasp.receive_exit(**_invoke(original_cli, grasp, sensor)[0])
        run.adapter.station_exclusion = lambda: dict(read(), exclusion_ref="some-new-lease")
    elif change == "expired":
        run.adapter.station_exclusion = lambda: dict(read(), observed_monotonic_s=sensor.clock - .3)
    else:
        run.adapter.station_exclusion = None
    inv = _select(run, "place" if change == "replacement" else "grasp")
    raw, trace = _invoke(original_cli, inv, sensor)
    assert raw["exit_code"] == 1 and trace == ["connect", "first_write_hook"]
    with pytest.raises(ValueError):
        inv.receive_exit(**raw)
    assert run.inspect()["reason"] == reason and run.adapter.lease.owner


@pytest.mark.parametrize("fault,reason", [
    ("refused", "no_matching_write_completion"), ("slow_connect", "expired_frame_at_submission"),
    ("altered", "different_fixed_wire_request"), ("partial", "first_write_outcome_unknown"),
    ("slow_write", "expired_frame_at_submission"), ("timeout", "native_completion_unconfirmed")])
def test_original_client_errors_never_release_or_retry(installed, original_cli, fault, reason):
    run, sensor = _approved(installed)
    inv = _select(run, "grasp")
    raw, trace = _invoke(original_cli, inv, sensor, fault=fault)
    assert raw["exit_code"] == 1
    with pytest.raises(ValueError):
        inv.receive_exit(**raw)
    report = run.inspect()
    assert report["status"] == "paused" and report["reason"] == reason
    assert run.adapter.lease.owner and not report["resume_allowed"]
    assert any(p.read_bytes() == raw["stdout"] for p in run.adapter.trial.folder.glob("*.stdout"))
    if fault in ("partial", "slow_write", "timeout"):
        assert "fixture_write_enter" in trace
        assert report["query"]["invocation_ref"] == inv.call["invocation_ref"]
        assert report["next_action"] == "query_original_call_only"
    else:
        assert "fixture_write_enter" not in trace
    if fault == "partial":
        assert json.loads(raw["stdout"])["status"] == "failed"  # CLI marks sent only after sendall returns.
    if fault in ("slow_connect", "slow_write"):
        times = report["children"][0]["recorded_frame_age_ms"]
        assert times["registration_complete"] <= 250
        assert times["line_prepared" if fault == "slow_connect" else "write_returned"] > 250
    if fault == "timeout":
        assert json.loads(raw["stdout"])["status"] == "unknown"
