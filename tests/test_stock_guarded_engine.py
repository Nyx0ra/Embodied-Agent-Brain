"""In-memory station transfer through reviewed skill, arm and placement code.

No sockets, workers, cameras, real weights or hardware. Synthetic frame geometry,
kinematics, rim planner, servo and feedback cannot establish physical success.
"""
import json
import os
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS

import numpy as np
import pytest

from fixture_stock_web import Backend
from scripts.field619 import fixed_arm_stream as stream
from scripts.field619.fixed_arm_gate import _ArmGate
from scripts.field619.fixed_client import ReceiverBindings
from scripts.field619.fixed_heartbeat import read_current
from scripts.field619.fixed_service import _private_actions, private_module
from scripts.field619.fixed_window import _load as read_immutable
import test_fixed_guard
from test_fixed_arm_stream import ARM, system
from test_fixed_guard import LISTENER
from test_fixed_station import _exercise, station, client, installed, transfer_case, recorder, snapshot, fake


class _Engine(Backend):
    """Share the offline perception and tracking doubles, with a guarded skill receiver only."""

    def __init__(self, base, case, arm):
        deps = self._hardware(base)
        self.identity = [41, 51, 61]
        self.frames = []
        self.carries = []
        self.case = case
        self._geometry(base, deps)
        # All contacts between the gated arm client and drive.dispatch are memory calls.
        arm.guard = case.guard
        arm.window.peer = LISTENER
        arm.proof = stream.arm_proof(folder="memory", peer=LISTENER, address=ARM)
        deps["socket", 0] = NS(socket=arm.sockets, AF_UNIX=1, SHUT_RD=0)
        deps["settings", 0].ARM_SOCKET = ARM
        control = deps["control", 0].client = private_module(base, "control.client", deps)
        drive = private_module(base, "control.drive", deps)
        gate = _ArmGate(drive.dispatch, LISTENER, lambda: True, arm.proof)
        gate._same_peer = lambda conn: conn is arm.accepted
        hw = self.hw = NS(phase="idle", goal=np.zeros(26))
        hw.arm_state = lambda: hw.goal[:14]
        hw.hand_commands = lambda: hw.goal[14:]
        hw.hold = lambda: None
        hw.engage = lambda: setattr(hw, "phase", "active")
        hw.disengage = lambda: setattr(hw, "phase", "idle")
        hw.apply_arms = lambda q, h: setattr(hw, "goal", np.r_[q, h])

        def send(data):
            gate.connection, gate.admission = arm.accepted, arm.admission
            packet = json.loads(data)
            arm.reply = gate.dispatch(hw, packet)
            arm.sent.append(packet)
            if packet["op"] == "engage_right":
                case.calls.append(case.guard._accepted.action)

        arm.on_send = send
        arm.answer = lambda: (json.dumps(arm.reply) + "\n").encode()
        endpoint = stream.service_bridge(control.bridge, guard=case.guard, folder="memory", peer=LISTENER)
        actions = deps["actions", 1] = private_module(base, "skills.actions", deps)
        self.bindings = ReceiverBindings(
            case.guard, session_cls=private_module(base, "session", deps).Session,
            actions_cls=_private_actions(actions.Actions, control, endpoint),
            handler_cls=private_module(base, "skills.service", deps).Handler,
        )

    def _frame(self, number):
        self.frames.append(number)
        if len(self.frames) == 2:
            self.carries.append(self.case.server.actions.session.skill_carries["right"])
            assert self.hw.phase == "active"
        return number,

    def _geometry(self, base, deps):
        # Synthetic flat table, reversible kinematics and controlled grip candidates.
        # Keep upstream surface.support, Carry.from_plan, Routes.place and release_path.
        # Keep the fixture's home wrist and open fingers outside the rim cylinder.
        side_grip = self.case.run.adapter.trial.meta["method"] == "side"
        origin = np.array([-.02, -.25, .135]) if side_grip else np.array([.30, -.30, .24])
        scene = NS(table=origin - [0, 0, .06], normal=np.array([0., 0., 1.]),
                   size=np.array([.08, .10]), height=.10, mask=None)
        scene.for_arm = lambda arm: scene
        self.votes = [1, 2]
        deps["perception.pipeline", 0].Perception = lambda: NS(
            measure=lambda *args: (scene, .9), detector=NS(grasps=lambda *args: self.votes))
        deps["robot.kinematics", 0].Arm = lambda side="right": NS(
            side=side, sign=np.ones(7), mirror=np.diag([1, 1 if side == "right" else -1, 1]),
            lo=np.full(7, -1.), hi=np.ones(7),
            fk=lambda q: (origin + q[:3], np.eye(3), np.array([.18, -.24, .20])),
            tips=lambda h: np.array([[.14, -.03, -.03]] + [[.14, .03, -.03]] * 4),
            ik=lambda p, rotation, q: np.r_[p - origin, np.zeros(4)],
        )
        y, x = np.indices((480, 640))
        points = self.points = np.stack([(x-250)*.001, (y-180)*.001, np.full(x.shape, .741)], axis=2)
        deps["camera", 0].stream.decode = lambda _: (None, points)
        transform = np.eye(4)
        transform[:3, 3] = [.36, -.18, -.641]
        deps["calibration.frames", 0] = NS(K=dict(cx=250, cy=180, fx=741, fy=741),
                                         T=transform, torso=lambda p: p + transform[:3, 3])
        deps["surface", 1] = deps["planning.surface", 0] = private_module(base, "planning.surface", deps)
        # The first three synthetic joints are translations from origin.
        side = NS(OUTWARD=np.array([-.08, -.10, .10, 0., 0., 0., 0.]),
                  TURN=np.array([0., -.08, .08, 0., 0., 0., 0.]))
        deps["", 1] = deps["planning", 0] = NS(side=side)
        deps["clearance", 1] = deps["planning.clearance", 0] = private_module(base, "planning.clearance", deps)
        trajectory = deps["planning.trajectory", 0]
        trajectory.SEED = trajectory.READY = np.zeros(7)
        deps["robot.hand", 0] = NS(OPEN=np.zeros(6))
        self.executed = []

        def follow(segment, cb, *args, **kwargs):
            self.executed.append(segment[-1][0])
            cb("move", *segment[-1][1:])
            if getattr(self, "timeout_on_place", False) and self.case.calls == ["grasp", "place"]:
                raise TimeoutError("关节未跟上目标，已请求保持")

        deps["control.executor", 0].follow = follow
        if side_grip:
            self._side_geometry(base, deps, scene)
        else:
            steps = [self._step(), self._step(), ("fixture grip", np.zeros(7), np.full(6, .5))]
            trajectory.plan_path = lambda *args: NS(
                approach=steps, wrist=origin, rotation=np.eye(3), grasp=NS(point=origin, kind="rim"))
            deps["control.servo", 0].locked_grasp = lambda *a: [(steps[1], steps[2], .32)]
        deps["planning.place", 0] = private_module(base, "planning.place", deps)
        deps["planning.withdraw", 0] = private_module(base, "planning.withdraw", deps)
        deps["control.place", 0].confirm_lift.__globals__["OPEN"] = deps["robot.hand", 0].OPEN
        deps["skills.routes", 0] = deps["routes", 1] = private_module(base, "skills.routes", deps)

    def _side_geometry(self, base, deps, scene):
        # A cylinder with one synthetic detector vote. Use the reviewed side
        # planner and its clearance checks, without hand tables or a tracker.
        scene.table = np.array([.38, -.28, .07])
        scene.basis, scene.camera = np.eye(3)[:2], np.eye(4)
        scene.cloud = scene.table[None, None, :]
        scene.mask = np.zeros((1, 1), dtype=bool)
        angles = np.arange(32) * np.pi / 16
        scene.points = scene.table + np.c_[.04 * np.cos(angles), .04 * np.sin(angles), np.full(32, .058)]
        raw = np.zeros((1, 17))
        raw[0, 0], raw[0, 4:13], raw[0, 13:16] = 1., np.eye(3).ravel(), scene.points[0]
        self.votes = raw
        deps["robot.hand", 0].hand_targets = lambda grasp: (np.zeros(6), np.full(6, .5))
        deps["rim", 1] = deps["", 1].rim = NS(rim=lambda _: pytest.fail("unexpected rim fallback"))
        deps["proposals", 1] = private_module(base, "planning.proposals", deps)
        deps["", 1].side = private_module(base, "planning.side", deps)
        deps["planning.trajectory", 0] = private_module(base, "planning.trajectory", deps)

        # A purely vertical tracking offset must not shift a side grip.
        def visible_offset(shift):
            np.testing.assert_array_equal(shift, np.zeros(3))
            return None

        tracker = NS(stop=Event(), locked=None, check=lambda: None,
                     read=lambda *args: np.array([0., 0., .03]))
        deps["perception.tracking", 0] = NS(
            Tracker=lambda *args: nullcontext(tracker), TOLERANCE=.02, visible_offset=visible_offset)
        deps["control.servo", 0] = private_module(base, "control.servo", deps)

    def install(self, client, port):
        bindings = self.bindings
        session = bindings.Session()
        web = NS(config=NS(app=bindings.web(None, session)))
        skills = NS(actions=bindings.Actions(session), stopping=Event(), server_address=client.path,
                    RequestHandlerClass=bindings.Handler)
        port._bindings, port._servers = bindings, (web, skills)
        bindings.check(self.case.guard, web, skills)
        return skills


@pytest.fixture
def engine(station, client, system, monkeypatch):
    engine = _Engine(Path(client.path).parent.parent, station, system)
    monkeypatch.setattr(test_fixed_guard, "_receiver", lambda case, cli, port: engine.install(cli, port))
    return engine


@pytest.mark.parametrize("station,grip", [("standby", "rim"), ("side_left", "side")], indirect=["station"])
def test_original_handlers_through_agent_guard_and_original_drive(station, grip, client, system, engine, monkeypatch):
    report = _exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place", "durable_release"]
    assert report["receiver_guard"] == "handback_recorded" and not report["physical_result_verified"]
    assert station.guard.phase == "returned" and station.run.adapter.lease.owner is None
    assert engine.hw.phase == "idle" and not station.server.actions.session.skill_carries
    assert len(engine.frames) == 2 and engine.frames[1] > engine.frames[0] > 0
    assert len(station.admitted) == 2 and station.admitted[0] != station.admitted[1]
    root = station.run.adapter.trial.folder
    grasp, place = [json.loads((root / f"{action}-receiver-return.json").read_bytes())["result"]
                    for action in ("grasp", "place")]
    assert grasp["holding_arms"] is True and place["holding_arms"] is False
    assert place["estimated_depth"] is place["estimated_object"] is False
    assert engine.frames == [grasp["frame"], place["frame"]]
    plan = json.loads((root / "place-plan.json").read_bytes())["plan"]
    assert plan["carry"] == vars(engine.carries[0]) and plan["carry"]["kind"] == grip
    assert plan["target_torso_m"] == pytest.approx([.36, -.18, .10])
    assert sum(s[0] == "放置松手" for s in plan["steps"]) == 1
    labels = [step[0] for step in plan["steps"]]
    assert labels.index("放置松手") < labels.index("放置退手")
    if grip == "side":
        call = json.loads((root / "grasp-dispatch.json").read_bytes())
        assert call["native_args"][:3] == ["grasp", "side", "right"]
        assert plan["hand"] == "right" and station.prompts[1][1].startswith("PLACE-LEFT ")
        executed = engine.executed
        assert executed.index("水平伸入") < executed.index("闭合右手") < executed.index("水平撤回")
        assert executed[-(len(labels) - 1):] == labels[1:]
        assert labels.index("放置伸入") < labels.index("放置下降") < labels.index("放置松手")
        # Routes.withdraw returns [] after a side release. Check horizontal
        # retreat actually took place via the reverse release_path.
        assert labels[-1] == "放置退手" and "放置向外撤手" not in labels
        via = plan["steps"][labels.index("放置伸入") - 1]
        assert plan["steps"][-1][1] == pytest.approx(via[1])
        assert plan["steps"][-1][2] == pytest.approx(np.zeros(6))
    else:
        assert labels.index("放置退手") < labels.index("放置向外撤手")
        assert labels[-1] == "放置收回身侧"
    assert [m["op"] for m in system.sent if m["op"].startswith(("engage", "hold", "release"))] == [
        "engage_right", "hold_right", "hold_right", "engage_right", "hold_right", "release_right"]
    assert system.ss_count == 5 and not system.window.rows


@pytest.mark.parametrize("station", ["side_left"], indirect=True)
def test_original_side_receipts_remain_query_free_on_interrupted_handoff(station, client, engine, monkeypatch):
    from scene_memory import fixed_trial as fx
    from scene_memory.fixed_guard import _mark
    from scripts.field619 import fixed_window as window
    import test_fixed_station

    w, run = station.window, station.run
    folder, trial = w.folder, run.adapter.trial.folder
    def interrupt(root, name, row):
        if name != "exit.json":
            return _mark(root, name, row)
        _mark(folder, "interrupted.json", dict(ref=w.ref, check="bridge_locks", reason="ValueError",
              code="window_lock_evidence_unavailable", recorded_ns=fx.time_ns()))
        raise ValueError("fixture_exit_interrupted")

    monkeypatch.setattr(test_fixed_station, "_mark", interrupt)
    with pytest.raises(ValueError, match="fixture_exit_interrupted"):
        _exercise(station, client, monkeypatch)
    run.pause("operator_window_interrupted")
    _mark(folder, "revoked.json", dict(ref=w.ref, at=fx.time_ns(), reason="ValueError"))
    (trial / "camera_diagnostics.jsonl").touch(exist_ok=True)
    report = run.inspect()
    assert station.calls == ["grasp", "place"] and not w.released
    assert report["query"] is report["control_returned"] is None
    assert report["retry_allowed"] is report["physical_result_verified"] is False
    assert report["receiver_guard"] == "hold"

    def replay():
        return window._returned_grasp_evidence(folder, trial, report, read=fx._load, kind=window._HANDOFF)

    assert replay()["invocation_ref"] == fx._load(trial, "grasp-dispatch.json")["invocation_ref"]
    (trial / "view3").mkdir()
    with pytest.raises(ValueError, match="conflicting_place_evidence"):
        replay()
    (trial / "view3").rmdir()
    report["receipts"][1]["holding_ref"] = "wrong"
    with pytest.raises(ValueError, match="different_interrupted_handoff"):
        replay()


@pytest.mark.parametrize("station", ["side_left"], indirect=True)
def test_side_place_timeout_preserves_original_query_and_never_releases(
        station, client, engine, monkeypatch):
    from scene_memory import fixed_trial as fx
    from scene_memory.fixed_guard import _mark
    from scripts.field619 import fixed_window as window

    engine.timeout_on_place = True
    with pytest.raises(ValueError):
        _exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place"] and engine.hw.phase == "active"
    assert station.guard.phase == "hold" and not station.window.released
    report = station.run.inspect()
    folder, trial = station.window.folder, station.run.adapter.trial.folder
    assert report["query"]["invocation_ref"] == fx._load(trial, "place-dispatch.json")["invocation_ref"]
    assert report["retry_allowed"] is report["resume_allowed"] is False
    assert not (trial / "place-exit.json").exists()
    _mark(folder, "revoked.json", dict(ref=station.window.ref, at=fx.time_ns(), reason="ValueError"))
    (trial / "camera_diagnostics.jsonl").touch(exist_ok=True)

    def replay():
        return window._returned_grasp_evidence(folder, trial, report, read=fx._load, kind="place_timeout")

    assert replay()["invocation_ref"] == fx._load(trial, "grasp-dispatch.json")["invocation_ref"]
    (trial / "place-exit.json").touch()
    with pytest.raises(ValueError, match="conflicting_place_evidence"):
        replay()
    (trial / "place-exit.json").unlink()
    (trial / "place.line").write_bytes(b"{}")
    with pytest.raises(ValueError, match="different_quarantined_place_timeout"):
        replay()


@pytest.mark.skipif(os.name != "posix", reason="open inode must survive os.replace")
@pytest.mark.parametrize("station", ["standby"], indirect=True)
@pytest.mark.parametrize("rotating", [False, True], ids=["immutable-control", "current"])
def test_keeper_replacement_after_engage(station, client, engine, monkeypatch, tmp_path, rotating):
    """Reproduce the two window-21 errors through the original in-memory handlers.

    The station fixture substitutes its archive reader. Keep the module-level
    import above to exercise the actual immutable reader as the control.
    """
    current, pending = tmp_path / "current.json", tmp_path / ".renewing"
    for seq, path in enumerate((current, pending)):
        path.write_text(json.dumps({"seq": seq}))
        path.chmod(0o600)
    adapter = station.run.adapter
    controllers = adapter.active_controllers
    fstat, lstat = os.fstat, Path.lstat

    def replace_before_stat(fd):
        if pending.exists():
            os.replace(pending, current)
            assert fstat(fd).st_nlink == 0
        return fstat(fd)

    def detached_lookup(path):
        if path != current:
            return lstat(path)
        with current.open("rb") as stream:
            return replace_before_stat(stream.fileno())

    def check():
        if pending.exists() and engine.hw.phase == "active" and station.guard.phase == "executing":
            with monkeypatch.context() as patch:
                if rotating:
                    patch.setattr(os, "fstat", replace_before_stat)
                    assert read_current(tmp_path) == {"seq": 1}
                else:
                    patch.setattr(Path, "lstat", detached_lookup)
                    read_immutable(tmp_path, "current.json")
        return controllers()

    monkeypatch.setattr(adapter, "active_controllers", check)
    if rotating:
        _exercise(station, client, monkeypatch)
        assert station.calls == ["grasp", "place", "durable_release"]
        assert station.guard.phase == "returned"
    else:
        with pytest.raises(ValueError, match="unexpected_or_late_reply"):
            _exercise(station, client, monkeypatch)
        folder = station.run.adapter.trial.folder
        result = json.loads((folder / "grasp-receiver-return.json").read_bytes())["result"]
        assert result["error"] == "untrusted_station_record" and result["completed_hands"] == []
        assert json.loads((folder / "pause.json").read_bytes())["reason"] == "missing_guarded_service_result"
        assert station.calls == ["grasp"] and station.guard.phase == "hold"
        assert not station.run.inspect()["retry_allowed"]
    assert not pending.exists()


@pytest.mark.parametrize("station", ["standby"], indirect=True)
@pytest.mark.parametrize("fault", ["interpolated", "bridge_change"])
def test_original_grasp_cannot_authorize_inferred_or_changed_place(
        station, client, system, engine, monkeypatch, fault):
    original_send = system.on_send

    def interrupt_after_grasp(data):
        original_send(data)
        if sum(m["op"] == "hold_right" for m in system.sent) == 2:
            if fault == "interpolated":
                # The original planar estimator can still interpolate from the two flanks.
                engine.points[166:195, 236:265] = 0
            else:
                engine.identity = [41, 52, 62]

    system.on_send = interrupt_after_grasp
    with pytest.raises(ValueError):
        _exercise(station, client, monkeypatch)
    root = station.run.adapter.trial.folder
    result = json.loads((root / "place-receiver-return.json").read_bytes())["result"]
    assert result["status"] == "failed" and not result["completed_hands"]
    if fault == "interpolated":
        assert result["estimated_depth"] and result["error"] == "fixed_place_requires_measured_geometry"
    else:
        assert result["error"] == "fixed_grasp_geometry_changed"
    assert station.calls == ["grasp"] and engine.hw.phase == "active"
    assert not (root / "place-plan.json").exists()
    assert station.guard.phase == "hold" and not station.window.released
    assert station.run.adapter.lease.owner and not station.run.inspect()["retry_allowed"]
