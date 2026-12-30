"""12/28 owner source contracts, isolated imports, memory-only traffic and a fake clock."""
import contextlib
import errno
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from scene_memory.posnav_review import review_posnav
from scene_memory.single_cup_handoff import review_handoff
from scene_memory.single_cup_move import MOVE_2104, MOVE_SOURCE, PULSES, TRANSPORT_SOURCE, review_move_reply
from scripts.field619.fixed_client import _load, _read
from test_posnav_phases import field20, linked, trial


_EARLIER_MOVE = "6a96ac4c3ca8659379fda11e461ec0b141671a59d9fa87dd5cd5336bc7fad2ac"
_FILES = {
    "navigation": "32cecebda37f64658c1c486bed0e758e043989a67d452ff2fdfe9ce497590681",
    "movement": MOVE_SOURCE,
    "transport/cli": TRANSPORT_SOURCE,
}


class Lease:
    AF_UNIX = object()

    def __init__(self, path):
        self.path = path
        self.sent, self.replies, self.sleeps = [], [], []
        self.connected = self.closed = False
        self.now = 12.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def socket(self, family):
        assert family is self.AF_UNIX and not self.connected
        return contextlib.closing(self)

    def settimeout(self, seconds):
        assert seconds == .45

    def connect(self, name):
        assert name == str(self.path)
        self.connected = True

    def makefile(self, mode):
        assert mode == "rb" and self.connected
        return BytesIO(b"".join((json.dumps(x) + "\n").encode() for x in self.replies))

    def sendall(self, packet):
        assert packet.endswith(b"\n") and not self.closed
        self.sent.append(json.loads(packet))

    def close(self):
        self.closed = True


@pytest.fixture
def owner(tmp_path):
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("requires reviewed 12/28 local G1config files")
    root = Path(source).resolve()
    lease = Lease(tmp_path / "nav.sock")
    station = NS(present=False, calls=[], locks=[])

    class SessionPath(type(tmp_path)):
        def is_socket(self):
            assert self == tmp_path / "station.sock"
            return station.present

    # No owner imports outside the three pinned sources. Even accidental calls
    # to the worker or the live health/arm dependencies cannot reach them.
    imports = {
        ("errno", 0): errno, ("math", 0): math, ("pathlib", 0): NS(Path=SessionPath), ("time", 0): lease,
        ("socket", 0): lease, ("desktop", 0): NS(arm_handoff=NS(connected=lambda: False, release=None)),
        ("fcntl", 0): NS(LOCK_EX=1, LOCK_NB=2, LOCK_SH=4, flock=lambda f,mode: station.locks.append((Path(f.name).name,mode))),
        ("contextlib", 0): contextlib, ("transport.cli", 0): station,
        ("os", 0): NS(environ={"G1_SESSION": str(tmp_path), "G1_MOTION_LOCK": str(tmp_path / "motion.lock")}),
        **{(name, 0): NS() for name in ("health", "select", "subprocess", "sys")},
    }

    revision = sha256((root / "g1config/movement.py").read_bytes()).hexdigest()
    assert revision in (_EARLIER_MOVE, MOVE_2104, MOVE_SOURCE)
    earlier = revision == _EARLIER_MOVE

    def load(name):
        relative = f"g1config/{name}.py"
        data = _read(root, relative, revision if name == "movement" else _FILES[name])
        return _load(compile(data, str(root / relative), "exec", dont_inherit=True), imports)

    nav = load("navigation")
    nav.DIRECTORY = tmp_path
    imports["navigation", 0] = nav
    cli = None if earlier else load("transport/cli")
    if cli is not None:
        station.NotConnected = cli.NotConnected
        station.request = cli.request
    return NS(nav=nav, move=load("movement"), lease=lease, station=station, cli=cli, revision=revision)


def test_original_goal_and_lease_retain_false_stop_on_completion(owner, field20, record_property):
    nav, wire = owner.nav, owner.lease
    cap = field20["capture"]
    plan = {key: cap[key] for key in ("run_id", "task_id", "request_id", "navigation_call_id", "transform_version")}
    plan.update(station=field20["stations"][cap["station_id"]], operation_call_id="op-2")
    dispatch = review_handoff(plan)
    assert dispatch["status"] == "planned" and dispatch["argv"] == ["bash", "run.sh", "nav", *cap["args"]]
    goal = nav.goal_from(dispatch["argv"][3:])
    assert goal == [cap["goal"][k] for k in ("x", "y", "yaw")]
    assert nav.goal_from(["goal"]) is None
    for bad in (["1", "2"], ["1", "nan", "0"], ["1", "2", "180"]):
        with pytest.raises(ValueError):
            nav.goal_from(bad)
    wire.replies = [dict(status="prepared"), dict(status="running", stage="walk"),
                    dict(status="running", stage="settle"), json.loads(cap["stdout"])]
    guards, locks, reports = [], [], []
    reply = nav.request(wire.path, "memory", goal, guard=lambda: guards.append(len(wire.sent)),
                        report=reports.append, interlock=locks.append)
    assert wire.closed and wire.sleeps == [.06, .06]
    assert guards == [0, 1, 2, 3] and locks == [True, False]
    assert wire.sent == [dict(key="memory", op=op, goal=None if op == "prepare" else goal)
                         for op in ("prepare", "go", "beat", "beat")]
    assert reply["stop_verified"] is False
    review = review_handoff(plan, capture=dict(cap, argv=dispatch["argv"], stdout=json.dumps(reply)))
    assert review["status"] == "paused" and not review["ready_for_fixed"]
    result = review["navigation"]
    assert result["action_arrived"] and not result["stop_verified"] and not result["execution_authorized"]
    record_property("g1config_nav_memory", "original_goal_prepare_go_two_beats_no_stop_proof")


@pytest.mark.parametrize("failure", ["not_ready", "failed", "timeout", "lost_reply"])
def test_original_navigation_failure_never_reissues_goal(owner, tmp_path, failure):
    wire = owner.lease
    (tmp_path / "key").write_text("memory", encoding="utf-8")
    wire.replies = [dict(status="prepared")]
    if failure == "not_ready":
        wire.replies = [dict(status="busy")]
        with pytest.raises(ValueError, match="导航未就绪"):
            owner.nav.command(["1", "2", "0"], directory=tmp_path)
        assert wire.closed and [x["op"] for x in wire.sent] == ["prepare"]
        return
    if failure == "failed":
        wire.replies.append(dict(status="failed", reason="goal_clearance_blocked"))
    if failure == "timeout":
        wire.replies.append(dict(status="running", stage="walk"))
        wire.sleep = lambda seconds: setattr(wire, "now", wire.now + 186)
    args = ["1", "2", "0"]
    reply = owner.nav.command(args, directory=tmp_path)
    if failure == "failed":
        assert reply == wire.replies[-1]
    else:
        assert reply["status"] == "unknown" and reply["interlock"]
        assert ("超时" if failure == "timeout" else "连接断开") in reply["reason"]
        # A second caller cannot bypass the owner's unconfirmed flag.
        assert owner.nav.command(args, directory=tmp_path)["status"] == "unknown"
    assert wire.closed and [x["op"] for x in wire.sent] == ["prepare", "go"]
    result = review_posnav(dict(stdout=json.dumps(reply), returncode=1, args=args))
    assert result["status"] == "paused" and not result["retry_allowed"] and not result["stop_verified"]


def test_original_all_pulses_match_advice_and_require_a_new_view(owner, record_property):
    assert set(owner.move.VELOCITIES) == set(PULSES)
    for name, (velocity, duration) in PULSES.items():
        events = []
        reply = owner.move.pulse(name, lambda v, d: events.append((v, d)), events.append)
        assert events == [(velocity, duration), owner.lease.now + duration, ((0., 0., 0.), .10)]
        if owner.revision == MOVE_SOURCE:
            assert owner.move.parse_move([name]) == (name, 1)
            assert reply["multiplier"] == 1
            for inconsistent in (2, 5, True, 1.0, "1"):
                changed = dict(reply, velocity=list(velocity), multiplier=inconsistent)
                assert review_move_reply(dict(status="review_adjustment", direction=name),
                                         changed)["status"] == "query_original_only"
        # The CLI serializes tuples as arrays on its output boundary.
        result = review_move_reply(dict(status="review_adjustment", direction=name), json.loads(json.dumps(reply)))
        assert result["status"] == "new_arrival_required"
        assert not any(result[k] for k in ("previous_view_valid", "stop_verified", "retry_allowed", "sent"))
    record_property("g1config_move_memory", "six_original_pulses_zero_then_new_arrival_required")


@pytest.mark.parametrize("fault", ["nonzero", "wait", "zero"])
def test_original_pulse_does_not_retry_lost_acknowledgement(owner, fault):
    sent = []

    def send(velocity, duration):
        sent.append((velocity, duration))
        if fault == ("zero" if velocity == owner.move.ZERO else "nonzero"):
            raise TimeoutError("no response")

    def wait(deadline):
        if fault == "wait":
            raise InterruptedError

    reply = owner.move.pulse("left", send, wait)
    assert sent == [PULSES["left"], (owner.move.ZERO, .10)] and reply["status"] == "unknown"
    result = review_move_reply(dict(status="review_adjustment", direction="left"), reply)
    assert result["status"] == "query_original_only" and not result["retry_allowed"]


def test_unclassified_connection_error_does_not_fall_back(owner, tmp_path):
    def route(directory, args):
        assert directory == tmp_path
        owner.station.calls.append(args)
        raise ConnectionError

    direct = []
    owner.station.request = route
    owner.move.command.__globals__["execute"] = lambda name, *args: direct.append(name)
    owner.station.present = True
    reply = owner.move.command(["turn_right"])
    assert owner.station.calls == [["move", "turn-right"]] and not direct
    assert reply["status"] == "unknown" and reply["stop_verified"] is False
    result = review_move_reply(dict(status="review_adjustment", direction="turn-right"), reply)
    assert result["status"] == "query_original_only" and not result["previous_view_valid"]
    owner.station.present = False
    if owner.revision == MOVE_SOURCE:
        def execute_once(name, guard, handoff, multiplier):
            assert multiplier == 1
            direct.append(name)
        owner.move.command.__globals__["execute"] = execute_once
    owner.move.command(["turn_right"])
    assert direct == ["turn-right"] and len(owner.station.calls) == 1


@pytest.mark.parametrize("stage", ["enoent", "refused", "permission", "send", "reply", "online"])
def test_station_fallback_only_for_proven_prewrite_disconnect(owner, tmp_path, stage, record_property):
    if owner.cli is None:
        pytest.skip("pre-21:04 snapshot has no paired connect refusal handling")
    direct, calls = [], []
    owner.station.present = True

    def connect(path):
        assert path == str(tmp_path / "station.sock")
        calls.append("connect")
        codes = dict(enoent=errno.ENOENT, refused=errno.ECONNREFUSED, permission=errno.EACCES)
        if stage in codes:
            raise OSError(codes[stage], stage)

    def sendall(packet):
        assert json.loads(packet) == ["move", "turn-right"]
        calls.append("write")
        if stage == "send":
            raise ConnectionRefusedError(errno.ECONNREFUSED, "after connect")

    def read_reply(mode):
        assert mode == "rb"
        calls.append("read")
        return BytesIO(b"" if stage == "reply" else b'{"status":"completed"}\n')

    peer = NS(settimeout=lambda seconds: None, connect=connect, sendall=sendall, makefile=read_reply)
    owner.cli.request.__globals__["socket"] = NS(AF_UNIX=1, socket=lambda family: contextlib.nullcontext(peer))
    owner.move.command.__globals__["execute"] = lambda name, *args: direct.append(name)
    reply = owner.move.command(["turn-right"])
    if stage in ("enoent", "refused"):
        assert direct == ["turn-right"] and calls == ["connect"]
        assert owner.station.locks == [("motion.lock", 6), ("move.lock", 3), ("nav.lock", 3)]
        if stage == "refused":
            record_property("single_cup_transport", json.dumps(dict(
                movement_sha256=owner.revision, transport_cli_sha256=TRANSPORT_SOURCE,
                source="memory_connect_refused", original_locks=owner.station.locks, written=False)))
    else:
        assert not direct and not owner.station.locks
        if stage == "permission":
            assert calls == ["connect"] and reply["status"] == "failed" and not reply["dispatched"]
        elif stage == "online":
            assert calls == ["connect", "write", "read"] and reply["status"] == "completed"
        else:
            assert calls.count("write") == 1 and reply["status"] == "unknown" and not reply["stop_verified"]
