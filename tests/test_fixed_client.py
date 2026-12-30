"""Exact workstation client bytes, isolated owner, no real sockets, services or images."""
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import pytest
from PIL import Image

from scene_memory.fixed_sender import projected_line, review_write_refusal
from scripts.field619.fixed_client import OriginalClient
from scripts.field619 import fixed_client, fixed_session
from test_dexhand_camera import _wire
from test_fixed_run import _approved, _operator, _select, installed, transfer_case, recorder, snapshot, fake


@pytest.fixture
def client():
    root = os.environ.get("FIXED_619_STATION_SOURCE")
    if not root:
        pytest.skip("Requires the original checked CLI and protocol")
    return OriginalClient(Path(root).resolve(), clock=lambda: "c" * 16)


class MemoryOwner:
    AF_UNIX = object()

    def __init__(self, sensor, inv, client, fault=None):
        self.sensor, self.inv, self.client, self.fault = sensor, inv, client, fault
        self.trace = []

    def socket(self, family):
        assert family is self.AF_UNIX and not self.trace
        self.trace.append("created")
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.trace.append("closed")

    def settimeout(self, value):
        assert value == 3

    def connect(self, dest):
        assert dest == self.client.path
        self.trace.append("connect")
        if self.fault == "refused":
            raise ConnectionRefusedError
        self.sensor.clock += .25 if self.fault == "delay" else .002
        if self.fault == "lost":
            self.inv.adapter.station_exclusion = None
        if self.fault == "changed_clock":
            self.client.clock = lambda: "d" * 16
        if self.fault == "second_reader":
            self.sensor.owner_change["body_lock"] = None
        if self.fault == "changed_reservation":
            read = self.inv.adapter.station_exclusion
            self.inv.adapter.station_exclusion = lambda: dict(read(), exclusion_ref="another-owner")

    def getsockopt(self, level, name, size):
        assert self.trace == ["created", "connect"] and size == struct.calcsize("3i")
        self.trace.append("peer_identity")
        return struct.pack("3i", 23 if self.fault == "foreign_peer" else 22, 1000, 1000)

    def sendall(self, data):
        if data == b".\n":
            assert self.trace[-1] == "first_write" and self.inv.trial.stage.endswith("-reply")
            self.trace.append("heartbeat")
            return
        assert self.trace[-1] in ("connect", "peer_identity") and data == projected_line(self.inv.call["request"])
        assert self.inv.boundary["at_write_s"] == self.sensor.clock
        self.trace.append("first_write")
        if self.fault == "partial":
            raise BrokenPipeError("may be partial")
        self.sensor.clock += .001

    def select(self, readers, writes, errors, wait):
        assert readers == [self] and not writes and not errors and wait == .15
        if self.fault == "timeout":
            raise TimeoutError("operator timeout")
        return (readers if "heartbeat" in self.trace else [], [], [])

    def makefile(self, mode):
        assert mode == "rb" and self.trace[-1] == "heartbeat"
        req = self.inv.call["request"]
        result = dict(status="completed", finished=True, action=req["action"], hand=req["hand"],
                      completed_hands=[req["hand"]], frame=req["frame"], verified=False)
        if req["action"] == "place":
            result.update(estimated_depth=False, estimated_object=False)
        self.sensor.clock = 31.19 if req["action"] == "grasp" else 32.19
        data = json.dumps(result).encode()
        if self.fault == "duplicate":
            data = b'{"status":"failed",' + data[1:]
        return BytesIO(data + b"\n")


def _station_port(run, client, monkeypatch):
    trial = run.adapter.trial
    site = Path(client.path).parent
    monkeypatch.setattr(fixed_client, "_station_root", lambda: site.parent)
    observed = dict(pid=22, uid=1000, process_ticks=912, socket_id=[12, 13, 14])
    inert = SimpleNamespace(AF_UNIX=1, SOL_SOCKET=1, SO_PEERCRED=17, socket=None)
    monkeypatch.setattr(fixed_client.ExistingSkillOwner, "_interfaces", staticmethod(lambda: (inert, None)))
    monkeypatch.setattr(fixed_client, "workstation_clock_id", client.clock)
    monkeypatch.setattr(fixed_client, "_listener", lambda path, pid: observed)
    monkeypatch.setattr(fixed_client, "listener_identity", lambda: observed.copy())
    monkeypatch.setattr(fixed_client, "_identity", lambda path: trial.pending[0]["window"]["bridge_id"])
    # The port's real socket factory is never invoked. Inject the same inert
    # peer before asking the reviewed client to open its single connection.
    port = fixed_client.ExistingSkillOwner(run)
    client._site = True
    trial.root = site
    return port, observed


def _inert_peer(port, sensor, inv, client, problem=None):
    peer = MemoryOwner(sensor, inv, client, problem)
    port.AF_UNIX, port.socket, port.select = peer.AF_UNIX, peer.socket, peer.select
    return peer


@pytest.mark.parametrize("station", [False, True])
def test_direct_owner_injection_is_blocked(installed, client, station, monkeypatch):
    run, sensor = _approved(installed)
    inv = _select(run, "grasp")
    if station:
        _station_port(run, client, monkeypatch)
    peer = MemoryOwner(sensor, inv, client)
    reason = "pinned_skill_listener_required" if station else "original_station_client_required"
    with pytest.raises(ValueError, match=reason):
        client.invoke_owned(inv, owner=peer)
    with pytest.raises(ValueError, match=reason):
        run.deliver(inv, client=client, owner=peer)
    assert peer.trace == [] and run.stage == "stopped" and run.adapter.lease.owner


@pytest.mark.parametrize("target", ["grasp", "place", "handback"])
def test_original_client_in_host(installed, client, target, record_property, monkeypatch):
    prior = {k: sys.modules.get(k) for k in ("socket", "select", "settings", "skills.cli")}
    run, sensor = _approved(installed)
    trial, traces = run.adapter.trial, []
    port, _ = _station_port(run, client, monkeypatch)
    monkeypatch.setattr(fixed_client, "_load", lambda *a, **k: pytest.fail("post-click CLI load"))
    simulated_click_ns = local_cut_ms = None
    pick = fixed_session.probe._live

    def timed_pick(*args, **kwargs):
        nonlocal simulated_click_ns
        selected = pick(*args, **kwargs)
        simulated_click_ns = perf_counter_ns()
        return selected

    monkeypatch.setattr(fixed_session.probe, "_live", timed_pick)
    for action in ("grasp", "place"):
        inv = _select(run, action)
        if action == target:
            run.adapter.station_exclusion = None

            def timed_cut(*args, check=inv._check, **kwargs):
                nonlocal local_cut_ms
                check(*args, **kwargs)
                local_cut_ms = (perf_counter_ns() - simulated_click_ns) / 1e6

            monkeypatch.setattr(inv, "_check", timed_cut)
            client.stop_before_write(inv)
            evidence = json.loads((trial.folder / (action + "-client-stop.json")).read_bytes())
            assert evidence["trace"] == ["connect_intercepted", "first_write_hook"]
            assert not evidence["socket_opened"] and not evidence["service_reply"]
            assert evidence["invocation_ref"] == inv.call["invocation_ref"] and evidence["exit_code"] == 1
            assert not (trial.folder / (action + ".stdout")).exists()
            assert not (trial.folder / (action + "-dispatch.json")).exists()
            assert not (trial.folder / (action + "-write-refused.json")).exists()
            assert review_write_refusal(trial.folder, action) is None
            with pytest.raises(ValueError, match="unexpected_first_write"):
                client.stop_before_write(inv)
            run.pause("stopped_before_first_write")
            traces.append(evidence["trace"])
            break
        peer = _inert_peer(port, sensor, inv, client)
        run.deliver(inv, client=client, owner=port)
        assert peer.trace == ["created", "connect", "peer_identity", "first_write", "heartbeat", "closed"]
        assert run.adapter.lease.owner and (trial.folder / (action + ".stdout")).is_file()
        assert (trial.folder / (action + ".line")).read_bytes() == (trial.folder / (action + ".stdout")).read_bytes()
        traces.append(peer.trace)
    if target == "handback":
        sensor.clock = 33.19
        run.handback(dict(_operator("place", True), **trial.child("place"),
                          activity="idle", observed_monotonic_s=33.16))
    report = run.inspect()
    assert not report["resume_allowed"] and not report["physical_result_verified"]
    assert report["query"] is None
    if target != "handback":
        assert report["reason"] == "stopped_before_first_write" and run.adapter.lease.owner
        assert report["children"][int(target == "place")]["stopped_before_first_write"]
    else:
        assert report["control_returned"] and report["status"] == "needs_independent_review"
        assert report["handback_exclusion_ref"] == "fixture-dispatcher-only"
        assert run.adapter.lease.owner is None and len(report["observations"]) == 3
    assert all(sys.modules.get(k) is old for k, old in prior.items())
    assert all(c["body_ownership_at_check"] == c["arm_ownership_at_check"] == "fdinfo_verified"
               for c in report["children"] if c["boundary"])
    record_property("client_host_" + target, json.dumps(dict(
        entry=run.entry, parent=report["parent"], children=report["children"], traces=traces,
        status=report["status"], views=report["observations"], checkpoint=run.checkpoint.name,
        source="controlled_frames_state_clock_ownership_and_responses", target=target,
        simulated_click_to_no_send_gate_wall_ms=local_cut_ms,
        prior_grasp_fixture=target != "grasp", external_sends=0, real_connections=0,
        control_returned=report["control_returned"], physical_result_verified=False)))


@pytest.mark.parametrize("fault", ["absent", "lost", "delay", "refused", "partial",
                                   "timeout", "changed_clock", "second_reader", "duplicate"])
def test_stop_at_owner_edge(installed, client, fault, monkeypatch):
    run, sensor = _approved(installed)
    inv = _select(run, "grasp")
    port, _ = _station_port(run, client, monkeypatch)
    if fault == "absent":
        run.adapter.station_exclusion = None
    peer = _inert_peer(port, sensor, inv, client, fault)
    with pytest.raises(ValueError):
        run.deliver(inv, client=client, owner=port)
    report = run.inspect()
    assert run.stage == "stopped" and run.adapter.lease.owner and not report["resume_allowed"]
    assert report["status"] == "paused"
    if fault == "absent":
        assert not peer.trace
    if fault in ("partial", "timeout", "duplicate"):
        assert "first_write" in peer.trace
        assert report["query"]["invocation_ref"] == inv.call["invocation_ref"]
        if fault == "duplicate":
            assert report["reason"] == "different_original_service_reply"
            assert (inv.trial.folder / "grasp.line").read_bytes().count(b'"status"') == 2
            assert next(inv.trial.folder.glob("quarantine-*.stdout")).read_bytes().count(b'"status"') == 1
    else:
        assert "first_write" not in peer.trace
    with pytest.raises(ValueError):
        run.deliver(inv, client=client, owner=port)


@pytest.mark.parametrize("count", [39, 40])
def test_no_inferred_support_after_confirmed_hold(installed, client, monkeypatch, count):
    run, sensor = _approved(installed)
    port, _ = _station_port(run, client, monkeypatch)
    grasp = _select(run, "grasp")
    peer = _inert_peer(port, sensor, grasp, client)
    run.deliver(grasp, client=client, owner=port)
    first = list(peer.trace)
    info, payload = sensor.responses[1].split(b"\n", 1)
    header = json.loads(info)
    patch = Image.new("I;16", (640, 480), 0)
    # Include a valid center. Boundary depths and nearby values just outside
    # the 29 by 29 patch must not rescue a depth hole.
    for i in range(count):
        patch.putpixel((250 + i % 10, 180 + i // 10), 700)
    for x, z in ((248, 180), (249, 1100), (265, 700)):
        patch.putpixel((x, 180), z)
    buf = BytesIO()
    patch.save(buf, "PNG")
    sensor.responses[1] = _wire(dict(header, png=buf.tell()), payload[:header["jpg"]], buf.getvalue())
    if count < 40:
        with pytest.raises(ValueError, match="insufficient_measured_place_depth"):
            _select(run, "place")
        trial = run.adapter.trial
        assert trial.stage == "paused" and not (trial.folder / "place-wire.json").exists()
        assert (trial.folder / "holding.json").is_file() and run.adapter.lease.owner
    else:
        place = _select(run, "place")
        client.stop_before_write(place)
        run.pause("stopped_before_first_write")
        assert run.inspect()["children"][1]["measured_support"]["measured_pixels"] == count
    assert peer.trace == first


@pytest.mark.parametrize("fault", ["foreign_peer", "changed_reservation", "place_delay", "lost_at_return", None])
def test_existing_dispatcher_uses_same_process_and_reservation(installed, client, fault, monkeypatch, record_property):
    """Exercise the station port with no actual POSIX connection or proc reads."""
    run, sensor = _approved(installed)
    trial = run.adapter.trial
    port, observed = _station_port(run, client, monkeypatch)
    traces = []
    for action in ("grasp", "place"):
        inv = _select(run, action)
        problem = "delay" if fault == "place_delay" and action == "place" else fault
        peer = _inert_peer(port, sensor, inv, client, problem)
        traces.append(peer.trace)
        if problem in ("foreign_peer", "changed_reservation", "delay"):
            with pytest.raises(ValueError):
                run.deliver(inv, client=client, owner=port)
            assert peer.trace == ["created", "connect", "peer_identity", "closed"]
            assert run.stage == "stopped" and run.adapter.lease.owner
            assert not (trial.folder / (action + "-dispatch.json")).exists()
            return
        run.deliver(inv, client=client, owner=port)
        assert peer.trace == ["created", "connect", "peer_identity", "first_write", "heartbeat", "closed"]
        assert run.inspect()["children"][int(action == "place")]["skill_listener"] == observed
        assert run.inspect()["children"][int(action == "place")]["service_line_sha256"]

    sensor.clock = 33.19
    operator = dict(_operator("place", True), **trial.child("place"), activity="idle", observed_monotonic_s=33.16)
    if fault == "lost_at_return":
        run.adapter.station_exclusion = None
        with pytest.raises(ValueError, match="missing_handback_reservation"):
            run.handback(operator)
        assert run.adapter.lease.owner and not run.inspect()["control_returned"]
        assert not (trial.folder / "view3").exists()
        return
    run.handback(operator)
    report = run.inspect()
    assert report["handback_exclusion_ref"] == "fixture-dispatcher-only"
    assert report["status"] == "needs_independent_review" and not report["physical_result_verified"]
    record_property("pinned_client_cycle", json.dumps(dict(source="memory_only", traces=traces,
                    handback_exclusion_ref=report["handback_exclusion_ref"],
                    children=report["children"], real_connections=0, real_service_receipts=0)))
