"""Drive the original Web handlers from TopAgent, without sockets or real models."""
from copy import deepcopy
import json
import os
from pathlib import Path
from threading import Event

import pytest

from fixture_stock_web import Backend
from scene_memory import fixed_trial as fx
from scene_memory.stock_web import StockWeb
from scripts.field619 import fixed_host as field
from scripts.field619 import stock_preview
from test_fixed_run import installed, _approved
from test_fixed_bridge import arm_pane, logs, _request, _start
from test_topagent_fixed import (approved, transfer_case, recorder, fake, snapshot, _BASE, _operator)


@pytest.fixture
def case(approved):
    base = os.environ.get("FIXED_619_STATION_SOURCE")
    if not base:
        pytest.skip("FIXED_619_STATION_SOURCE for original web source required")
    adapter, host, trial, sensor = approved
    backend = Backend(Path(base))
    return StockWeb(adapter, backend), backend, trial, sensor


def select(case, action="grasp"):
    web, backend, trial, sensor = case
    op = dict(_operator(action), **trial.child(action), activity="idle")
    op.pop("observed_monotonic_s")
    if action == "place":
        op.update(holding_after_call_id=trial.child("grasp")["call_id"], holding_ref="witness-held")
    ref = "review-" + action
    field.record_selection(web.host, action=action, operator_record=op, review_ref=ref)
    backend.frame = trial.views[-1]["capture"]["web_frame_id"]
    return web.preview(ref)


def exercise(case, action):
    web, backend, trial, sensor = case
    plan = select(case, action)
    assert plan.call_id == trial.child(action)["call_id"] and plan.frame == backend.frame
    assert backend.session.selection.token not in repr(plan)
    out = web.submit(plan.approval_ref, operator="operator-a")
    assert out["sent"] is False and out["physical_result_verified"] is False
    req = out["request"]
    assert out["parent"] == trial.parent and req["call_id"] == plan.call_id
    # Only the test emulates transport events for the offline host trial.
    trial.dispatched(req, invocation_ref=out["invocation_ref"], native_args=out["native_args"],
                     sent_ns=fx.time_ns(), sent_s=sensor.clock, clock_id=trial.meta["clock_id"])
    sensor.clock = 31.19 if action == "grasp" else 32.19
    status, raw = web.receipts[-1]
    assert status == 200 and json.loads(raw) == out["web_reply"]
    trial.reply(req, invocation_ref=out["invocation_ref"], exit_code=0, stdout=raw)
    return plan


def test_original_web_cycle_native_host(case, record_property):
    web, backend, trial, sensor = case
    grasp = exercise(case, "grasp")
    assert backend.session.skill_carries["right"].plan is backend.planned[0]
    assert trial.stage == "view2" and web.host.lease.owner
    place = exercise(case, "place")
    assert place.frame > grasp.frame and backend.performed == ["grasp", "place"]
    assert not backend.session.skill_carries and trial.stage == "handoff"
    assert web.host.lease.owner
    sensor.clock = 33.19
    trial.handoff(dict(_operator("place", True), **trial.child("place"),
                       activity="idle", observed_monotonic_s=33.16))
    trial.observe(trial.observation_call(3))
    review = deepcopy(trial.summary()["review_template"])
    review.update(reviewer="witness", review_ref="outside-camera", recorded_ns=_BASE+4_000_000_000,
                  checks=dict.fromkeys(review["checks"], True))
    web.host.return_control(review=review)
    assert not web.host.lease.owner and not web.host.session.state["verified_actions"]
    assert not any(path in ("/classic", "/preview", "/execute", "/reset") for _, path in backend.requests)
    record_property("stock_web_memory_cycle", json.dumps(dict(
        parent=trial.parent, children=[grasp.call_id, place.call_id], frames=[grasp.frame, place.frame],
        routes=backend.requests, fixture_responses=[json.loads(r) for _, r in web.receipts],
        synthetic=True, physical_verified=False, network_requests=0)))


@pytest.mark.parametrize("reason", ["wrong_approval", "expired", "changed_point", "foreign_owner",
                                    "ticket_replaced", "competing_controller", "stop"])
def test_no_retry_or_unapproved_submission(case, reason):
    web, backend, trial, sensor = case
    approval = select(case).approval_ref
    if reason == "wrong_approval":
        approval += "0"
    elif reason == "expired":
        sensor.clock += .3
    elif reason == "changed_point":
        trial.pending[0]["request"]["x"] += 1
    elif reason == "foreign_owner":
        web.host.lease.release(web.host.lease.owner)
    elif reason == "ticket_replaced":
        backend.session.selection = None
    elif reason == "competing_controller":
        web.host.active_controllers = lambda: ["nav"]
    else:
        assert web.stop() and backend.session.stop.is_set()
    with pytest.raises(ValueError):
        web.submit(approval, operator="operator-a")
    with pytest.raises(ValueError, match="stock_web_hold"):
        web.submit(approval, operator="operator-a")
    if reason == "ticket_replaced":
        assert web.receipts[0][0] == 200 and json.loads(web.receipts[0][1])["status"] == "failed"
    else:
        assert not web.receipts and ("POST", "/skills/execute") not in backend.requests
    assert not backend.performed


def test_pending_execute_keeps_same_client_alive(case):
    web, backend, trial, sensor = case
    plan = select(case)
    refreshed = Event()
    request = backend.request

    def observe(*args):
        result = request(*args)
        if args[1] == "/status" and backend.session.lock.locked():
            refreshed.set()
        return result

    def engage():
        backend.session.beat -= 2
        assert refreshed.wait(1)

    backend.request = observe
    backend.on_engage = engage
    web.submit(plan.approval_ref, operator="operator-a")
    assert backend.performed == ["grasp"] and refreshed.is_set()


@pytest.mark.parametrize("loss", ["heartbeat", "timeout", "stop", "owner"])
def test_indeterminate_or_late_reply_is_never_replayed(case, loss):
    web, backend, trial, sensor = case
    plan = select(case)
    request = backend.request
    interrupted = Event()

    def intercept(*args):
        if loss == "heartbeat" and args[1] == "/status" and backend.session.lock.locked():
            interrupted.set()
            raise TimeoutError
        result = request(*args)
        if args[1] == "/skills/execute":
            if loss == "timeout":
                raise TimeoutError
            if loss == "stop":
                assert web.stop()
            if loss == "owner":
                web.host.lease.release(web.host.lease.owner)
        return result

    if loss == "heartbeat":
        backend.on_engage = lambda: interrupted.wait(1)
    backend.request = intercept
    with pytest.raises((TimeoutError, ValueError)):
        web.submit(plan.approval_ref, operator="operator-a")
    with pytest.raises(ValueError, match="stock_web_hold"):
        web.submit(plan.approval_ref, operator="operator-a")
    assert backend.requests.count(("POST", "/skills/execute")) == 1
    assert trial.stage != "view2"
    if loss != "owner":
        assert web.host.lease.owner
    if loss != "timeout":
        assert json.loads(web.receipts[0][1])["status"] == "completed"


@pytest.mark.parametrize("change", ["bridge", "depth"])
def test_place_needs_same_real_geometry(case, change):
    web, backend, trial, sensor = case
    exercise(case, "grasp")
    if change == "bridge":
        backend.identity = "replacement"
    else:
        backend.estimated_depth = True
    with pytest.raises(ValueError, match="estimated_place"):
        select(case, "place")
    assert backend.performed == ["grasp"] and web.host.lease.owner


@pytest.mark.parametrize("delay", [False, True])
def test_field_preview_from_registered_click_cannot_execute(installed, monkeypatch, delay):
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("FIXED_619_STATION_SOURCE required")
    run, sensor = _approved(installed)
    original = fx.begin_bridge
    monkeypatch.setattr(fx, "begin_bridge", lambda *a, **kw: dict(original(*a, **kw), stock_preview_only=True))
    trial = run.adapter.trial
    backend = Backend(Path(source))
    displayed = []

    class MemoryHTTP:
        def __init__(self, address, port, timeout):
            assert address == "127.0.0.1" and port == 18766 and timeout == .85
            self.sock = self

        def connect(self):
            if delay and trial.pending:
                sensor.clock += .30

        def settimeout(self, seconds):
            assert seconds == 30

        def request(self, method, path, headers, body):
            assert not self.auto_open
            if path == "/skills/preview":
                backend.frame = trial.views[0]["capture"]["web_frame_id"]
                assert json.loads(body)["request"]["frame"] == backend.frame
                sensor.clock += .45
            self.status, self.headers, self.raw = backend.request(method, path, headers, body)

        def getresponse(self):
            return self

        def getheaders(self):
            return self.headers

        def read(self, length):
            return self.raw[:length]

        def close(self):
            pass

    monkeypatch.setattr(stock_preview, "HTTPConnection", MemoryHTTP)
    monkeypatch.setattr(stock_preview, "_show", displayed.append)
    op = dict(_operator("grasp"), **trial.child("grasp"), activity="idle")
    op.pop("observed_monotonic_s")
    if delay:
        with pytest.raises(ValueError, match="expired_frame"):
            stock_preview._once(run, op)
        assert ("POST", "/skills/preview") not in backend.requests
    else:
        row = stock_preview._once(run, op)
        assert row["status"] == "preview_only" and not row["action_sent"]
        assert row["frame_age_at_preview_return_ms"] > 450 and row["preview_ms"] == 450
        assert backend.requests == [("GET", "/"), ("POST", "/status"), ("POST", "/skills/preview")]
        assert displayed[0].call_id == row["call_id"] == trial.child("grasp")["call_id"]
        assert displayed[0].jpeg == (trial.folder / "web-preview.jpg").read_bytes()
        stored = (trial.folder / "web-preview.json").read_bytes()
        assert backend.session.selection.token.encode() not in stored and backend.server.key.encode() not in stored
    assert run.stage == "stopped" and trial.stage == "paused" and not backend.performed
    for path in ("/skills/execute", "/execute", "/preview", "/reset", "/skills/preview?execute=1"):
        with pytest.raises(ValueError, match="route_denied"):
            stock_preview.PreviewHTTP(trial).request("POST", path, {}, b"")


def test_original_idle_banner_is_scoped_to_web_preview(arm_pane, snapshot):
    from scene_memory.fixed_bridge import begin_bridge, review_bridge_start, stock_preview_pane
    from scene_memory.fixed_window_evidence import STANDBY_START
    root, pane = arm_pane
    with stock_preview_pane():
        assert begin_bridge(root, _request("grasp"))["reason"] == "stock_preview_standby_unconfirmed"
        pane.lines[-1] = STANDBY_START
        win = begin_bridge(root, _request("grasp"))
        assert win["stock_preview_only"]
        case = _start(snapshot)
        assert review_bridge_start(**dict(case, window=win))["status"] == "ready"
        pane.lines[-1] = "双臂桥 已发权重 1，动作或保持中".encode()
        assert begin_bridge(root, _request("grasp"))["reason"] == "stock_preview_standby_unconfirmed"
    pane.lines[-1] = STANDBY_START
    assert begin_bridge(root, _request("grasp"))["reason"] == "bridge_startup_unconfirmed"


def test_passive_pane_cannot_authorize_motion(case):
    web, backend, trial, sensor = case
    select(case)
    trial.pending[0]["window"]["stock_preview_only"] = True
    with pytest.raises(ValueError, match="preview_cannot_authorize_submission"):
        web.host.before_submit(selection_ref="review-grasp")
    assert trial.stage == "paused" and not backend.performed


@pytest.mark.parametrize("reason", ["frame_evicted", "no_path", "model_not_ready", "http_403"])
def test_preview_diagnostics_are_specific_but_do_not_log_the_credential(case, reason):
    web, backend, trial, sensor = case
    request = backend.request

    def reject(method, path, headers, body):
        if path == "/skills/preview":
            detail = "无可行路径" if reason == "no_path" else "画面已更新，请重新点选"
            return (403 if reason == "http_403" else 409), {}, json.dumps(
                {"detail": detail + headers["x-g1"]}).encode()
        return request(method, path, headers, body)

    backend.request = reject
    if reason == "model_not_ready":
        backend.session.perception.status = "加载中"
    with pytest.raises(ValueError) as caught:
        select(case)
    assert str(caught.value) == "stock_web_" + reason
    assert not backend.performed and not web.receipts
