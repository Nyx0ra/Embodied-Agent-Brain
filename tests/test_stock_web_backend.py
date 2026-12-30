"""Verify the reviewed Web lifecycle in memory with no endpoints or real devices."""
import json
import os
from pathlib import Path
import re

import pytest

from fixture_stock_web import Backend


@pytest.fixture
def backend():
    source = os.environ.get("FIXED_619_STATION_SOURCE")
    if not source:
        pytest.skip("Set FIXED_619_STATION_SOURCE to the reviewed local G1config snapshot")
    backend = Backend(Path(source))
    code, headers, page = backend.request("GET", "/", {}, b"")
    assert code == 200 and headers["Cache-Control"] == "no-store"
    key = re.search(rb'name="g1-key" content="([^"]+)"', page).group(1).decode()
    backend.headers = {"x-g1": key, "content-type": "application/json"}
    return backend


def post(b, path, data=None, code=200):
    body = json.dumps(data).encode() if data is not None else b""
    status, _, reply = b.request("POST", path, b.headers, body)
    assert status == code
    return json.loads(reply)


def select(b, action="grasp", hand="right"):
    code, headers, jpg = b.request("GET", "/live.jpg", {}, b"")
    assert code == 200 and jpg.startswith(b"\xff\xd8")
    req = dict(action=action, hand=hand, x=200, y=250, frame=int(headers["X-Frame"]))
    if action == "grasp":
        req["method"] = "auto"
    data = {"client": "A", "request": req}
    info = post(b, "/skills/preview", data)
    assert info["frame"] == req["frame"] > 0
    return info, dict(**data, confirmed=True, token=info["token"])


def test_original_handlers_reuse_plan_and_keep_geometry_for_same_hand(backend):
    b = backend
    grasp, first = select(b)
    assert grasp["real"] and grasp["measured"] and not b.performed
    plan = b.session.selection.prepared.plan
    result = post(b, "/skills/execute", first)
    assert result == dict(action="grasp", hand="right", status="completed", finished=True,
                          verified=False, holding_arms=True, completed_hands=["right"], frame=1)
    assert b.planned == [plan] and b.session.selection is None
    carry = b.session.skill_carries["right"]
    assert carry.plan is plan and carry.hand == "right"
    # Classic status.holding is not the skill carry map.
    assert post(b, "/status", {"client": "A"})["holding"] is None
    assert post(b, "/skills/execute", first)["status"] == "failed"
    other, _ = select(b, "place", "left")
    assert other["estimated_object"] is True
    place, second = select(b, "place")
    assert place["frame"] > grasp["frame"] and place["token"] != grasp["token"]
    assert place["estimated_object"] is place["estimated_depth"] is False
    assert b.session.selection.prepared.carry is carry
    result = post(b, "/skills/execute", second)
    assert result["status"] == "completed" and not result["holding_arms"]
    assert not result["verified"] and not b.session.skill_carries
    assert b.performed == ["grasp", "place"]


def test_stock_middleware_validation_and_busy(backend):
    b = backend
    assert b.request("GET", "/", {"host": "other"}, b"")[0] == 403
    assert b.request("POST", "/stop", {}, b"")[0] == 403
    assert not b.session.stop.is_set()
    _, ticket = select(b)
    post(b, "/skills/execute", dict(ticket, confirmed=1), 422)
    post(b, "/skills/execute", dict(ticket, confirmed=False), 409)
    with b.session.lock:
        assert post(b, "/status", {"client": "A"})["busy"]
        assert post(b, "/skills/execute", ticket)["status"] == "failed"
    assert not b.performed


@pytest.mark.parametrize("reason", ["owner", "token", "point", "stop", "restart", "other_preview", "no_arm"])
def test_invalid_or_displaced_selection_never_performs(backend, reason):
    b = backend
    if reason == "no_arm":
        b.identity = None
    preview, data = select(b)
    assert preview["real"] == (reason != "no_arm")
    if reason == "owner":
        data["client"] = "B"
    elif reason == "token":
        data["token"] += "!"
    elif reason == "point":
        data["request"]["x"] += 1
    elif reason == "stop":
        assert post(b, "/stop") == {"ok": True}
        assert b.session.stop.is_set() and b.session.selection is None
    elif reason == "restart":
        b.identity = "replacement"
    elif reason == "other_preview":
        select(b)
    result = post(b, "/skills/execute", data)
    assert result["status"] == "failed" and not result["completed_hands"]
    assert "预览已失效" in result["error"] and not b.performed


@pytest.mark.parametrize("event", ["heartbeat", "other_client", "stop", "timeout"])
def test_original_guard_during_perform(backend, event):
    b = backend
    _, data = select(b)

    def interrupt():
        if event == "stop":
            post(b, "/stop")
        elif event == "timeout":
            raise TimeoutError("fixture timeout")
        else:
            b.session.beat -= 2
            owner = "A" if event == "heartbeat" else "B"
            assert post(b, "/status", {"client": owner})["busy"]

    b.on_engage = interrupt
    result = post(b, "/skills/execute", data)
    expected = {"heartbeat": "completed", "other_client": "failed", "stop": "cancelled", "timeout": "timeout"}
    assert result["status"] == expected[event]
    if event == "other_client":
        assert "操作端心跳中断" in result["error"]
    assert b.performed == (["grasp"] if event == "heartbeat" else [])
    assert b.session.selection is None and not b.session.lock.locked()
    assert post(b, "/skills/execute", data)["status"] == "failed"
