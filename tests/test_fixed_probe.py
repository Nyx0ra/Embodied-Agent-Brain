"""Offline fixed-station click checks. Never use a workstation clock or device."""
from contextlib import contextmanager, nullcontext
import json
import sys
from types import SimpleNamespace

import pytest

from scene_memory.dexhand_camera import capture_dexhand_frame
from scene_memory.g1config_status import review_g1config_status
from scripts.field619 import fixed_probe as probe
from test_dexhand_camera import fake
from test_fixed_bridge import CLOCK, _start
from test_fixed_observation import _BASE
from test_fixed_trial import _wire_depth
from test_g1config_status import snapshot


def test_hold_blocks_every_sensor_read(monkeypatch, tmp_path, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("observation attempted while blocked")

    monkeypatch.setitem(sys.modules, "agent_v1", SimpleNamespace(observe_only=SimpleNamespace(
        capture_once=unexpected)))
    monkeypatch.setattr(probe, "_live", unexpected)
    monkeypatch.setattr(probe, "preflight", lambda: dict(probe._CLOSED, status="hold", blockers=["interlock"]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt: "operator-a right bowl")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("DISPLAY", ":offline")
    assert probe.main(["--once"]) == 2
    assert "interlock" in capsys.readouterr().out and not list(tmp_path.iterdir())
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert probe.main(["--once"]) == 2
    assert "local_console_required" in capsys.readouterr().out


def test_preflight_holds_before_preview(monkeypatch, snapshot):
    def sample():
        state = review_g1config_status(snapshot, now=30.1, clock_id=CLOCK)
        return dict(dashboard=state, bridge_evidence=False, window={"reason": "bridge_source_unavailable"})

    monkeypatch.setattr(probe, "read_station", sample)
    report = probe.preflight()
    assert report["status"] == "hold" and "bridge_source_unavailable" in report["blockers"]
    assert not any(report[k] for k in probe._CLOSED)
    _start(snapshot)
    assert probe.preflight()["status"] == "hold"
    snapshot["channels"]["interlock"] = True
    assert "interlock" in probe.preflight()["blockers"]


@pytest.mark.parametrize("text", ["", "operator-a", "operator-a ? cup", "operator-a left ?", "operator-a left cup yes"])
def test_no_default_hand_or_container(text):
    with pytest.raises(ValueError, match="operator_confirmation"):
        probe._assertion(text)


def test_guide_keeps_grasp_and_support_confirmations_separate():
    assert probe._guide("grasp")[1] == dict(
        fully_visible=True, single_empty_light_container=True, point_on_object=True)
    text, flags = probe._guide("place")
    assert flags == dict(fully_visible=True, clear_support=True)
    assert "same hand" in text and "same table" in text
    with pytest.raises(ValueError, match="unexpected_action"):
        probe._live("invalid")


@pytest.fixture
def sample(monkeypatch, fake, snapshot):
    fake.responses, fake.clock = [_wire_depth(3), _wire_depth(4)], 30.46
    depth = []
    meta, jpeg = capture_dexhand_frame("/offline/.camera.sock", on_depth=depth.append)
    meta["depth_file"] = "depth-001.png"
    click = dict(x=250, y=180, bbox_xyxy=[220, 110, 295, 250], displayed_s=30.47,
                 fully_visible=True, single_empty_light_container=True, point_on_object=True,
                 clicked_s=30.5, clicked_ns=_BASE + 500_000_000)
    state = _start(snapshot)
    snapshot.update(started_s=30.54, sampled_s=30.58, observed_unix_ns=_BASE + 580_000_000)
    window = dict(state["window"], start_ns=_BASE + 520_000_000)
    monkeypatch.setattr(probe, "begin_bridge", lambda dex, scope: dict(
        window, run_id=scope["run_id"], task_id=scope["task_id"], call_id=scope["call_id"]))
    monkeypatch.setattr(probe, "prepare_snapshot", lambda: nullcontext(lambda: snapshot))
    monkeypatch.setattr(probe, "_live", lambda: ((meta, jpeg, depth[0]), click))
    monkeypatch.setattr(probe, "workstation_clock_id", lambda: CLOCK)
    monkeypatch.setattr(probe, "monotonic", lambda: 30.6)
    monkeypatch.setattr(probe, "time_ns", lambda: _BASE + 600_000_000)
    return dict(probe._assertion("operator-a right cup"), bridge_ref=probe._identity(window))


@pytest.fixture
def recorded(tmp_path, sample):
    ctx = SimpleNamespace(run_id="r", task_id="fixed", call_id="o1", target=None)
    packet, jpeg = probe._observe(ctx, tmp_path, sample)
    link = dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id)
    (tmp_path / "color.jpg").write_bytes(jpeg)
    probe._save(tmp_path, "camera.json", packet)
    probe._save(tmp_path, "capture.json", dict(packet, **link))
    host = SimpleNamespace(review=lambda p: dict(**link, host_link_verified=True, sent=False,
                           actual_host_request=False, observation_id="fixed:o0001"))
    return tmp_path, host


def test_replay_preserves_pair_and_click_without_motion(recorded, fake, monkeypatch):
    monkeypatch.setattr(probe, "prepare_snapshot", lambda: pytest.fail("live dashboard in replay"))
    result = probe.review(*recorded)
    assert result["status"] == "observation_checked" and not any(result[k] for k in probe._CLOSED)
    assert result["web_frame_id"] == 80004 and result["selection"]["frame_id"] == 95
    assert result["selection"]["depth_m"] == pytest.approx(.741)
    assert result["frame_age_ms"] == 200 and result["click_to_sample_ms"] == 100
    assert len(fake.requests) == 2


def test_only_import_precedes_click_and_failed_sample_stays_closed(monkeypatch, tmp_path, sample):
    order = []
    live = probe._live
    bridge = probe.begin_bridge

    @contextmanager
    def prepare():
        order.append("prepare")

        def read():
            order.append("sample")
            raise TimeoutError

        yield read
        order.append("close")

    monkeypatch.setattr(probe, "prepare_snapshot", prepare)
    monkeypatch.setattr(probe, "_live", lambda: order.append("click") or live())
    monkeypatch.setattr(probe, "begin_bridge", lambda *a: order.append("bridge") or bridge(*a))
    probe._observe(SimpleNamespace(run_id="r", task_id="fixed", call_id="o1", target=None), tmp_path, sample)
    assert order == ["prepare", "click", "bridge", "sample", "close"]
    row = probe._load(tmp_path, "click.json")
    assert row["sample_error"] == "TimeoutError" and "snapshot" not in row
    assert not any(row[k] for k in probe._CLOSED)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(web_frame_id=95),
    lambda r: r.update(image_sha256="a" * 64),
    lambda r: r.update(depth_sha256="b" * 64),
    lambda r: r.update(observation_call_id="foreign"),
    lambda r: r.update(now=30.651, recorded_ns=_BASE + 651_000_000),
    lambda r: r["click"].update(displayed_s=30.51),
    lambda r: r["snapshot"].update(started_s=30.49),
    lambda r: r["window"].update(start_ns=_BASE + 590_000_000),
    lambda r: r["click"].update(x=95),
    lambda r: r["click"].update(fully_visible=False),
    lambda r: r["click"].update(point_on_object=False),
    lambda r: r["window"].update(pid=310),
    lambda r: r["operator"].update(hand="left"),
    lambda r: r["operator"].update(standing_confirmed=False),
    lambda r: r["snapshot"]["channels"].update(nav="exclusive"),
    lambda r: r["window"].update(reason="bridge_source_unavailable"),
    lambda r: r.update(sample_error="TimeoutExpired"),
    lambda r: r.update(sent=True),
])
def test_never_promote_unlinked_or_late_input(recorded, mutation):
    folder, host = recorded
    file = folder / "click.json"
    body = json.loads(file.read_text(encoding="utf-8"))
    mutation(body)
    file.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError):
        probe.review(folder, host)
