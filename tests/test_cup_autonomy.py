"""Exercise 02-A without GUI, model, robot or network. No historical requests replayed."""
import json
from pathlib import Path

import pytest

from scene_memory import cup_autonomy as policy
from scene_memory import fixed_trial as fx
from scene_memory.cup_outcome import _images
from scene_memory.v6_log import digest
from scripts.field619 import fixed_progress
from scripts.field619 import fixed_run, fixed_session, fixed_station, fixed_viewer
from scripts.review_619_autocup import _pair, review
from test_dexhand_camera import _wire
from test_fixed_observation import _packet
from test_fixed_station import (_exercise, station, client, installed, transfer_case, recorder,
                                snapshot, fake, _select)
import test_fixed_station as original


@pytest.fixture(scope="module")
def files():
    base = Path(__file__).resolve().parents[1] / "data/cup-review"
    sample = base / "sample-A.jpg"
    w = base / "window-00000029"
    if not sample.exists() or not w.is_dir():
        pytest.skip("local retained 619 originals required")
    t, = w.glob("transfer-*")
    return sample, w, t


def test_only_right_cup_with_local_panel():
    for spec in ("operator-a right cup", "panel operator-a left cup", "panel operator-a right bowl"):
        with pytest.raises(ValueError):
            fixed_station._selection(spec + " agent observe /unavailable.jpg")


def test_original_session_without_reference_answers(files):
    sample, w, t = files
    data = review(w, sample.read_bytes())
    assert data["decision"] == "pair_candidate"
    assert not data["sent"] and not data["physical_result_verified"]
    assert data["sample"]["side"] == "left" and data["strategy"]["method"] == "side"
    for action, item in zip(("grasp", "place"), data["projection"]):
        old = json.loads(fx._load(t, action + "-wire.json")["line"])
        assert old["action"] == item["action"] == action and old["frame"] == item["frame"]
        assert item["hand"] == old["hand"] == "right" and set(item) == set(old)
        assert (item["x"], item["y"]) != (old["x"], old["y"])
    assert data["projection"][0]["method"] == "side" and "method" not in data["projection"][1]
    obs, new = data["observations"]
    assert obs["slot"] == new["slot"] == "center"
    for change in (dict(session="changed"), dict(frame_id=10**9), dict(depth_m=.12)):
        assert policy.proposal(_pair(t / "view1", {}), sample=data["sample"],
                               observed=dict(new, **change))["decision"] == "pause"
    v = _pair(t / "view2", {}, t.name + ".grasp")
    assert policy.proposal(v, sample=data["sample"], observed=new, grasp=data["grasp"],
                           after_grasp="wrong")["decision"] == "pause"
    assert policy.proposal(v, sample=data["sample"], observed=new, grasp=data["grasp"],
                           after_grasp=t.name+".grasp", now_s=1e8)["decision"] == "pause"
    result = policy.observe_table(_pair(t / "view3", {}, t.name+".place"))
    assert policy.strategy(data["sample"], result)["decision"] == "noop"
    with pytest.raises(ValueError):
        policy.strategy(dict(data["sample"], side="right"), result)


def _synthetic(tmp_path, monkeypatch):
    """Portable rehearsal inputs. No station archive is shipped with the runtime."""
    import numpy as np
    from scene_memory import cup_sample
    from test_cup_sample import _layout, _photo
    from test_cup_perception import _view
    monkeypatch.setattr(cup_sample, "sample_layout", _layout)
    sample = tmp_path / "synthetic.jpg"
    sample.write_bytes(_photo((270, 495)))
    w, t = tmp_path / "synthetic", tmp_path / "synthetic" / "transfer"

    def slope(rgb, z):
        desk = z == 670
        gradient = 1000 / (1.5 + .0016 * (np.arange(480)[:, None] - 365))
        z[desk] = np.broadcast_to(np.rint(gradient), z.shape)[desk]

    for path, cx in ((w/"view1", 351), (w/"view2", 350), (t/"view1", 352),
                     (t/"view2", 350), (t/"view3", 525)):
        held = path == t/"view2"
        v = _view(cx=cx, held=held, change=slope if held else None)
        path.mkdir(parents=True)
        cap = dict(v["capture"], depth_file="depth.png", serial="123456789012")
        (path/"color.jpg").write_bytes(v["jpeg"])
        (path/"depth.png").write_bytes(v["depth"])
        (path/"capture.json").write_text(json.dumps(cap), encoding="utf-8")
    return sample, w, t


@pytest.fixture
def auto_ports(installed, monkeypatch, request, tmp_path):
    """Use retained or synthetic pixels with controlled clock, peer and feedback."""
    mode, source = request.param
    sample, w, t = (_synthetic(tmp_path, monkeypatch) if source == "synthetic"
                    else request.getfixturevalue("files"))
    _, _, sensor = installed
    open_run = fixed_run.open_fixed_run
    manual = fixed_session.probe._live
    camera = fixed_run.FieldCamera

    def wire(i, path):
        head = json.loads(_packet(i).split(b"\n", 1)[0])
        cap = json.loads((path / "capture.json").read_bytes())
        jpeg = (path / "color.jpg").read_bytes()
        png = (path / cap["depth_file"]).read_bytes()
        head["meta"].update(serial_number=cap["serial"], intrinsics=cap["dexhand"]["meta"]["intrinsics"])
        return _wire(dict(head, jpg=len(jpeg), png=len(png)), jpeg, png)

    def start(root, **kw):
        cfg, purpose = fixed_station._selection(f"panel operator-a right cup agent {mode} {sample}")
        assert cfg["method"] == "side" and cfg["automatic"]
        kw.pop("cup_goal")
        if mode == "observe":
            kw["station_exclusion"].managed.request["purpose"] = "observe"
        ref = {k:cfg[k] for k in ("cup_goal", "cup_sample") if k in cfg}
        frame, inventory = fixed_run.console_observers(root, kw["run_id"], "cup", "operator-a",
                                                       physical_submission=purpose == "transfer", **ref)
        def next_pair(ctx):
            i = len(ctx.observations)
            sensor.clock = 30.15 + .1*i
            packet = frame(ctx)
            sensor.clock = 30.45
            return packet
        kw.update(frame_for=next_pair, inventory_for_frame=inventory, **ref)
        return open_run(root, **kw)

    def overlay(pair_for, *, propose, **opts):
        action = "place" if "clear_support" in opts["flags"] else "grasp"
        pair, click = manual(action, title="", note="")
        suggestion = propose(pair)
        assert suggestion["decision"] == "candidate", suggestion
        event = dict(event="confirm_proposal", number=1, **{k: suggestion[k] for k in ("x","y","bbox_xyxy")},
                     clicked_s=click["clicked_s"], clicked_ns=click["clicked_ns"])
        return fixed_viewer._picked(event, pair, click["displayed_s"], 1, 100., opts["flags"], suggestion)

    sensor.responses = [wire(n, folder) for folder, i in
                        ((w/"view1", 0), (w/"view2", 1), (t/"view1", 3), (t/"view2", 13), (t/"view3", 33))
                        for n in (i, i+1)]
    sensor.responses[2] = sensor.responses[1]  # baseline is still the identical cached frame
    for module in (fixed_run, fixed_session, fixed_viewer):
        monkeypatch.setattr(module, "monotonic", fx.monotonic)
    monkeypatch.setattr(fixed_viewer, "time_ns", fx.time_ns)
    monkeypatch.setattr(fixed_run, "FieldCamera", lambda path, task, **kw:
                        camera(path, task, socket_path="/offline/.camera.sock"))
    monkeypatch.setattr(original, "open_fixed_run", start)
    monkeypatch.setattr(fixed_viewer, "select_pair", overlay)
    monkeypatch.setattr(fixed_session.probe, "_live", lambda *a, **k: pytest.fail("manual selection"))
    monkeypatch.setattr(fixed_run, "_confirm", lambda *a, **k: pytest.fail("manual labels"))


@pytest.mark.parametrize("auto_ports", [("observe", "synthetic"), ("observe", "retained")],
                         ids=["portable", "retained"], indirect=True)
@pytest.mark.parametrize("station", ["side_left"], indirect=True)
def test_agent_observe_stops_before_transport(auto_ports, station, client):
    run = station.run
    assert run.comparison["reason"] == "needs_transfer" and run.comparison["source"] == policy.SAMPLE
    client.stop_before_write(_select(run, "grasp"))
    report = fixed_run._stopped(run)
    assert not station.calls and report["stopped_before_first_write"]
    assert report["query"] is None and report["client_connection"] == "intercepted"


@pytest.mark.parametrize("auto_ports", [("place-like", "synthetic"), ("place-like", "retained")],
                         ids=["portable", "retained"], indirect=True)
@pytest.mark.parametrize("station", ["side_left"], indirect=True)
def test_current_agent_proposals_through_guarded_client(auto_ports, station, client, monkeypatch):
    report = _exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place", "durable_release"]
    assert report["receiver_guard"] == "handback_recorded" and not report["physical_result_verified"]
    trial = station.run.adapter.trial
    effects = _images(station.window.folder, trial.folder,
                      fx._load(station.run.folder, "handback.json"), report, "left")
    assert effects["after"]["slot"] == "left" and effects["historical_source"] == policy.SAMPLE
    folder = station.window.folder
    original._mark(folder, "closed.json", dict(status="closed", window=folder.name,
                   release_sha256=digest(fx._load(folder, "released.json"))))
    monkeypatch.setattr(fixed_progress, "_load", fx._load)
    monkeypatch.setattr(fixed_progress, "_private", lambda _: [7, 80])
    state = fixed_progress.progress(folder.parent, "checked")
    assert state["previous_scope"] == "prior_transfer" and state["routine_candidate"]["method"] == "side"
    assert state["routine_candidate"]["sample"]["source"] == policy.SAMPLE
    for action in ("grasp", "place"):
        row = fx._load(trial.folder, action + ".json")
        click = row["live_click"]
        assert click["agent_proposal"]["profile"] == policy.SOURCE
        packet = json.loads(fx._load(trial.folder, action + "-wire.json")["line"])
        assert all(packet[k] == click["agent_proposal"][k] for k in ("x","y","action","hand","frame"))
        assert packet.get("method") == ("side" if action == "grasp" else None)
        with pytest.raises(ValueError):
            policy.check_confirmation(dict(click, x=click["x"]+1), trial.views[0]["capture"], action)
