"""Integrated recording and file review with offline 619 fixtures only."""
from copy import deepcopy
from io import BytesIO
import json
import subprocess
import sys

from PIL import Image
import pytest

from scene_memory import fixed_trial as trial, fixed_observation
from scene_memory.field_camera import FieldCamera
from scene_memory.fixed_pixel import fixed_selection
from scripts.field619 import check_fixed
from test_dexhand_camera import fake, _wire
from test_fixed_bridge import CLOCK, _operator, _request, _return, _start, _window
from test_fixed_observation import _BASE, _packet
from fixture_619_status import snapshot


def _wire_depth(i):
    head, payload = _packet(i).split(b"\n", 1)
    header = json.loads(head)
    png = BytesIO()
    Image.new("I;16", (640, 480), 741).save(png, "PNG")
    return _wire(dict(header, png=png.tell()), payload[:header["jpg"]], png.getvalue())


@pytest.fixture
def recorder(tmp_path, fake, monkeypatch, snapshot, request):
    path = tmp_path / "fixed"
    camera = FieldCamera(path, "C", socket_path="/offline/.camera.sock")
    fake.responses = [_wire_depth(i) for i in (3, 4, 13, 14, 33, 34)]
    fake.clock = 30.45

    def ns():
        return _BASE + round((fake.clock-30) * 1e9)

    for module in (trial, fixed_observation):
        monkeypatch.setattr(module, "time_ns", ns)
        monkeypatch.setattr(module, "monotonic", lambda: fake.clock)
    monkeypatch.setattr(fixed_observation, "sleep", lambda wait: setattr(fake, "clock", fake.clock+wait))

    def begin(root, req, **kwargs):
        return dict(_start(deepcopy(snapshot), req["action"])["window"], start_ns=ns()-20_000_000)

    def finish(root, req, window, **kwargs):
        release = _return(deepcopy(snapshot))["release"]
        return dict(release, **window, end_ns=ns()-20_000_000)

    def sample():
        row = deepcopy(snapshot)
        if fake.clock < 32:
            _start(row)
        else:
            row["rows"][-1] = ["DexHand", True, "Skill 接口"]
        return dict(row, started_s=fake.clock-.02, sampled_s=fake.clock-.01, observed_unix_ns=ns()-10_000_000)

    monkeypatch.setattr(trial, "begin_bridge", begin)
    monkeypatch.setattr(trial, "finish_bridge", finish)
    rec = trial.FixedTrial(path, run_id="r", task_id="fixed", operator="operator-a", hand="right",
                           clock_id=CLOCK, camera=camera, snapshot=sample, dex_root=tmp_path,
                           live=getattr(request, "param", False))
    return rec, fake


def _action(recorder, action, *, change=None, change_args=None, edit_click=None, snapshot_reader=None):
    rec, fake = recorder
    picking = action == "grasp"
    view = rec.observe("obs1" if picking else "obs2")
    req = dict(_request(action), frame=view["capture"]["web_frame_id"],
               observation_id=view["observation"]["observation_id"], x=250, y=180)
    op = dict(_operator(action), activity="idle", observed_monotonic_s=fake.clock-.03)
    if picking:
        req["method"] = "rim"
        features = dict(noun="bowl", single_empty_light_container=True, point_on_object=True)
    else:
        op["holding_after_call_id"] = "c1"
        features = dict(noun="table", clear_support=True)
    if change:
        change(req, op)
    choice = fixed_selection(view, req, op, review_ref="mark-"+action, fully_visible=True,
                             bbox_xyxy=[230, 160, 280, 220], **features)
    ref = "invoke-"+action
    args = [action] + (["rim"] if picking else []) + ["right", "250", "180", str(req["frame"])]
    if change_args:
        change_args(args)
    click = None
    if rec.meta.get("live_selection") or edit_click:
        cap = view["capture"]
        when = op["observed_monotonic_s"]
        click = dict(x=req["x"], y=req["y"], bbox_xyxy=list(choice["bbox_xyxy"]), fully_visible=True,
                     displayed_s=when-.01, clicked_s=when, clicked_ns=_BASE+round((when-30)*1e9),
                     bridge_ref=trial.bridge_identity(_window(action)), web_frame_id=cap["web_frame_id"],
                     image_sha256=cap["sha256"], depth_sha256=cap["depth_sha256"],
                     **{k: v for k, v in features.items() if k != "noun"})
        if edit_click:
            click = edit_click(click)
    preview = rec.begin(req, op, choice, invocation_ref=ref, native_args=args,
                        live_click=click, snapshot_reader=snapshot_reader)
    assert preview["status"] == "recorded" and not preview["allows_motion"]
    fake.clock = 31.19 if picking else 32.19
    row = dict(status="completed", action=action, hand="right", frame=req["frame"],
               finished=True, verified=False, completed_hands=["right"])
    if not picking:
        row.update(estimated_depth=False, estimated_object=False)
    return dict(request=req, invocation_ref=ref, exit_code=0, stdout=json.dumps(row).encode()+b"\n")


def _finish(recorder):
    rec, fake = recorder
    for action in ("grasp", "place"):
        assert rec.reply(**_action(recorder, action))["native_completed"]
    fake.clock = 33.19
    rec.handoff(dict(_operator("place", True), activity="idle", observed_monotonic_s=33.16))
    rec.observe("obs3")
    return rec.folder


def _check(path, status, **kwargs):
    result = trial.review_fixed_trial(path, **kwargs)
    assert result["status"] == status, (result["stage"], result.get("reason"))
    assert not any(result[k] for k in trial._CLOSED)
    return result


@pytest.mark.parametrize("recorder", [True], indirect=True)
def test_live_click_bound_to_both_views_and_required_on_replay(recorder):
    root = _finish(recorder)
    assert trial._load(root, "run.json")["live_selection"] is True
    _check(root, "needs_independent_review")
    event = trial._load(root, "place.json")
    assert event.pop("live_click")["clear_support"] is True
    (root / "place.json").write_text(json.dumps(event))
    assert _check(root, "paused")["reason"] == "live_click_required"


@pytest.mark.parametrize("recorder", [True], indirect=True)
@pytest.mark.parametrize("patch", [
    None, dict(x=251), dict(y=179), dict(bbox_xyxy=[230, 160, 280, 219]),
    dict(bbox_xyxy=[230.0, 160, 280, 220]), dict(point_on_object=1), dict(clear_support=True),
    dict(single_empty_light_container=False), dict(fully_visible=False), dict(bridge_ref="changed"),
    dict(image_sha256="other"), dict(depth_sha256="other"), dict(web_frame_id=80003),
    dict(clicked_s=30.41), dict(displayed_s=30.39), dict(displayed_s=30.54),
    dict(clicked_ns=_BASE), dict(clicked_ns=_BASE+540_000_000), dict(clicked_s=float("nan")),
])
def test_live_missing_changed_or_late_click_pauses(recorder, patch):
    rec, _ = recorder
    with pytest.raises(ValueError):
        _action(recorder, "grasp", edit_click=lambda c: None if patch is None else dict(c, **patch))
    assert rec.stage == "paused" and rec.pending is None
    assert _check(rec.folder, "paused")["stage"] == "grasp"


def test_optional_click_checked_and_reader_only_sampled_after_bridge(recorder, monkeypatch):
    rec, _ = recorder
    bridge, sample = trial.begin_bridge, rec.snapshot
    order = []

    def checkpoint(*args, **kwargs):
        order.append("bridge")
        return bridge(*args, **kwargs)

    def read():
        order.append("sample")
        return sample()

    monkeypatch.setattr(trial, "begin_bridge", checkpoint)
    monkeypatch.setattr(rec, "snapshot", lambda: pytest.fail("unused default snapshot"))
    with pytest.raises(ValueError, match="different_selected_frame"):
        _action(recorder, "grasp", edit_click=lambda c: dict(c, web_frame_id=0), snapshot_reader=read)
    assert order == ["bridge", "sample"] and rec.stage == "paused"


def test_operator_reset_is_bound_to_the_actual_place_and_post_handoff_image(recorder, monkeypatch, tmp_path):
    from scripts.review_619_observation import main

    path = _finish(recorder)
    original = _check(path, "needs_independent_review")
    note = dict(kind="object_reset_before_view3", source="operator_report", operator=original["operator"],
                run_id=original["run_id"], task_id=original["task_id"], report_ref="onsite-1",
                place_invocation_ref=original["receipts"][1]["invocation_ref"],
                view3_sha256=original["observations"][2]["image_sha256"])
    src, out = tmp_path / "reset.json", tmp_path / "annotated.json"
    monkeypatch.setattr(sys, "argv", ["review", "--fixed-trial", str(path),
                                     "--operator-intervention", str(src), "--output", str(out)])
    for different in (dict(operator="someone"), dict(place_invocation_ref="previous"),
                      dict(view3_sha256=original["observations"][0]["image_sha256"])):
        src.write_text(json.dumps(dict(note, **different)))
        with pytest.raises(ValueError, match="foreign_intervention"):
            main()
        assert not out.exists()
    src.write_text(json.dumps(note))
    main()
    checked = json.loads(out.read_bytes())
    context = checked.pop("operator_intervention")
    assert not context["view3_usable_for_placement"] and not context["independent_verdict"]
    assert checked == original and len(recorder[1].requests) == 6


def test_record_and_read_back_once(recorder, monkeypatch, tmp_path):
    from scripts.review_619_observation import main

    path = _finish(recorder)
    result = _check(path, "needs_independent_review")
    assert result["control_returned"] and result["receipts"][1]["pixel"] == [250, 180]
    assert result["receipts"][0]["noun"] == "bowl"
    record = dict(result["review_template"], reviewer="witness", review_ref="independent-record",
                  recorded_ns=_BASE+4_000_000_000)
    record["checks"] = dict.fromkeys(record["checks"], True)
    review_path, out = tmp_path / "review.json", tmp_path / "out.json"
    review_path.write_text(json.dumps(record))
    monkeypatch.setattr(sys, "argv", ["review", "--fixed-trial", str(path),
                                     "--visual-review", str(review_path), "--output", str(out)])
    main()
    entry = json.loads(out.read_bytes())
    assert entry == _check(path, "manual_consistent", review=record)
    assert not entry["exposure_verified"]
    for duplicate in ("mark-place", "carry-after-c1", "check-grasp"):
        _check(path, "blocked", review=dict(record, review_ref=duplicate))
    record["checks"]["moved_on_same_table"] = False
    _check(path, "manual_conflict", review=record)
    record["checks"]["moved_on_same_table"] = True
    record["checks"]["stable"] = None
    _check(path, "manual_inconclusive", review=record)
    record["checks"]["on_target"] = False
    _check(path, "manual_conflict", review=record)
    with pytest.raises(FileExistsError):
        main()
    with pytest.raises(ValueError):
        recorder[0].observe("obs4")
    assert len(recorder[1].requests) == 6


@pytest.mark.parametrize("kind", ["timeout", "pending", "wrong_call", "wrong_invocation", "wrong_frame",
                                 "verified", "wrong_exit", "foreign_pixel"])
def test_ambiguous_callback_stops_without_reissue(recorder, kind):
    rec, state = recorder
    kw = _action(recorder, "grasp")
    if kind == "timeout":
        kw.update(exit_code=None, stdout=b"")
    elif kind == "pending":
        kw.update(exit_code=2, stdout=b'{"status":"pending","queued":false,"reason":"bridge"}')
    elif kind == "wrong_call":
        kw["request"]["call_id"] = "other"
    elif kind == "wrong_invocation":
        kw["invocation_ref"] = "other"
    elif kind == "wrong_exit":
        kw["exit_code"] = 2
    elif kind == "foreign_pixel":
        kw["request"]["x"] += 1
    else:
        raw = json.loads(kw["stdout"])
        raw.update({"frame": 95} if kind == "wrong_frame" else {"verified": True})
        kw["stdout"] = json.dumps(raw).encode()
    with pytest.raises(ValueError):
        rec.reply(**kw)
    assert rec.stage == "paused"
    report = _check(rec.folder, "paused")
    assert report["stage"] == "grasp-reply" and report["last_call_id"] == "c1"
    assert (rec.folder / "grasp.stdout").read_bytes() == kw["stdout"]
    with pytest.raises(ValueError):
        rec.reply(**kw)
    with pytest.raises(ValueError):
        rec.observe("obs2")
    assert len(state.requests) == 2


@pytest.mark.parametrize("filename,key,value", [
    ("place.json", "operator.holding_after_call_id", "another"),
    ("place.json", "operator.operator", "someone"),
    ("place.json", "window.pid", 2),
    ("grasp.json", "request.frame", 95),
    ("grasp.json", "selection.bbox_xyxy", [1, 2, 500, 300]),
    ("grasp.json", "now", 33.5),
    ("grasp-exit.json", "completed_ns", _BASE),
    ("handoff.json", "release.lines", ["exit"]),
    ("handoff.json", "operator.state_ref", "check-place"),
    ("handoff.json", "snapshot.channels.nav", "exclusive"),
    ("view3/capture.json", "after_call_id", "c1"),
    ("view2/capture.json", "run_id", "r2"),
])
def test_bad_chain_cannot_reach_review(recorder, filename, key, value):
    root = _finish(recorder)
    file = root / filename
    obj = row = json.loads(file.read_bytes())
    *keys, field = key.split(".")
    for k in keys:
        row = row[k]
    row[field] = value
    file.write_text(json.dumps(obj))
    assert "review_template" not in _check(root, "paused")


def test_estimated_or_missing_holding_pauses(recorder):
    rec, _ = recorder
    rec.reply(**_action(recorder, "grasp"))
    with pytest.raises(ValueError, match="independent_holding_required"):
        _action(recorder, "place", change=lambda req, op: op.pop("holding_after_call_id"))
    assert rec.stage == "paused"
    assert _check(rec.folder, "paused")["stage"] == "place"


def test_estimated_geometry_not_enough(recorder):
    rec, _ = recorder
    rec.reply(**_action(recorder, "grasp"))
    kw = _action(recorder, "place")
    kw.update(stdout=kw["stdout"].replace(b'"estimated_depth": false', b'"estimated_depth": true'))
    with pytest.raises(ValueError, match="unconfirmed_placement"):
        rec.reply(**kw)
    assert _check(rec.folder, "paused")["reason"] == "unconfirmed_placement"


def test_no_release_no_terminal_review(recorder):
    root = _finish(recorder)
    (root / "handoff.json").rename(root / "absent")
    report = _check(root, "paused")
    assert report["control_returned"] is None and report["stage"] == "handoff"


def test_cli_rejects_output_within_original(tmp_path, monkeypatch):
    from scripts.review_619_observation import main

    monkeypatch.setattr(sys, "argv", ["review", "--fixed-trial", str(tmp_path),
                                     "--output", str(tmp_path / "result.json")])
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("i", range(6))
def test_native_parameters_are_not_inferred_from_stdout(recorder, i):
    with pytest.raises(ValueError, match="native_request_mismatch"):
        _action(recorder, "grasp", change_args=lambda args: args.__setitem__(i, "15"))
    assert _check(recorder[0].folder, "paused")["reason"] == "native_request_mismatch"


def test_expiry_during_pixel_check_is_persistent(recorder, monkeypatch):
    old = trial.review_fixed_pixel
    rec, state = recorder

    def delay(*args, **kwargs):
        state.clock += .30
        return old(*args, **kwargs)

    monkeypatch.setattr(trial, "review_fixed_pixel", delay)
    with pytest.raises(ValueError, match="expired_during_check"):
        _action(recorder, "grasp")
    assert _check(rec.folder, "paused")["reason"] == "expired_during_check"


def test_detector_must_match_the_reviewed_frame(recorder):
    folder = _finish(recorder)
    result = trial.review_fixed_trial(folder, detector=lambda jpeg, data: {})
    assert result["status"] == "paused" and result["stage"] == "view1"


def test_workstation_check_does_not_open_anything_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(check_fixed, "read_station", lambda: pytest.fail("unexpected dashboard"))
    assert check_fixed.main([]) == 0
    with pytest.raises(ValueError, match="unreviewed_sources"):
        check_fixed.source_check(tmp_path)


def test_field_imports_without_host_or_model_stack(recorder):
    # The existing 619 observation environment has PIL and no Pydantic.
    code = """
import sys
for name in ('pydantic', 'numpy', 'agent_v1', 'onnxruntime'):
    sys.modules[name] = None
from scripts.field619.check_fixed import main
from scene_memory.fixed_trial import review_fixed_trial
assert main([]) == 0
report = review_fixed_trial(sys.argv[1])
assert report['status'] == 'needs_independent_review', report.get('reason')
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(_finish(recorder))], check=True, timeout=15)
    import core
    from core import contracts
    for name in core.__all__:
        assert name in dir(core)
        assert getattr(core, name) is getattr(contracts, name)


def test_status_probe_is_separate_from_trial(tmp_path, monkeypatch, snapshot):
    monkeypatch.setattr(check_fixed.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(check_fixed, "source_check", lambda *_: {"file": "digest"})
    monkeypatch.setattr(check_fixed, "workstation_clock_id", lambda: CLOCK)
    monkeypatch.setattr(check_fixed, "begin_bridge", lambda *_: dict(reason="absent"))
    monkeypatch.setattr(check_fixed, "read_snapshot", lambda: snapshot)
    monkeypatch.setattr(check_fixed, "monotonic", lambda: 30.1)
    row = check_fixed.read_station()
    assert row["status"] == "diagnostic_only" and not row["bridge_evidence"] and not row["allows_motion"]
    rec = check_fixed.open_trial(tmp_path / "new", run_id="r", task_id="fixed", hand="right", operator="operator-a")
    assert rec.stage == "view1" and not (rec.folder / "view1").exists()
