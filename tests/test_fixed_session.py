"""Use the existing wire fixtures, never contact a service or launch the desktop."""
from contextlib import nullcontext
import json

import pytest

from scene_memory.dexhand_camera import capture_dexhand_frame
from scene_memory.fixed_trial import bridge_identity, review_fixed_trial
from scripts.field619 import fixed_session as session
from test_dexhand_camera import fake
from test_fixed_bridge import _operator, _request, _window
from test_fixed_observation import _BASE
from test_fixed_trial import recorder
from test_g1config_status import snapshot


@pytest.fixture
def attached(recorder, monkeypatch):
    trial, sensor = recorder
    trial.camera = session.SelectedCamera(trial.folder, "C", socket_path="/offline/.camera.sock")
    monkeypatch.setattr(session, "prepare_snapshot", lambda: nullcontext(trial.snapshot))
    monkeypatch.setattr(session.probe, "preflight", lambda: dict(
        status="diagnostic_only", blockers=[], bridge_ref=bridge_identity(_window("grasp"))))

    def select(action, *, title, note):
        assert "operator-a" in note and "right" in note
        depth = []
        meta, jpg = capture_dexhand_frame(trial.camera.address, on_depth=depth.append)
        when = sensor.clock - .03
        click = dict(x=250, y=180, clicked_s=when, displayed_s=when-.01,
                     clicked_ns=_BASE+round((when-30)*1e9), bbox_xyxy=[230, 160, 280, 220],
                     **session.probe._guide(action)[1])
        return (dict(meta, depth_file="depth-001.png"), jpg, depth[0]), click

    monkeypatch.setattr(session.probe, "_live", select)
    return recorder


def _record(attached, action, *, wrong_point=False):
    trial, sensor = attached
    grasp = action == "grasp"
    operator = dict(_operator(action), activity="idle")
    del operator["observed_monotonic_s"]
    if not grasp:
        operator["holding_after_call_id"] = "c1"
    req = _request(action)

    def register(**point):
        req.update(point)
        if wrong_point:
            req["x"] += 1
        if grasp:
            req["method"] = "rim"
        args = [action] + (["rim"] if grasp else []) + ["right", str(req["x"]), "180", str(req["frame"])]
        return dict(request=req, invocation_ref="host-" + action, native_args=args)

    out = session.select_once(trial, "observe-" + action, operator=operator,
                              noun="bowl" if grasp else "table", review_ref="review-" + action,
                              register=register)
    assert out["status"] == "recorded" and not out["allows_motion"] and not out["sent"]
    sensor.clock = 31.19 if grasp else 32.19
    row = dict(status="completed", action=action, hand="right", frame=req["frame"],
               finished=True, verified=False, completed_hands=["right"])
    if not grasp:
        row.update(estimated_depth=False, estimated_object=False)
    trial.reply(req, invocation_ref=out["invocation_ref"], exit_code=0, stdout=json.dumps(row).encode())


@pytest.mark.parametrize("recorder", [True], indirect=True)
def test_selected_pairs_are_reused_through_handoff(attached):
    trial, sensor = attached
    _record(attached, "grasp")
    _record(attached, "place")
    assert len(sensor.responses) == 2 and (trial.folder / "view2/depth-002.png").is_file()
    sensor.clock = 33.19
    trial.handoff(dict(_operator("place", True), activity="idle", observed_monotonic_s=33.16))
    trial.observe("after-return")
    report = review_fixed_trial(trial.folder)
    assert report["status"] == "needs_independent_review" and not report["physical_result_verified"]
    assert not sensor.responses


@pytest.mark.parametrize("recorder", [True], indirect=True)
@pytest.mark.parametrize("problem", ["preflight", "wrong_point", "cancelled"])
def test_hold_does_not_reread_or_retry(attached, monkeypatch, problem):
    trial, sensor = attached
    if problem == "preflight":
        monkeypatch.setattr(session.probe, "preflight", lambda: {"status": "hold"})
    elif problem == "cancelled":
        def cancel(*args, **kwargs):
            raise ValueError("cancelled")
        monkeypatch.setattr(session.probe, "_live", cancel)
    with pytest.raises(ValueError, match="blocked|mismatch|cancelled"):
        _record(attached, "grasp", wrong_point=True)
    assert trial.stage == "paused" and not trial.pending
    with pytest.raises(ValueError, match="unexpected_live_step"):
        _record(attached, "grasp")
    assert len(sensor.responses) == (4 if problem == "wrong_point" else 6)
