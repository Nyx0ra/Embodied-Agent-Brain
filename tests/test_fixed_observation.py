"""Use the existing in-memory 619 camera fixture; never open a real socket."""
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from scene_memory import fixed_observation as fixed
from scene_memory.field_camera import FieldCamera
from test_dexhand_camera import _header, _wire, fake


_BASE = 1_798_000_000_000_000_000
_RUN = dict(run_id="r-19", task_id="fixed")


@lru_cache(maxsize=6)
def _packet(i):
    row = _header(i)
    row["stamp"] = 30 + i * .1
    row["meta"]["host_received_utc"] = datetime.fromtimestamp(
        _BASE / 1e9 + i * .1, timezone.utc).isoformat()
    buf = BytesIO()
    Image.new("RGB", (640, 480), (i, 0, 0)).save(buf, "JPEG")
    rgb = buf.getvalue()
    return _wire(dict(row, jpg=len(rgb)), rgb)


def _args(n, previous=None):
    return dict(**_RUN, observation_call_id=f"observe{n}", scene_version=n,
                previous=previous, after_call_id=(None, "pick-1", "drop-1")[n-1],
                after_ns=None if n == 1 else _BASE + (n-1) * 1_000_000_000)


@pytest.fixture
def camera(tmp_path, fake, monkeypatch):
    driver = FieldCamera(tmp_path, "C", socket_path="/offline/.camera.sock")
    fake.responses = [_packet(i) for i in (3, 4, 13, 14, 23, 24)]
    fake.clock = 30.45
    monkeypatch.setattr(fixed, "time_ns", lambda: _BASE + round((fake.clock-30) * 1e9))
    monkeypatch.setattr(fixed, "monotonic", lambda: fake.clock)
    monkeypatch.setattr(fixed, "sleep", lambda wait: setattr(fake, "clock", fake.clock + wait))

    def snap(n, previous=None):
        if n > 1:
            fake.clock = 30 + n-1 + .19
        return fixed.capture_view(driver, tmp_path / f"view{n}", **_args(n, previous))

    return snap


@pytest.fixture
def trial(camera):
    before = camera(1)
    held = camera(2, before)
    after = camera(3, held)

    def receipt(view, action, call, ns):
        obs = view["observation"]
        row = dict(**_RUN, action=action, hand="right", call_id=call, completed_ns=ns,
                   status="needs_independent_effect", native_completed=True, call_link_verified=True,
                   reply_source="g1config_agent", native_status="completed", invocation_ref=call+"-receipt",
                   observation_id=obs["observation_id"], scene_version=obs["scene_version"],
                   image_sha256=obs["data"]["image_sha256"], web_frame_id=obs["data"]["web_frame_id"])
        if action == "place":
            row.update(estimated_object=False, estimated_depth=False)
        return row

    return dict(before=before, held=held, after=after,
                grasp=receipt(before, "grasp", "pick-1", _BASE+1_000_000_000),
                place=receipt(held, "place", "drop-1", _BASE+1_900_000_000),
                returned=dict(**_RUN, status="returned", control_returned=True, call_id="drop-1",
                              action="place", hand="right", scene_version=2, source="operator_and_bridge",
                              state_ref="check-3", accepted_ns=_BASE+2_000_000_000))


def test_three_views_preserve_originals_and_require_a_review(tmp_path, trial, fake):
    assert len(fake.requests) == 6  # One baseline and one advancing pair each.
    previous = None
    for n, name in enumerate(("before", "held", "after"), 1):
        folder = tmp_path / f"view{n}"
        view = fixed.prepare_view(folder, **_args(n, previous))
        assert view == trial[name]
        obs = view["observation"]
        assert obs["observation_id"] == f"fixed:o{n:04d}"
        assert obs["target_call_id"] == (None, "pick-1", "drop-1")[n-1]
        assert obs["data"]["objects"] == {} and obs["data"]["exposure_verified"] is False
        assert obs["data"]["web_frame_id"] == view["capture"]["web_frame_id"]
        assert view["jpeg"] == (folder / "color.jpg").read_bytes()
        assert view["depth"] == (folder / f"depth-{n:03d}.png").read_bytes()
        previous = view
    result = fixed.review_fixed_outcome(**trial)
    assert result["status"] == "needs_independent_review"
    assert result["physical_result_verified"] is False
    assert result["review_template"] == fixed.fixed_review_template(**trial)
    assert all(v is None for v in result["review_template"]["checks"].values())


def test_withdrawn_placement_window_never_reads_or_reopens_camera(tmp_path, trial, fake):
    kwargs = dict(camera=FieldCamera(tmp_path, "C", socket_path="/offline/.camera.sock"),
                  held=trial["held"], place=trial["place"])
    with pytest.raises(ValueError, match="placement_window_inactive"):
        fixed.capture_placement_photo(**kwargs, check=lambda: False)
    with pytest.raises(FileExistsError):
        fixed.capture_placement_photo(**kwargs, check=lambda: True)
    assert len(fake.requests) == 6 and not any((tmp_path / "placement-photo").iterdir())


def test_manual_assessment_does_not_promote_device_ticks_to_exposure(trial):
    note = fixed.fixed_review_template(**trial)
    note.update(reviewer="operator-2", review_ref="external-clip-3", recorded_ns=_BASE+3_000_000_000)
    note["checks"] = dict.fromkeys(note["checks"], True)
    for stable, expected in ((True, "manual_consistent"), (None, "manual_inconclusive"),
                             (False, "manual_conflict"), (1, "blocked")):
        note["checks"]["stable"] = stable
        report = fixed.review_fixed_outcome(**trial, review=note)
        assert report["status"] == expected
        assert not report["execution_authorized"] and not report["physical_result_verified"]
    note["checks"]["stable"] = True
    for duplicate in ("pick-1-receipt", "drop-1", "check-3", trial["held"]["capture"]["sha256"]):
        assert fixed.review_fixed_outcome(**trial, review=dict(note, review_ref=duplicate))["status"] == "blocked"
    note["run_id"] = "run-in-another-room"
    assert fixed.review_fixed_outcome(**trial, review=note)["status"] == "blocked"


@pytest.mark.parametrize("record,bad", [
    ("grasp", dict(call_id="reused")), ("place", dict(native_completed=False)),
    ("place", dict(web_frame_id=23)), ("place", dict(estimated_depth=True)),
    ("place", dict(hand="left")), ("place", dict(estimated_object=True)),
    ("grasp", dict(image_sha256="b"*64)), ("grasp", dict(completed_ns=_BASE+1_100_000_000)),
    ("returned", dict(control_returned=False)), ("returned", dict(task_id="other")),
    ("returned", dict(accepted_ns=_BASE+2_350_000_000)), ("returned", dict(scene_version=True)),
])
def test_not_a_verified_pair(trial, record, bad):
    trial[record].update(bad)
    result = fixed.review_fixed_outcome(**trial)
    assert result["status"] == "blocked" and not result["physical_result_verified"]


@pytest.mark.parametrize("change", ["preview", "clock", "depth", "exposure"])
def test_recheck_view_before_manual_review(trial, change):
    view = trial["after"]
    if change == "preview":
        view["capture"]["before_control_return"] = "drop-1"
    elif change == "clock":
        view["capture"]["baseline_dexhand"]["stamp"] = 1.
    elif change == "exposure":
        view["observation"]["data"]["exposure_verified"] = True
    else:
        view["depth"] = view["depth"][:-1]
    assert fixed.review_fixed_outcome(**trial)["status"] == "blocked"


@pytest.mark.parametrize("name", ["color.jpg", "depth-001.png", "camera.json", "capture.json"])
def test_missing_or_damaged_original_does_not_reacquire(camera, fake, tmp_path, name):
    camera(1)
    path = tmp_path / "view1" / name
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        fixed.prepare_view(path.parent, **_args(1))
    with pytest.raises((ValueError, FileExistsError)):
        camera(1)
    assert len(fake.requests) == 2


@pytest.mark.parametrize("what", ["stale", "utc", "clock", "epoch", "depth", "duplicated", "intrinsics"])
def test_reject_copied_pre_handoff_data(tmp_path, trial, what):
    folder = tmp_path / "view3"
    baseline = trial["held"]["capture"]["dexhand"]
    for name in ("capture.json", "camera.json"):
        packet = json.loads((folder / name).read_bytes())
        old, current = packet["baseline_dexhand"], packet["dexhand"]
        if what == "stale":
            old["meta"]["host_received_utc"] = datetime.fromtimestamp(_BASE/1e9+2, timezone.utc).isoformat()
        elif what == "utc":
            current["meta"]["host_received_utc"] = old["meta"]["host_received_utc"]
        elif what == "clock":
            old["stamp"] = baseline["stamp"] - .001
        elif what == "epoch":
            packet["session"] = old["meta"]["stream_epoch"] = current["meta"]["stream_epoch"] = "other"
        elif what == "depth":
            old["meta"]["depth"]["frame_number"] = baseline["meta"]["depth"]["frame_number"] - 1
        elif what == "intrinsics":
            old["meta"]["intrinsics"]["fx"] = 200
        else:
            raw = trial["before"]["jpeg"]
            (folder / "color.jpg").write_bytes(raw)
            current["jpg"] = len(raw)
            packet["sha256"] = trial["before"]["capture"]["sha256"]
        (folder / name).write_text(json.dumps(packet), encoding="utf-8")
    with pytest.raises(ValueError):
        fixed.prepare_view(folder, **_args(3, trial["held"]))


def test_invalid_scope_rejected_before_one_shot(camera, fake, tmp_path):
    before = camera(1)
    for bad in (dict(task_id="another"), dict(observation_call_id="observe1"),
                dict(after_ns=None), dict(after_call_id="observe1"), dict(scene_version=True),
                dict(previous=dict(before, calls=None)), dict(after_ns=_BASE+3_000_000_000)):
        with pytest.raises(ValueError):
            fixed.capture_view(SimpleNamespace(source="dexhand", folder=tmp_path), tmp_path / "view2",
                               **dict(_args(2, before), **bad))
    assert len(fake.requests) == 2 and not (tmp_path / "view2").exists()


def test_camera_failure_leaves_attempt_intact_no_retry(tmp_path, camera, fake):
    fake.responses[1] = TimeoutError()
    with pytest.raises(ValueError):
        camera(1)
    with pytest.raises(FileExistsError):
        camera(1)
    assert len(fake.requests) == 1 and not (tmp_path / "view1" / "capture.json").exists()
