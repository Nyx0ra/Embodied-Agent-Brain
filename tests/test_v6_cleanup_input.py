"""Synthetic evidence at the real, read-only V6 host boundary."""
import pytest

pytest.importorskip("sgtp.v6.long_task.host")

from scene_memory.v6_cleanup_input import accept_cleanup_view
from scene_memory.v6_exchange import PROTOCOL, V6Exchange
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scripts.fixture_619_joint import reply_for
from scripts.exchange_619_v6 import accept_view


def _view(port, req, n):
    ids = dict(carton_id="c", box_id="b", bin_id="bin")
    target = dict(box_id="b", mat_id="m")
    facts = {
        1: dict(drawer_open=True, drawer_space=True, bowl_inside=False, bowl_bound=True),
        3: dict(bowl_inside=True),
        4: dict(drawer_open=True, drawer_space=True, bowl_inside=True, bowl_bound=True,
                bowl_stable=True, hands_clear=True),
        6: dict(bowl_inside=True, drawer_closed=True),
        7: dict(**ids, carton_unique=True, bin_available=True, large_box_distinct=True,
                stance_stable=True, pedal_reachable=True, turn_clear=True),
        9: dict(**ids, carton_in_bin=True, lid_closed=True, large_box_kept=True,
                carton_intact=True, pedal_released=True, stance_stable=True),
        10: dict(**target, box_bound=True, box_empty=True, mat_free=True,
                 bin_id="bin", zone_id="z", equipment_ids=["e1", "e2"], contents_visible=True,
                 mat_fits=True, pedal_outside_landing=True),
        12: dict(**target, box_off_table=True, released=True, withdrawn=True, stable=True,
                 inside_mat=True, pedal_clear=True),
        13: dict(**target, zone_id="z", previously_occluded_by="b", workspace_clear=True,
                 all_other_unchanged=True, zone_visible=True, desk_clear=True, box_on_mat=True,
                 bowl_retained=True, drawer_open=False),
    }
    view = {k: req[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
    view.update(run_id=port.run_id, frame_seq=n, frame_id=f"img-{n}", source_ref=f"src-{n}",
                session="synthetic", usable=True, verified=True, method="independent_observation",
                clock_id="clock", exposure_s=[10*n, 10*n+.1], observed=facts[n])
    if n == 10:
        view["control"] = dict(**target, run_id=port.run_id, task_id=req["task_id"], call_id=req["call_id"],
                               frame_id=view["frame_id"], source_ref="receiver", verified=True, accepted=True)
    if n in (9, 12, 13):
        common = dict(run_id=port.run_id, task_id=req["task_id"], verified=True, action_id=req["after_call"])
        if n == 9:
            names = "grasped turned pedal_down lid_open carton_released pedal_up lid_closed balanced"
        elif n == 12:
            ids = target
            names = "lift contact stable release withdraw continuous_two_hand_hold"
        else:
            ids = dict(**target, zone_id="z")
            names = "returned settled"
            view["equipment"] = {
                k: dict(**common, id=k, source_ref="cmp-"+k, method="independent_comparison",
                        before="img-10", after="img-13", unchanged=True) for k in ("e1", "e2")}
        view["events"] = [dict(**common, **ids, kind=key, method="independent_observation",
                               clock_id="clock", source_ref="record-"+key, interval_s=[i, i+.1])
                          for i, key in enumerate(names.split(), 10*n-9)]
        if n == 12:
            view["events"][-1]["interval_s"] = [110, 112.5]
    return view


def _pending_at(until):
    plan = dict(task_id="cleanup", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["03"].items()])
    port = V6Exchange(EvidenceTaskRun(plan, "cleanup"))
    for n in range(1, until+1):
        req = port.next()["request"]
        if req["kind"] == "skill_preview":
            reply = reply_for(req, dict(status="completed", stopped=True, returned=True), 0)
            port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))
        else:
            view = _view(port, req, n)
            if n == until:
                return port, view
            if "events" in view:
                view["events"].reverse()
            accept_cleanup_view(port, view)
        if n in (8, 11, 12):
            cp = port.checkpoint()
            port = V6Exchange.resume(plan, cp, run_id=port.run_id, latest_sha256=cp["sha256"])


def test_cleanup_full_run_with_reordered_delivery_and_resume():
    port, view = _pending_at(13)
    with pytest.raises(ValueError):
        accept_view(port, view, {"tables": {}})
    accept_view(port, view)
    assert port.next()["request"]["kind"] == "simulation_complete"


def test_box_precondition_needs_separate_control_confirmation():
    port, view = _pending_at(10)
    saved = port.checkpoint()
    with pytest.raises(ValueError):
        accept_cleanup_view(port, dict(view, observed=dict(view["observed"], control_accepted=True)))
    for key in ("box_id", "mat_id", "call_id", "frame_id", "run_id"):
        with pytest.raises(ValueError):
            accept_cleanup_view(port, dict(view, control=dict(view["control"], **{key: "other"})))
        assert saved == port.checkpoint()
    view["control"]["verified"] = False
    result = accept_cleanup_view(port, view)
    assert "control_accepted" in result["unknown"]
    assert port.next()["request"]["kind"] == "observe"


@pytest.mark.parametrize("n", [9, 12, 13])
def test_missing_process_does_not_replay_or_complete(n):
    port, view = _pending_at(n)
    view["events"].pop()
    accept_cleanup_view(port, view)
    req = port.next()["request"]
    assert req["kind"] == ("observe" if n == 13 else "verify_effect")
    assert req["after_call"] == view["after_call"]


@pytest.mark.parametrize("n", [9, 12, 13])
def test_proven_reversal_stops(n):
    port, view = _pending_at(n)
    a, b = view["events"][2:4] if n != 13 else view["events"]
    a["interval_s"], b["interval_s"] = b["interval_s"], a["interval_s"]
    accept_cleanup_view(port, view)
    assert port.next()["request"]["kind"] == "paused"


@pytest.mark.parametrize("n, patch", [(9, dict(bin_id="foreign")), (9, dict(action_id="other")),
                                      (12, dict(box_id="foreign")), (12, dict(method="receipt")),
                                      (13, dict(interval_s=[119, 119.1])), (13, dict(clock_id="alien"))])
def test_reject_unlinked_process(n, patch):
    port, view = _pending_at(n)
    view["events"][0].update(patch)
    saved = port.checkpoint()
    with pytest.raises(ValueError):
        accept_cleanup_view(port, view)
    assert port.checkpoint() == saved


def test_equipment_moved():
    port, view = _pending_at(13)
    view["equipment"]["e1"]["unchanged"] = False
    accept_cleanup_view(port, view)
    assert port.next()["request"]["kind"] == "paused"


@pytest.mark.parametrize("n, index, interval", [
    (9, 3, [83.05, 84.1]), (12, -1, [111.5, 112.5]), (13, 1, [121, 122])])
def test_interval_uncertainty_requires_another_measurement(n, index, interval):
    port, view = _pending_at(n)
    view["events"][index]["interval_s"] = interval
    accept_cleanup_view(port, view)
    assert port.next()["request"]["kind"] == ("observe" if n == 13 else "verify_effect")


def test_return_reference_and_event_provenance():
    port, view = _pending_at(13)
    saved = port.checkpoint()
    for patch in (dict(source_ref="src-10"), dict(exposure_s=[120, 120.1]),
                  dict(observed=dict(view["observed"], returned_and_settled=True)),
                  dict(equipment={"e1": dict(view["equipment"]["e1"], before="img-12")})):
        with pytest.raises(ValueError):
            accept_cleanup_view(port, dict(view, **patch))
        assert port.checkpoint() == saved
    view["equipment"].pop("e1")
    accept_cleanup_view(port, view)
    req = port.next()["request"]
    assert req["kind"] == "observe"
    fresh = _view(port, req, 13)
    fresh.update(frame_seq=14, frame_id="img-14", source_ref="src-14", exposure_s=[140, 140.1])
    for item in fresh["equipment"].values():
        item["after"] = fresh["frame_id"]
    accept_cleanup_view(port, fresh)
    assert port.next()["request"]["kind"] == "simulation_complete"
