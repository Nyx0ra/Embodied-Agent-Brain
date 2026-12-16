"""Opt in by placing the pinned public V6 checkout on PYTHONPATH."""
from pathlib import Path

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_joint import EvidenceTaskRun, provider_request
from scene_memory.v6_log import GOALS
from scripts.fixture_619_joint import placement_policy, reply_for, supplement
from scripts.fixture_619_transfer_cleanup import cleanup, desk_return, tables
from scripts.replay_619_v6_host import _reopen, compare


def start(task):
    nodes = []
    for key, skills in GOALS[task].items():
        nodes.append(dict(key=key, skills=list(skills), depends_on=[n["key"] for n in nodes]))
    plan = dict(task_id="joint", nodes=nodes, contract=dict(profile="d3-619-rehearsal-v1", people=3),
                execution_authorized=False)
    policy = placement_policy()
    policy["white_start"]["frame_ref"] = "joint-1"
    return EvidenceTaskRun(plan, "joint", placement_policy=policy if task == "05" else None)


def feed(run, req, data, **changes):
    public = provider_request(req)
    assert "expected" not in public and "local_evidence_verified" not in public.get("fields", [])
    reply = reply_for(public, data, len(run.state["seen"]) + 1)
    reply.update(changes)
    run.accept(reply)
    return _reopen(run)


def step(run, data, kind="observe", **changes):
    req = run.next()
    assert req.get("skill", req["kind"]) == kind
    return feed(run, req, data, **changes)


DONE = dict(status="completed", stopped=True, returned=True)
HOME = dict(home_cups=["white"], home_ids={"white": "cup-w"})
SMALL = dict(small_cups=["blue"], carry_allowed=True, small_ids={"blue": "cup-b"})
BACK = dict(returned_same_cup=True, other_unchanged=True, used_cup="blue")


def small():
    return step(step(start("04"), HOME), dict(long_cups=[]))


def test_departure_retry_preserves_identity():
    run = step(start("04"), dict(home_cups=["white"]))
    req = run.next()
    assert req["attempt"] == 2 and "home_ids" in req["fields"]
    assert feed(run, req, HOME).next()["fields"] == ["long_cups"]
    run = step(start("04"), dict(home_cups=["white"]))
    assert step(run, dict(home_cups=["blue"], home_ids={"blue": "cup-b"})).next()["kind"] == "paused"


@pytest.mark.parametrize("second,expected", [
    ({"cup_empty": True}, "retrieve_cup"), ({"cup_empty": False}, "paused"), ({}, "paused"),
    ({"cup_empty": True, "small_ids": {"blue": "replaced"}}, "paused"),
])
def test_retry_binds_the_same_cup(second, expected):
    run = step(small(), SMALL)
    req = run.next()
    assert req["attempt"] == 2 and "cup_empty" in req["fields"]
    run = feed(run, req, {**SMALL, **second})
    decision = run.next()
    assert decision.get("skill", decision["kind"]) == expected
    assert not run.state["actions_verified"]


def test_unknown_receipt_then_forged_verdict_and_recheck():
    run = step(small(), dict(SMALL, cup_empty=True))
    preview = run.next()
    run = feed(run, preview, dict(DONE, returned=False))
    query = run.next()
    assert query["kind"] == "query_call" and query["call_id"] == preview["call_id"]
    run = feed(run, preview, DONE)
    run = step(run, dict(BACK, local_evidence_verified=True), "verify_effect")
    assert not run.state["actions_verified"]
    req = run.next()
    assert req["kind"] == "verify_effect" and req["attempt"] == 2
    run = feed(run, req, dict(BACK, **supplement("04", 5, "joint")))
    assert run.state["actions_verified"] == [preview["call_id"]]
    assert run.next()["subgoal_id"] == "demo"


def before_stage_box():
    run = step(start("05"), dict(bowl_bound=True, shelf_free=True, original_id="white-1", white_bound=True))
    run = step(run, DONE, "shelve_bowl")
    return step(run, dict(right_shelf=True, stable=True, withdrawn=True), "verify_effect")


BOX = dict(box_bound=True, box_empty=True, contents_visible=True, mat_free=True, control_accepted=True)


def stage():
    run = step(before_stage_box(), BOX)
    run = step(run, DONE, "move_box")
    return step(run, dict(box_off_table=True, released=True, withdrawn=True, stable=True,
                          inside_mat=True), "verify_effect")


DESK = dict(center="free", blue_bound=True, white_bound=True, white_unchanged=True, current_id="white-1")
PLACED = dict(blue_centered=True, orientation_ok=True, grip_space=True,
              white_unchanged=True, current_id="white-1")


@pytest.mark.parametrize("changes", [{}, {"frame_id": "joint-1"}, {"after_call": "other"}])
def test_reinspect_and_verify_no_repeated_action(changes):
    run = step(stage(), DESK, **changes)
    req = run.next()
    assert req["attempt"] == 2 and req["after_call"] == "joint.005"
    run = feed(run, req, dict(DESK, **supplement("05", 7, "joint")))
    run = step(run, DONE, "stage_blue")
    run = step(run, dict(PLACED, local_evidence_verified=True), "verify_effect")
    assert run.state["done"] == ["shelf", "box"]
    run = step(run, dict(PLACED, **supplement("05", 9, "joint")), "verify_effect")
    assert run.next()["kind"] == "simulation_complete"
    assert run.state["actions_verified"] == ["joint.002", "joint.005", "joint.009"]


def test_provider_boundary():
    with pytest.raises(ValueError):
        provider_request(dict(kind="observe", execution_authorized=True))
    with pytest.raises(ValueError):
        provider_request(dict(kind="paused", execution_authorized=False))


def test_restore_cannot_promote_effect_to_current_observation():
    run = stage()
    run.state["observations"] = next(event["observed"] for event in reversed(run.state["log"])
                                     if event["event"] == "observation")
    with pytest.raises(ValueError, match="unlinked"):
        _reopen(run)


def test_native_handoff_rejects_wrong_cut_and_guarded_snapshot():
    from sgtp.v6.long_task.host import TaskRun
    run = stage()
    with pytest.raises(ValueError, match="use resume"):
        EvidenceTaskRun.from_native(run.plan, run.snapshot())
    native = TaskRun(run.plan, "joint")
    with pytest.raises(ValueError, match="after-box"):
        EvidenceTaskRun.from_native(run.plan, native.snapshot())


def busy_table(**changes):
    extra = tables("joint", matching=True)
    layout = dict(reference_slots=["blue", None, "white"], demo_slots=["blue", None, "white"],
                  same_viewpoint=True, distinct_tables=True, reach_clear=True)
    run = step(start("02"), dict(layout, **extra[1]))
    run = step(run, dict(layout, demo_ready=True, **extra[2]))
    view = dict(extra[3], demo_ready=True, old_in_use=True, old_cups=["blue", "white"],
                storage_free=True, demo_slots=layout["demo_slots"], sign_in_ready=False)
    run = step(run, dict(view, **changes))
    assert run.next()["kind"] == "paused"
    return _reopen(run), view


def recheck(run, **changes):
    args = {k: run.state[k] for k in ("task_id", "after_call", "frame_id")}
    run.recheck_old_table(**dict(args, **changes))
    return _reopen(run)


@pytest.mark.parametrize("changes", [dict(task_id="foreign"), dict(after_call="foreign"), dict(frame_id="old")])
def test_wait_requires_original_pause(changes):
    run, _ = busy_table()
    old = run.snapshot()
    with pytest.raises(ValueError):
        recheck(run, **changes)
    assert run.snapshot() == old


@pytest.mark.parametrize("case", ["free", "still_busy", "stale", "replaced", "prior_conflict"])
def test_wait_rechecks_both_tables_without_resetting_budget(case):
    run, view = busy_table(demo_unchanged=case != "prior_conflict")
    old = run.state["frame_id"]
    run = recheck(run)
    assert run.state["observations"] == {} and run.state["done"] == ["layout"]
    req = run.next()
    assert req["attempt"] == 2 and req["kind"] == "observe"
    view["old_in_use"] = case == "still_busy"
    if case == "replaced":
        view["demo_ids"]["blue"] = "new-blue"
    run = feed(run, req, view, **({"frame_id": old} if case == "stale" else {}))
    result = run.next()
    if case == "free":
        assert result["skill"] == "store_old_cup" and result["target"] == "long.blue"
    else:
        assert result["kind"] == "paused"
        with pytest.raises(ValueError):
            recheck(run)


def before_cleanup_box():
    extra = cleanup()
    drawer = dict(drawer_open=True, drawer_space=True, bowl_bound=True)
    run = step(start("03"), dict(drawer, bowl_inside=False))
    run = step(run, DONE, "put_bowl")
    run = step(run, dict(bowl_inside=True), "verify_effect")
    run = step(run, dict(drawer, bowl_inside=True, **extra[4]))
    run = step(run, DONE, "close_drawer")
    run = step(run, dict(bowl_inside=True, drawer_closed=True), "verify_effect")
    run = step(run, dict(extra[7], carton_unique=True, bin_available=True, large_box_distinct=True))
    run = step(run, DONE, "discard_white_carton")
    return step(run, dict(extra[9], carton_in_bin=True, lid_closed=True, large_box_kept=True), "verify_effect")


@pytest.mark.parametrize("begin", [before_cleanup_box, before_stage_box])
def test_box_needs_same_frame_visibility_and_empty_after_restore(begin):
    run = begin()
    before = run.state["done"].copy()
    facts = {**(cleanup()[10] if run.task == "03" else {}), **BOX}
    req = run.next()
    assert {"contents_visible", "box_empty"} <= set(req["fields"])
    run = feed(run, req, dict(facts, contents_visible=False))
    retry = run.next()
    assert retry["attempt"] == 2 and retry["fields"] == req["fields"]
    assert feed(_reopen(run), retry, facts).next()["skill"] == "move_box"
    del facts["box_empty"]
    paused = feed(run, retry, facts).next()
    assert paused["kind"] == "paused" and paused["completed"] == before
    run = begin()
    assert step(run, dict(box_empty=False, contents_visible=False)).next()["kind"] == "paused"


def landing(**changes):
    run = before_cleanup_box()
    extra = cleanup()
    run = step(run, dict(extra[10], box_bound=True, box_empty=True, mat_free=True, control_accepted=True))
    run = step(run, DONE, "move_box")
    data = dict(extra[12], box_off_table=True, released=True, withdrawn=True, stable=True,
                inside_mat=True, pedal_clear=True)
    return step(run, dict(data, **changes), "verify_effect")


@pytest.mark.parametrize("changes", [{"frame_id": "joint-8"}, {"after_call": "joint.008"},
                                     {"scene_version": 3}, {"frame_seq": 8}])
def test_bad_return_view_never_repeats_the_lift(changes):
    run = landing()
    assert run.state["done"] == ["drawer", "discard"] and run.state["actions_verified"][-1] == "joint.011"
    view = dict(desk_return(), equipment_reference="joint-7")
    run = step(run, view, **changes)
    assert run.state["log"][-1]["event"] == "observation_rejected"
    req = run.next()
    assert req["kind"] == "observe" and req["attempt"] == 2 and req["after_call"] == "joint.011"
    run = feed(run, req, view)
    assert run.next()["kind"] == "simulation_complete" and len(run.state["actions_verified"]) == 4


@pytest.mark.parametrize("changes", [dict(workspace_clear=False), dict(all_other_unchanged=False)])
def test_desk_conflict_before_or_after_return(changes):
    assert landing(**changes).next()["kind"] == "paused"
    run = step(landing(), dict(desk_return(), equipment_reference="joint-7", **changes))
    assert run.next()["kind"] == "paused"


def test_return_requires_its_own_desk_evidence():
    run = landing(workspace_clear=True, all_other_unchanged=True)
    view = dict(desk_return(), equipment_reference="joint-7", workspace_clear=None)
    run = step(run, view)
    run = step(run, view)
    assert run.next()["kind"] == "paused" and "box" not in run.state["done"]


def test_pinned_archive():
    path = Path(__file__).resolve().parents[1] / (
        "data/rehearsal.zip")
    if not path.exists():
        pytest.skip("optional local archive unavailable")
    cases = compare(path)["cases"]
    assert len(cases) == 82 and all("guarded" in c for c in cases)
    assert sum(len(c["variants"]) for c in cases) == 100
    for case in cases:
        for variant in case["variants"].values():
            if "control" in variant:
                assert variant["control"] == case["native"]
        if case["task"] == "02" and case["scenario"] == "in_use":
            assert case["variants"]["cleared"]["previews"] == ["move_slot"] * 3 + ["store_old_cup"] * 2
            for branch in ("still_busy", "changed_while_waiting"):
                assert case["variants"][branch]["previews"] == ["move_slot"] * 3
        if case["task"] == "03" and case["scenario"] == "nominal":
            variants = case["variants"]
            assert variants["await_return"]["done"] == ["drawer", "discard"]
            assert variants["reinspect"]["previews"].count("move_box") == 1
            assert variants["release_before_open"]["previews"][-1] == "discard_white_carton"
        if case["task"] == "04" and case["scenario"] == "not_empty":
            result = case["variants"]["early_nonempty"]
            assert result["control"]["previews"] == ["retrieve_cup"]
            assert result["previews"] == [] and result["next"]["reason"] == "cup_nonempty"
        if case["task"] == "05" and case["scenario"] == "restore":
            assert case["from_checkpoint"]["next"]["after_call"].endswith(".005")
        if case["scenario"] != "nominal":
            continue
        if case["task"] == "01":
            assert case["variants"]["clarified"]["previews"] == ["place_seat"] * 3 + ["place_water"] * 3
        if case["task"] in ("04", "05"):
            assert case["guarded"]["next"]["kind"] == "observe"
            assert case["guarded"]["previews"] == ([] if case["task"] == "04" else ["shelve_bowl"])
