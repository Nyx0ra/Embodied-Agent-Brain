import pytest

from scene_memory.v6_log import review_snapshot
from scene_memory.v6_water_resume import MISSING_WATER_REGION, clarify, continuation_error


@pytest.fixture
def task_run():
    return pytest.importorskip("sgtp.v6.long_task.host").TaskRun


def _facts(seated=3, waters=0, region=None, **changes):
    return dict(dict(seated=seated, waters=waters, water_region=region, center_clear=True,
                     aisle_clear=True, faces_screen=True, last_blocks_water=False, free_chair=True,
                     water_available=True, water_space_free=True if region else None), **changes)


def _observe(run, request, facts, **changes):
    seq = run.state["frame_seq"] + 1
    reply = {key: request[key] for key in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
    reply.update(session="synthetic", frame_seq=seq, frame_id=f"frame-{seq}", usable=True, facts=facts)
    reply.update(changes)
    run.accept(reply)


def _finish_preview(run, action, observed):
    reply = {key: action[key] for key in ("task_id", "subgoal_id", "call_id", "scene_version")}
    run.accept(dict(reply, status="completed", returned=True, stopped=True))
    verify = run.next()
    assert verify["kind"] == "verify_effect" and verify["after_call"] == action["call_id"]
    _observe(run, verify, observed)
    assert run.state["log"][-1]["verdict"] == "passed"


@pytest.fixture
def seated_run(task_run):
    plan = dict(task_id="meeting", execution_authorized=False,
                contract=dict(people=3, profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=goal, skills=[skill], depends_on=None)
                       for goal, skill in (("seats", "place_seat"), ("water", "place_water"))])
    run = task_run(plan, plan["task_id"])
    for count in range(3):
        view = run.next()
        assert view["kind"] == "observe"
        _observe(run, view, _facts(seated=count))
        action = run.next()
        assert action["skill"] == "place_seat"
        _finish_preview(run, action, dict(seated=count + 1, seat_stable=True, aisle_clear=True,
                                          center_clear=True, faces_screen=True))
    return run


@pytest.fixture
def paused(seated_run):
    _observe(seated_run, seated_run.next(), _facts())
    assert seated_run.next()["reason"] == MISSING_WATER_REGION
    assert seated_run.state["done"] == []
    return seated_run


def _clarify(run, region="zone-A", **changes):
    binding = {key: run.state[key] for key in ("task_id", "after_call", "frame_id")}
    binding.update(changes)
    clarify(run, region, **binding)


def test_same_task_resumes_and_verifies_three_waters_without_repeating_seats(paused, task_run):
    paused_snapshot = paused.snapshot()
    run = task_run.resume(paused.plan, paused_snapshot)
    _clarify(run)
    checkpoint = run.snapshot()
    review_snapshot("01", run.plan, checkpoint, run_id="clarified")
    state = checkpoint["state"]
    before = paused_snapshot["state"]
    binding = dict(region="zone-A", after_call=before["after_call"], frame_id=before["frame_id"])
    assert state["water_clarification"] == binding
    assert state["log"][:-1] == before["log"]
    assert state["log"][-1] == dict(binding, event="water_clarified", subgoal="seats", scene_version=3)
    assert state["observations"] == {} and state["terminal"] is None and state["frame_id"] is None
    for key in ("call_seq", "frame_seq", "scene_version", "seen", "gaps", "actions_verified", "done"):
        assert state[key] == before[key]

    run = task_run.resume(run.plan, checkpoint)
    assert continuation_error(run.state) is None
    for count in range(4):
        view = run.next()
        assert view["kind"] == "observe" and view["subgoal_id"] == "seats"
        if count == 0:
            assert view["after_call"] == binding["after_call"] and view["attempt"] == 2
        facts = _facts(waters=count, region="zone-A", water_available=count < 3, water_space_free=count < 3)
        _observe(run, view, facts)
        assert continuation_error(run.state) is None
        action = run.next()
        if count == 3:
            assert action["kind"] == "simulation_complete" and action["completed"] == ["seats", "water"]
            break
        assert action["kind"] == "skill_preview" and action["skill"] == "place_water"
        assert action["subgoal_id"] == "water" and action["parameters"] == dict(region="zone-A")
        assert action["execution_authorized"] is False
        _finish_preview(run, action, dict(waters=count + 1, water_placed_region="zone-A", water_stable=True,
                                         center_clear=True, aisle_clear=True))
        assert continuation_error(run.state) is None
    result = review_snapshot("01", run.plan, run.snapshot(), run_id="continued")
    assert result["host_outcome"] == "simulation_complete"
    assert [call["skill"] for call in result["calls"].values() if "skill" in call] == (
        ["place_seat"] * 3 + ["place_water"] * 3)


@pytest.mark.parametrize("fields", [{"task_id": "another-task"}, {"frame_id": "old"}, {"after_call": "past"},
                                    {"region": ""}, {"region": " zone-A "}])
def test_clarification_rejects_wrong_task_pause_or_region_atomically(paused, fields):
    before = paused.snapshot()
    with pytest.raises(ValueError):
        _clarify(paused, **fields)
    assert paused.snapshot() == before


@pytest.mark.parametrize("change", ["pending", "effect", "foreign_pause", "water_region", "call_budget",
                                    "forged_chair_proof", "missing_chair"])
def test_clarification_rejects_conflicting_snapshot_without_mutation(paused, change):
    state = paused.state
    if change in ("pending", "effect"):
        state[change] = state["log"][0]["request"]
    elif change == "foreign_pause":
        state["terminal"]["reason"] = "other pause"
    elif change == "water_region":
        state["observations"]["water_region"] = "existing-zone"
        state["log"][-2]["observed"]["water_region"] = "existing-zone"
    elif change == "call_budget":
        state["max_calls"] = state["call_seq"]
    elif change == "forged_chair_proof":
        effects = [row for row in state["log"] if row["event"] == "observation"
                   and "seat_stable" in row["observed"]]
        effects[-1]["observed"]["seat_stable"] = False
    else:
        state["actions_verified"].pop()
    original = paused.snapshot()
    with pytest.raises(ValueError):
        _clarify(paused)
    assert paused.snapshot() == original


def test_clarification_respects_the_original_view_budget(seated_run):
    _observe(seated_run, seated_run.next(), _facts(), usable=False)
    last_view = seated_run.next()
    assert last_view["attempt"] == 2
    _observe(seated_run, last_view, _facts())
    assert seated_run.next()["reason"] == MISSING_WATER_REGION
    before = seated_run.snapshot()
    with pytest.raises(ValueError, match="observation budget exhausted"):
        _clarify(seated_run)
    assert seated_run.snapshot() == before


@pytest.mark.parametrize("facts,error", [
    (_facts(seated=2, region="zone-A"), "water_seats_changed"),
    (_facts(region="zone-A", faces_screen=False), "water_seats_changed"),
    (_facts(region="zone-A", last_blocks_water=True), "water_path_conflict"),
    (_facts(region="zone-A", aisle_clear=False), "water_path_conflict"),
    (_facts(region="zone-A", center_clear=False), "water_path_conflict"),
    (_facts(region="zone-B"), "water_region_mismatch"),
    (_facts(), "water_region_mismatch"),
    (_facts(waters=1, region="zone-A"), "water_count_conflict"),
    (_facts(waters=False, region="zone-A"), "water_count_conflict"),
    (_facts(region="zone-A", water_space_free=False), "water_prerequisites_missing"),
    (_facts(region="zone-A", water_available=False), "water_prerequisites_missing"),
    (_facts(waters=float("nan"), region="zone-A"), "water_invalid_observation"),
    ({}, "water_seats_changed"),
])
def test_guard_pauses_on_inconsistent_or_incomplete_observed_facts(paused, facts, error):
    _clarify(paused)
    _observe(paused, paused.next(), facts)
    assert continuation_error(paused.state) == error
    paused.stop(error)
    assert paused.next()["kind"] == "paused"
    assert [row["request"]["skill"] for row in paused.state["log"]
            if row["event"] == "request" and row["request"]["kind"] == "skill_preview"] == ["place_seat"] * 3


def test_guard_rejects_a_bottle_count_rollback_after_verified_placement(paused, task_run):
    _clarify(paused)
    _observe(paused, paused.next(), _facts(region="zone-A"))
    assert continuation_error(paused.state) is None
    action = paused.next()
    _finish_preview(paused, action, dict(waters=1, water_placed_region="zone-A", water_stable=True,
                                        center_clear=True, aisle_clear=True))
    paused = task_run.resume(paused.plan, paused.snapshot())
    _observe(paused, paused.next(), _facts(waters=0, region="zone-A"))
    assert continuation_error(paused.state) == "water_count_conflict"


@pytest.mark.parametrize("change", ["old_frame", "old_frame_number", "wrong_parent"])
def test_host_rejects_stale_observation_and_does_not_dispatch(paused, change):
    old = paused.state.copy()
    _clarify(paused)
    changes = {"old_frame": {"frame_id": old["frame_id"]}, "old_frame_number": {"frame_seq": old["frame_seq"]},
               "wrong_parent": {"after_call": "other-action"}}[change]
    _observe(paused, paused.next(), _facts(region="zone-A"), **changes)
    assert paused.state["log"][-1]["event"] == "observation_rejected"
    assert continuation_error(paused.state) is None
    decision = paused.next()
    assert decision["kind"] == "paused" and "预算" in decision["reason"]


def test_guard_rejects_stale_facts_in_snapshot(paused):
    _clarify(paused)
    _observe(paused, paused.next(), _facts(region="zone-A"))
    paused.state["observations"]["water_region"] = "old-unlinked-region"
    assert continuation_error(paused.state) == "water_stale_observation"


def test_duplicate_clarification_keeps_existing_transition(paused):
    old = {key: paused.state[key] for key in ("task_id", "after_call", "frame_id")}
    _clarify(paused)
    snapshot = paused.snapshot()
    with pytest.raises(ValueError):
        clarify(paused, "zone-B", **old)
    assert paused.snapshot() == snapshot


def _pause_with_inventory(task_run, initial, deferred, waters):
    from scene_memory.v6_log import GOALS
    plan = dict(task_id="meeting", execution_authorized=False,
                contract=dict(people=3, profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["01"].items()])
    run = task_run(plan, plan["task_id"])
    for n in range(initial, 4):
        _observe(run, run.next(), _facts(seated=n, waters=waters, last_blocks_water=deferred and n == 2))
        request = run.next()
        if request["kind"] == "paused":
            assert request["reason"] == MISSING_WATER_REGION
            return run
        assert request["skill"] == "place_seat"
        _finish_preview(run, request, dict(seated=n+1, seat_stable=True, aisle_clear=True,
                                           center_clear=True, faces_screen=True))
    pytest.fail("expected a pause")


@pytest.mark.parametrize("initial,deferred,waters", [
    (1, False, 0), (2, False, 1), (3, False, 2),
    (0, True, 0), (1, True, 1), (2, True, 2),
])
def test_clarified_inventory_survives_restore_and_finishes_once(task_run, initial, deferred, waters):
    from scene_memory.v6_exchange import V6Exchange
    from scene_memory.v6_joint import EvidenceTaskRun
    from scene_memory.v6_water_clarification import clarify as answer

    native = _pause_with_inventory(task_run, initial, deferred, waters)
    port = V6Exchange(EvidenceTaskRun.from_native(native.plan, native.snapshot()))
    anchor = {k: native.state[k] for k in ("task_id", "after_call", "frame_id")}
    message = dict(anchor, run_id=port.run_id, text="窗边")
    regions = {"zone-A": ["窗边"]}
    assert answer(port, dict(message, after_call="wrong"), regions)["status"] == "conflict"
    assert answer(port, message, regions)["status"] == "accepted"
    assert answer(port, message, regions)["status"] == "conflict"
    seats = 2 if deferred else 3
    expected = ["place_water"] * (3 - waters) + (["place_seat"] if deferred else [])
    for skill in [*expected, None]:
        saved = port.checkpoint()
        port = V6Exchange.resume(native.plan, saved, run_id=port.run_id, latest_sha256=saved["sha256"])
        run = port.run
        request = run.next()
        assert request["kind"] == "observe"
        _observe(run, request, _facts(seated=seats, waters=waters, region="zone-A",
                                      last_blocks_water=seats == 2, water_available=waters < 3))
        action = run.next()
        if skill is None:
            assert action["kind"] == "simulation_complete"
            break
        assert action["skill"] == skill
        if skill == "place_water":
            assert action["parameters"] == {"region": "zone-A"}
            waters += 1
            effect = dict(waters=waters, water_placed_region="zone-A", water_stable=True)
        else:
            seats += 1
            effect = dict(seated=seats, seat_stable=True, faces_screen=True)
        _finish_preview(run, action, dict(effect, aisle_clear=True, center_clear=True))
    calls = run.state["actions_verified"]
    prior = native.state["actions_verified"]
    assert calls[:len(prior)] == prior
    assert len(set(calls)) == len(calls) == len(prior) + len(expected)
    review_snapshot("01", run.plan, run.snapshot(), run_id="finished")


@pytest.mark.parametrize("changes,reason", [
    ({"seated": 3}, "water_seats_changed"), ({"last_blocks_water": False}, "water_path_conflict"),
    ({"waters": 2}, "water_count_conflict"), ({"water_region": "zone-B"}, "water_region_mismatch"),
])
def test_deferred_seat_requires_reconfirmed_progress(task_run, changes, reason):
    from scene_memory.v6_joint import EvidenceTaskRun
    native = _pause_with_inventory(task_run, 2, True, 1)
    run = EvidenceTaskRun.from_native(native.plan, native.snapshot())
    _clarify(run)
    facts = _facts(seated=2, waters=1, last_blocks_water=True, region="zone-A")
    _observe(run, run.next(), dict(facts, **changes))
    assert run.next()["reason"] == reason
    assert not run.state["actions_verified"]
