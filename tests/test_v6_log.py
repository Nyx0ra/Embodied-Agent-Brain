"""Independent fixtures for the journal boundary. No private archives required."""
from copy import deepcopy

import pytest

from scene_memory.v6_log import digest, review_prefix, review_record, review_snapshot
from scripts.check_619_v6 import _signature, audit


def _row(event, version=0, **payload):
    return dict(event=event, scene_version=version, subgoal="shelf", **payload)


def _scope(n, version=0):
    return dict(call_id=f"task.{n:03d}", task_id="task", subgoal_id="shelf", scene_version=version)


def _request(n, kind, version=0, after=None, **args):
    return _row("request", version, request=dict(kind=kind, **_scope(n, version), after_call=after,
                                                execution_authorized=False, **args))


def _view(n, facts, version=0, after=None):
    return _row("observation", version, frame_seq=n, frame_id=f"frame-{n}", observed=facts,
                after_call=after, session="synthetic", call_id=f"task.{n:03d}")


@pytest.fixture
def rows():
    before = dict(bowl_bound=True, shelf_free=True, white_bound=True, original_id="white-1")
    effect = dict(right_shelf=True, stable=True, withdrawn=True)
    return [
        _request(1, "observe", fields=list(before), attempt=1),
        _view(1, before),
        _request(2, "skill_preview", skill="shelve_bowl", target="bowl", parameters=dict(layer=2)),
        _row("controller_reply", reply=dict(**_scope(2), status="completed", stopped=True, returned=True)),
        _row("invalidate", 1, keys=[], invalidate_all_current=True),
        _request(3, "verify_effect", 1, "task.002", fields=list(effect), attempt=1),
        _view(3, effect, 1, "task.002"),
        _row("verification", 1, action_id="task.002", evidence_id="task.003",
             frame_id="frame-3", verdict="passed"),
        _row("goal_verified", 1, goal="shelf", frame_id="frame-3"),
    ]


def _review(rows):
    return review_prefix("05", "task", rows, run_id="isolated")


def _statuses(result):
    return {r["code"]: r["status"] for r in result["checks"]}


def test_only_linked_observations_can_support_effects(rows):
    original = deepcopy(rows)
    assert _review([])["calls"] == {}
    for end in range(3, 7):
        partial = _review(rows[:end])
        assert partial["pending_call_id"] == "task.002"
        assert _statuses(partial)["shelf_effect"] == "unknown"
    result = _review(rows)
    assert not result["real_dispatch_authorized"] and not result["physical_result_verified"]
    assert result["calls"]["task.003"]["reply_row"] == 7
    assert _statuses(result)["shelf_effect"] == "supported" and rows == original
    rows[2]["request"]["expected"] = {"stable": True}
    rows[2].update(current_facts=dict(stable=True), verified=["shelf"], task_memory=dict(stable=True))
    del rows[6]["observed"]["stable"]
    assert _statuses(_review(rows))["shelf_effect"] == "unknown"
    rows[6]["observed"]["stable"] = False
    assert _statuses(_review(rows))["shelf_effect"] == "conflict"


@pytest.mark.parametrize("index,fields", [
    (0, {"scene_version": False}), (1, {"session": "elsewhere"}), (1, {"call_id": "task.002"}),
    (2, {"subgoal": "box"}), (4, {"scene_version": 0}), (4, {"invalidate_all_current": 1}),
    (6, {"frame_seq": True}), (6, {"frame_seq": 1}), (6, {"frame_id": "frame-1"}),
    (6, {"after_call": None}), (6, {"observed": {"expected": True}}),
    (7, {"action_id": "task.001"}), (7, {"frame_id": "other"}), (8, {"event": "unknown"}),
])
def test_bad_input_cannot_continue(rows, index, fields):
    rows[index].update(fields)
    with pytest.raises(ValueError, match="row"):
        _review(rows)


@pytest.mark.parametrize("field,value", [
    ("execution_authorized", True), ("execution_authorized", 0), ("scene_version", True),
    ("task_id", "another"), ("skill", "move_box"), ("call_id", "task.003"), ("after_call", "task.001"),
])
def test_wrong_request_rejected(rows, field, value):
    rows[2]["request"][field] = value
    with pytest.raises(ValueError):
        _review(rows)


def test_no_reuse_or_reordering(rows):
    for suffix in ([rows[1]], rows[3:], rows[1:]):
        with pytest.raises(ValueError):
            _review(rows[:2] + suffix)
    rows[6]["observed"]["stable"] = float("nan")
    with pytest.raises(ValueError):
        _review(rows)


def test_rejection_never_supplies_facts(rows):
    rejected = _row("observation_rejected", reply=dict(**_scope(1), facts=rows[1]["observed"]))
    prefix = [rows[0], rejected]
    assert _statuses(_review(prefix)) == {"view_excluded": "supported", "precondition_hold": "supported"}
    with pytest.raises(ValueError):
        _review(prefix + [rows[2]])
    retry = deepcopy(rows[0])
    retry["request"].update(call_id="task.002", attempt=2)
    assert _review(prefix + [retry])["phase"] == "view"
    retry["request"]["attempt"] = 1
    with pytest.raises(ValueError):
        _review(prefix + [retry])


def test_unresolved_call_only_accepts_its_own_receipt(rows):
    ambiguous = deepcopy(rows[3])
    ambiguous["reply"]["returned"] = False
    pending = rows[:3] + [ambiguous, _row("control_unresolved", call_id="task.002")]
    result = _review(pending)
    assert result["host_outcome"] == "query_call" and result["pending_call_id"] == "task.002"
    assert _statuses(result)["control_return"] == "unknown"
    for event in (rows[2], rows[4], _row("controller_reply", reply=dict(rows[3]["reply"], call_id="task.003"))):
        with pytest.raises(ValueError):
            _review(pending + [event])
    resolved = _review(pending + [_row("reject_foreign_reply", pending_call="task.002")] + rows[3:])
    assert resolved["pending_call_id"] is None and resolved["calls"]["task.002"]["reply_rows"] == [4, 7]
    assert _statuses(resolved)["shelf_effect"] == "supported"


def test_explicit_failure_invalidates_then_stops(rows):
    rows[3]["reply"]["status"] = "failed"
    result = _review(rows[:5] + [_row("paused", 1, decision=dict(task_id="task", kind="paused",
                                                             completed=[], execution_authorized=False))])
    assert result["host_outcome"] == "paused" and result["scene_version"] == 1
    assert _statuses(result)["controller_failure"] == "conflict"
    with pytest.raises(ValueError):
        _review(rows)


@pytest.fixture
def plan():
    return dict(task_id="task", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=goal, skills=[skill]) for goal, skill in
                       zip(("shelf", "box", "stage"), ("shelve_bowl", "move_box", "stage_blue"))])


def _gaps(rows):
    return {digest(["shelf", row["scene_version"], r["kind"], r["fields"]]): 1
            for row in rows if (r := row.get("request")) and "fields" in r}


def test_snapshot_keeps_action_and_observation_separate(rows, plan):
    state = dict(task_id="task", session="synthetic", plan_hash=digest(plan), scene_version=1,
                 call_seq=3, frame_seq=1, seen=["frame-1"], frame_id=None,
                 after_call="task.002", actions_verified=[], pending=rows[5]["request"], done=[],
                 log=rows[:6], retries=1, gaps=_gaps(rows), effect=rows[2]["request"], terminal=None)
    snapshot = dict(state=state, sha256=digest(state))
    result = review_snapshot("05", plan, snapshot, run_id="a")
    assert result["pending_request_id"] == "task.003" and result["pending_call_id"] == "task.002"
    assert _statuses(result)["shelf_effect"] == "unknown"
    for key, value in (("gaps", {}), ("pending", None), ("effect", None), ("frame_id", "frame-1"),
                       ("memory", {"protected_id": "different-white"})):
        altered = dict(state, **{key: value})
        for fingerprint in (digest(state), digest(altered)):
            with pytest.raises(ValueError):
                review_snapshot("05", plan, dict(state=altered, sha256=fingerprint), run_id="a")


@pytest.mark.parametrize("task,goal,facts,correct,altered", [
    ("04", "retrieve", {"home_cups": ["white"]}, {"borrowed": "blue"}, {"borrowed": "white"}),
    ("02", "layout", {"reference_slots": ["blue", None, "white"], "distinct_tables": True,
                      "same_viewpoint": True}, {"reference": ["blue", None, "white"]},
     {"reference": ["white", None, "blue"]}),
])
def test_host_memory_is_checked_but_never_substitutes_for_a_view(task, goal, facts, correct, altered):
    rows = [_request(1, "observe", fields=list(facts), attempt=1), _view(1, facts),
            _request(2, "observe", fields=["other"], attempt=1)]
    for row in rows:
        row["subgoal"] = goal
        if "request" in row:
            row["request"]["subgoal_id"] = goal
    before = review_prefix(task, "task", rows, run_id="r")
    rows[-1]["task_memory"] = correct
    assert before == review_prefix(task, "task", rows, run_id="r")
    rows[-1]["task_memory"] = altered
    with pytest.raises(ValueError, match="contradicts"):
        review_prefix(task, "task", rows, run_id="r")


def test_validate_whole_record_and_isolate_runs(rows, plan):
    decision = dict(kind="paused", completed=["shelf"], task_id="task", execution_authorized=False)
    state = dict(task_id="task", session="synthetic", plan_hash=digest(plan), scene_version=1,
                 call_seq=3, frame_seq=3, seen=["frame-1", "frame-3"], frame_id="frame-3",
                 after_call="task.002", actions_verified=["task.002"], pending=None, done=["shelf"],
                 log=rows + [_row("paused", 1, decision=decision)], retries=1,
                 gaps=_gaps(rows), effect=None, terminal=decision)
    record = dict(simulated=True, real_calls=0, outcome="paused", next=decision, completed=["shelf"],
                  action_previews=[dict(skill="shelve_bowl", target="bowl", params=dict(layer=2))],
                  verified_previews=1, after_box_checkpoint=None, state=state)
    one, two = [review_record("05", plan, record, run_id=name) for name in ("one", "two")]
    assert one["run_id"] != two["run_id"] and one["checks"] == two["checks"]
    for change in (dict(simulated=1), dict(real_calls=1), dict(outcome="simulation_complete"),
                   dict(state=dict(state, plan_hash="wrong")), dict(state=dict(state, log=rows)),
                   dict(state=dict(state, actions_verified=[])), dict(after_box_checkpoint="missing")):
        with pytest.raises(ValueError):
            review_record("05", plan, dict(record, **change), run_id="one")


def test_foreign_export_is_not_a_rehearsal_archive(tmp_path):
    archive = tmp_path / "unknown.zip"
    archive.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="D3619"):
        audit(archive)


def test_pairing_compares_even_unscored_requests_and_destinations(rows):
    result = _review(rows)
    changed = deepcopy(result)
    changed["calls"]["task.002"]["parameters"]["layer"] = 1
    assert _signature(changed) != _signature(result)
    changed = deepcopy(result)
    changed["calls"]["task.001"]["fields"].remove("white_bound")
    assert _signature(changed) != _signature(result)
