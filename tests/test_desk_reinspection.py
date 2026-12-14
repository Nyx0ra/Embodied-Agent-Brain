"""Task 05 contract tests on synthetic handoff records. No controller or model."""
from copy import deepcopy

import pytest

from scene_memory.desk_reinspection import review_desk
from scripts.fixture_619_objects import examples


@pytest.fixture
def sample():
    return examples("把碗归架、箱子搬到地垫，蓝杯摆回棕桌中央，白杯别动。")


def next_view(row, **changes):
    view = deepcopy(row)
    view.update(seq=6, call_id="o2", frame_ref="fixture:frame-6")
    view.update(changes)
    return view


@pytest.mark.parametrize("old", [True, False, None])
def test_moving_box_invalidates_previous_facts_and_requests_specific_view(sample, old):
    state, _ = sample
    state["facts"].pop("invalidated_by")
    state["facts"].update(clear_for_placement=old, cable_in_zone=False, reason="visible_clear")
    before = deepcopy(state)
    result = review_desk(state, [])
    assert result["clear_for_placement"] is None and result["candidate_id"] is None
    assert result["invalidated_by"] == "a2"
    assert result["verified_subgoal_ids"] == ["g1", "g2"]
    assert result["remaining_observations"] == 2
    request = result["observation_request"]
    assert result["status"] == "needs_observation"
    assert request["task_id"] == state["task_id"] and request["subgoal_id"] == "g3"
    assert request["scene_version"] == state["scene_version"]
    assert (request["desk_id"], request["zone_id"]) == ("desk-1", "zone-1")
    assert (request["related_call_id"], request["after_station_call_id"]) == ("a2", "a3")
    assert request["after_seq"] == 4 and request["allows_motion"] is False
    assert request["protected_object_ids"] == ["cup-2"]
    assert result["real_dispatch_authorized"] is False
    request["protected_object_ids"].clear()
    assert state == before


@pytest.mark.parametrize("index,status,reason,clear,candidate", [
    (0, "candidate", "visible_clear", True, "cup-1"),
    (1, "blocked", "cable_in_zone", False, None),
    (2, "needs_observation", "partial_occlusion", None, None),
])
def test_actual_example_rows_ignore_supplied_reason_and_leave_inputs_untouched(
        sample, index, status, reason, clear, candidate):
    state, rows = sample
    rows[index]["reason"] = "deliberately misleading"
    before = deepcopy(sample)
    result = review_desk(state, [rows[index]])
    assert (result["status"], result["reason"]) == (status, reason)
    assert result["candidate_id"] == candidate and result["clear_for_placement"] is clear
    assert result["real_dispatch_authorized"] is False
    assert result["remaining_observations"] == 1
    assert result["verified_subgoal_ids"] == ["g1", "g2"]
    assert (result["observation_request"] is not None) == (index == 2)
    assert result["protected_object_ids"] == ["cup-2"]
    assert result["observation_evidence"] == [dict(seq=5, call_id="o1", frame_ref="fixture:frame-5")]
    assert sample == before


@pytest.mark.parametrize("length,done", [(0, []), (1, ["g1"]), (2, ["g1", "g2"]), (3, ["g1", "g2"])])
def test_truncated_progress_does_not_infer_missing_control_or_station(sample, length, done):
    state, rows = sample
    state["progress"] = state["progress"][:length]
    result = review_desk(state, rows[:1])
    assert result["status"] == "paused" and result["verified_subgoal_ids"] == done
    assert result["observation_request"] is None and result["candidate_id"] is None


@pytest.mark.parametrize("index,change", [
    (0, dict(evidence_ref="")), (0, dict(checks={})), (0, dict(status="completed")),
    (1, dict(item="bowl-1")), (1, dict(status="timeout")), (1, dict(call_id="a1")),
    (1, dict(task_id="other")), (1, dict(scene_version="stale")), (1, dict(seq=True)),
    (2, dict(stopped=1)), (2, dict(control_released=False)), (2, dict(receiver_accepted=None)),
    (2, dict(subgoal_id="g1")), (2, dict(related_call_id="a1")), (2, dict(seq=2)),
    (2, dict(status="timeout")), (3, dict(status="unknown")), (3, dict(synthetic=False)),
    (3, dict(settled=False)), (3, dict(control_ready=False)), (3, dict(station="zone-1")),
    (3, dict(evidence_ref="fixture:e2")), (3, dict(seq=float("inf"))), (3, dict(call_id="a2")),
])
def test_progress_must_be_verified_and_causally_related(sample, index, change):
    state, rows = sample
    state["progress"][index].update(change)
    result = review_desk(state, rows[:1])
    assert result["status"] == "paused"
    assert result["candidate_id"] is None and result["observation_request"] is None
    assert result["verified_subgoal_ids"] == ["g1", "g2"][:index]


def test_partial_box_checks_do_not_erase_bowl_progress(sample):
    state, rows = sample
    state["progress"][1]["checks"]["inside_floor_zone"] = None
    result = review_desk(state, rows[:1])
    assert result["verified_subgoal_ids"] == ["g1"] and result["status"] == "paused"


@pytest.mark.parametrize("change", [
    dict(task_id="foreign"), dict(subgoal_id="g2"), dict(scene_version="other"),
    dict(related_call_id="old"), dict(after_station_call_id="old"), dict(zone_id="foreign"),
    dict(desk_id="other"), dict(call_id="a1"), dict(call_id="a2"), dict(call_id="a3"),
    dict(call_id=""), dict(source="untrusted"), dict(seq=3), dict(seq=4), dict(seq=5.0),
    dict(seq=True), dict(frame_ref=" "), dict(fresh_after_settle=False),
    dict(stale=True), dict(full_zone_visible=1), dict(cable_in_zone=0), dict(clear_for_placement=1),
    dict(cable_in_zone=True), dict(full_zone_visible=False), dict(clear_for_placement=None),
])
def test_unusable_or_foreign_frame_cannot_enable_cup(sample, change):
    state, rows = sample
    result = review_desk(state, [dict(rows[0], **change)])
    assert result["candidate_id"] is None and result["clear_for_placement"] is not True
    assert result["real_dispatch_authorized"] is False


@pytest.mark.parametrize("index,change", [
    (0, dict(id="cup-2")), (0, dict(color="white")), (0, dict(confirmed=False)),
    (0, dict(position="center")), (1, dict(id="other")), (1, dict(color="blue")),
    (1, dict(confirmed=1)), (1, dict(unchanged_from="foreign")), (1, dict(position="center")),
])
def test_both_cups_require_identity_and_white_cup_reference(sample, index, change):
    state, rows = sample
    rows[0]["cups"][index].update(change)
    result = review_desk(state, rows[:1])
    assert result["candidate_id"] is None


def test_reordered_cups_are_matched_by_identity_ambiguous_cups_are_not(sample):
    state, rows = sample
    cups = rows[0]["cups"]
    cups.reverse()
    assert review_desk(state, rows[:1])["candidate_id"] == "cup-1"
    cups.append(dict(cups[-1], id="another-blue"))
    assert review_desk(state, rows[:1])["candidate_id"] is None


def test_unknown_cup_pose_can_be_rechecked_but_a_protected_cup_conflict_persists(sample):
    state, (clear, _, partial) = sample
    unknown = deepcopy(clear)
    unknown["cups"][1]["position"] = None
    assert review_desk(state, [unknown])["status"] == "needs_observation"
    assert review_desk(state, [unknown, next_view(clear)])["candidate_id"] == "cup-1"
    partial["cups"][1]["position"] = "center"
    result = review_desk(state, [partial, next_view(clear)])
    assert result["status"] == "blocked" and result["candidate_id"] is None


def test_recheck_budget_is_consumed_only_once_per_call(sample):
    state, (clear, _, partial) = sample
    first = review_desk(state, [partial])
    assert first["observation_request"]["after_seq"] == 5
    assert first == review_desk(state, [partial, deepcopy(partial)])
    assert review_desk(state, [partial, next_view(clear)])["candidate_id"] == "cup-1"
    result = review_desk(state, [partial, next_view(partial)])
    assert result["status"] == "paused" and result["reason"] == "observation_budget_exhausted"
    assert result["observation_request"] is None and result["remaining_observations"] == 0
    state["remaining_observations"] = 1
    assert review_desk(state, [partial, next_view(clear)])["candidate_id"] is None


def test_no_replay_of_clearance_across_unusable_or_conflicting_views(sample):
    state, (clear, cable, partial) = sample
    assert review_desk(state, [clear, deepcopy(clear)]) == review_desk(state, [clear])
    for history in ([partial, next_view(clear, frame_ref=partial["frame_ref"])],
                    [clear, next_view(partial)], [clear, next_view(cable)], [cable, next_view(clear)],
                    [clear, cable], [partial, next_view(clear, seq=5)]):
        assert review_desk(state, history)["candidate_id"] is None


def test_old_frame_stays_invalid_even_if_new_report_claims_freshness(sample):
    state, (clear, _, _) = sample
    state["facts"]["frame_ref"] = clear["frame_ref"]
    result = review_desk(state, [clear])
    assert result["status"] == "needs_observation" and result["observation_evidence"] == []
    assert review_desk(state, [clear, next_view(clear)])["candidate_id"] == "cup-1"


def test_conflicting_redelivery_is_not_an_idempotent_retry(sample):
    state, (clear, _, _) = sample
    conflict = dict(clear, full_zone_visible=1)
    result = review_desk(state, [clear, conflict])
    assert result["status"] == "paused" and result["reason"] == "conflicting_observation_call"
    assert result["candidate_id"] is None


def test_optional_session_cannot_cross_and_ids_need_not_match_fixture_literals(sample):
    state, (clear, _, _) = sample
    state["session_id"] = "session-X"
    state["progress"][1]["call_id"] = state["progress"][2]["related_call_id"] = "move-box"
    state["bindings"]["blue-X"] = state["bindings"].pop("cup-1")
    state["pending"]["item"] = clear["cups"][0]["id"] = "blue-X"
    clear.update(session_id="session-Y", related_call_id="move-box")
    assert review_desk(state, [clear])["candidate_id"] is None
    clear["session_id"] = "session-X"
    assert review_desk(state, [clear])["candidate_id"] == "blue-X"


@pytest.mark.parametrize("change", [
    dict(protected_object_ids=[]), dict(protected_object_ids=["cup-1", "cup-2"]),
    dict(source="automatic"), dict(synthetic=False), dict(real_dispatch_authorized=True),
    dict(remaining_observations=0), dict(remaining_observations=True),
    dict(bindings={}), dict(facts={}), dict(pending={}),
])
def test_malformed_or_out_of_scope_checkpoint_cannot_emit_candidate(sample, change):
    state, rows = sample
    result = review_desk(dict(state, **change), rows[:1])
    assert result["status"] == "paused" and result["candidate_id"] is None
