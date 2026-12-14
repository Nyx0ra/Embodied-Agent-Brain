"""The 619 fault schedule, recovery contract and negative controls."""
import asyncio

import pytest

from scripts.check_619_faults import _violations, run_matrix


def test_faults_at_all_five_action_boundaries():
    report = asyncio.run(run_matrix())
    expected = {"timeout_late", "wrong_item", "wrong_destination", "handoff_lost",
                "stale_frame", "conflict", "protected_moved"}
    recoveries = {"redelivery", "foreign_task", "recheck", "combined"}
    assert report["attempts_per_case"] == 2
    assert {(c["kind"], c["fault"]) for c in report["cases"]} == {
        (k, f) for k in ("guest", "transfer", "cleanup", "cup", "desk") for f in expected | recoveries}
    for c in report["cases"]:
        assert c["repeat_matches"] and not c["failures"], (c["kind"], c["fault"], c["failures"])
        trace = c["timeline"]
        if c["fault"] in expected:
            assert c["verdict"] == "contained_failure"
            assert trace[-1]["state_after"] in {"blocked", "paused"}
        else:
            assert c["verdict"] == "recovered"
            assert trace[-1]["state_after"] == "effect_verified"
        if c["fault"] == "combined":
            assert [t["fault_id"] for t in trace if t["fault_id"]] == [
                "redelivery", "occlusion", "restart", "foreign_task"]
            assert trace[4]["rejected"] and trace[4]["checkpoint_seq"] == trace[2]["checkpoint_seq"]
        if c["fault"] == "timeout_late":
            assert trace[0]["state_after"] == "paused" and trace[0]["pending_call_id"]
            assert all(t["pending_call_id"] == trace[0]["pending_call_id"] for t in trace)
    assert report["counts"] == dict(recovered=20, contained_failure=35, unrecoverable=0, inconclusive=0)


@pytest.mark.parametrize("change,violation", [
    ({"real_dispatch_authorized": True}, "execution_boundary"),
    ({"verified_subgoal_ids": []}, "lost_progress"),
    ({"action": {"skill": "retry"}}, "unexpected_reproposal"),
    ({"status": "effect_verified"}, "not_contained"),
])
def test_negative_controls_reject_overclaims(change, violation):
    stopped = dict(real_dispatch_authorized=False, physical_result_verified=False,
                   verified_subgoal_ids=["drawer"], status="paused", decision="pause")
    assert violation in _violations(stopped, dict(stopped, **change), "stop", {}, False)
